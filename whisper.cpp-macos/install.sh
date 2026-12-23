#!/usr/bin/env bash
#
# Install whisper.cpp whisper-server (Homebrew, Metal) as a resident macOS
# LaunchAgent. Same layout as ../llama.cpp-macos/install.sh: runs as the
# logged-in user, the binary comes from Homebrew, and WHISPER_SERVER_ARGS is
# expanded into the plist's ProgramArguments at install time.
#
# Override any setting via environment, e.g.
#   MODELDIR=/Volumes/models/whisper ./install.sh
set -euo pipefail

MODELDIR="${MODELDIR:-$HOME/models/whisper}"
XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_STATE_HOME="${XDG_STATE_HOME:-$HOME/.local/state}"
CONFDIR="${CONFDIR:-$XDG_CONFIG_HOME/whisper}"
LOGDIR="${LOGDIR:-$XDG_STATE_HOME/whisper/logs}"
LABEL="com.ggml.whisper-server"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
ENVFILE="${ENVFILE:-$CONFDIR/whisper-server.env}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UID_NUM="$(id -u)"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this installer is for macOS"
[[ $EUID -ne 0 ]] || die "run as your normal user, not root (a LaunchAgent runs per-user)"

# --- 1. binary ----------------------------------------------------------------
command -v brew >/dev/null || die "Homebrew not found; install it first (https://brew.sh)"
if ! brew list --versions whisper.cpp >/dev/null; then
    say "Installing whisper.cpp from Homebrew"
    HOMEBREW_NO_INSTALL_CLEANUP=1 brew install whisper.cpp
fi
PREFIX="$(brew --prefix)/bin"
[[ -x "$PREFIX/whisper-server" ]] || die "$PREFIX/whisper-server not found after brew install"

# --- 2. directories and env file ----------------------------------------------
# Own-only (700): the logs hold transcripts.
say "Preparing config=$CONFDIR state=$LOGDIR"
mkdir -p "$CONFDIR" "$LOGDIR" "$HOME/Library/LaunchAgents"
chmod 700 "$CONFDIR" "$LOGDIR"

if [[ ! -f "$ENVFILE" ]]; then
    sed -e "s#__MODELDIR__#$MODELDIR#g" "$HERE/whisper-server.env.example" > "$ENVFILE"
    say "Wrote $ENVFILE — review model path and port"
else
    say "$ENVFILE already exists; leaving it untouched"
fi

# shellcheck disable=SC1090
source "$ENVFILE"
[[ -n "${WHISPER_SERVER_ARGS:-}" ]] || die "WHISPER_SERVER_ARGS is empty in $ENVFILE"

# Validate the model path and pick out the port before rendering, so a wrong
# path fails here rather than in a crash loop.
port=""
set -- $WHISPER_SERVER_ARGS
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model)
            [[ -e "${2:-}" ]] || die "$1 path '${2:-}' not found; fix $ENVFILE"
            shift 2 ;;
        --port) port="${2:-}"; shift 2 ;;
        *) shift ;;
    esac
done
port="${port:-8080}"

# --- 3. render plist ----------------------------------------------------------
args_file="$(mktemp)"
tmp_plist="$(mktemp)"
trap 'rm -f "${args_file:-}" "${tmp_plist:-}"' EXIT
xml_escape() { local v="${1//&/&amp;}"; v="${v//</&lt;}"; printf '%s' "${v//>/&gt;}"; }
for tok in $WHISPER_SERVER_ARGS; do
    printf '        <string>%s</string>\n' "$(xml_escape "$tok")" >> "$args_file"
done

say "Rendering $PLIST"
awk -v argsfile="$args_file" '
    /__WHISPER_SERVER_ARGS__/ {
        while ((getline line < argsfile) > 0) print line
        close(argsfile)
        next
    }
    { print }
' "$HERE/$LABEL.plist.example" \
    | sed -e "s#__PREFIX__#$PREFIX#g" -e "s#__LOGDIR__#$LOGDIR#g" > "$tmp_plist"

plutil -lint "$tmp_plist" >/dev/null || die "generated plist failed validation"
mv "$tmp_plist" "$PLIST"

# --- 4. (re)load the agent ----------------------------------------------------
domain="gui/$UID_NUM"
say "Reloading LaunchAgent in $domain"
# bootout is asynchronous; bootstrapping while the old service is still
# attached fails with "Bootstrap failed: 5: Input/output error".
if launchctl print "$domain/$LABEL" >/dev/null 2>&1; then
    launchctl bootout "$domain/$LABEL" 2>/dev/null || true
    for _ in $(seq 1 60); do
        launchctl print "$domain/$LABEL" >/dev/null 2>&1 || break
        sleep 1
    done
    launchctl print "$domain/$LABEL" >/dev/null 2>&1 \
        && die "old service still attached after 60s; run: launchctl bootout $domain/$LABEL"
fi
launchctl bootstrap "$domain" "$PLIST"

# --- 5. wait for readiness ----------------------------------------------------
# bootstrap returns once the process is spawned, not when it serves.
say "Waiting for whisper-server to answer on port $port"
ready=""
for _ in $(seq 1 120); do
    if curl -s -o /dev/null "http://127.0.0.1:$port/"; then ready=1; break; fi
    sleep 1
done
[[ -n "$ready" ]] || die "whisper-server did not answer within 120s; check $LOGDIR/whisper-server.err.log and: launchctl print $domain/$LABEL"

cat <<EOF2

$(say "Done — whisper-server is listening.")
Binary : $PREFIX/whisper-server
Config : $ENVFILE
Logs   : $LOGDIR
Agent  : $PLIST  (label $LABEL)
URL    : http://127.0.0.1:$port/v1/audio/transcriptions

Manage:
  launchctl print $domain/$LABEL          # status
  launchctl kickstart -k $domain/$LABEL   # restart
  launchctl bootout $domain/$LABEL        # stop + unload
  tail -f $LOGDIR/whisper-server.err.log

Change flags: edit $ENVFILE then re-run ./install.sh.
EOF2
