#!/usr/bin/env bash
#
# Install llama.cpp llama-server (Homebrew, Metal) as a resident macOS
# LaunchAgent. The API is local-only unless TAILSCALE_SERVE_PORT is set, which
# publishes it to the tailnet with `tailscale serve`.
#
# This is the macOS counterpart of ../llama.cpp/install.sh (Linux/systemd).
# Differences that follow from launchd + Metal:
#   - Runs as the logged-in user (NO service account, NO sudo). Metal needs a GUI
#     login session, so this must be a LaunchAgent, not a boot-time LaunchDaemon.
#   - The binary comes from Homebrew; there is no source build.
#   - launchd does not word-split env vars, so LLAMA_SERVER_ARGS is expanded into
#     the plist's ProgramArguments at install time instead of at launch.
#
# Override any setting via environment, e.g.
#   MODELDIR=/Volumes/models TAILSCALE_SERVE_PORT=8443 ./install.sh
set -euo pipefail

# --- configuration ------------------------------------------------------------
MODELDIR="${MODELDIR:-$HOME/models/qwen4-35b-a3b-uncensored}"
# A llama-server build to run instead of Homebrew's (a directory holding it, e.g.
# a fork installed with `cmake --install`); empty = Homebrew.
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-}"
# Template a missing env file is seeded from.
ENV_EXAMPLE="${ENV_EXAMPLE:-llama-server.env.example}"
TAILSCALE_SERVE_PORT="${TAILSCALE_SERVE_PORT:-}"   # empty = local-only

# XDG Base Directory layout, split by file kind (each dir overridable via env):
#   config -> llama-server.env, api-keys
#   state  -> logs
XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_STATE_HOME="${XDG_STATE_HOME:-$HOME/.local/state}"
CONFDIR="${CONFDIR:-$XDG_CONFIG_HOME/llama}"
LOGDIR="${LOGDIR:-$XDG_STATE_HOME/llama/logs}"
LABEL="com.ggml.llama-server"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
ENVFILE="${ENVFILE:-$CONFDIR/llama-server.env}"
KEYFILE="$CONFDIR/api-keys"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UID_NUM="$(id -u)"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARNING:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this installer is for macOS; use ../llama.cpp on Linux"
[[ $EUID -ne 0 ]] || die "run as your normal user, not root (a LaunchAgent runs per-user)"

# --- 1. binary ----------------------------------------------------------------
if [[ -n "$LLAMA_BIN_DIR" ]]; then
    PREFIX="$LLAMA_BIN_DIR"
    [[ -x "$PREFIX/llama-server" ]] || die "$PREFIX/llama-server not found (LLAMA_BIN_DIR)"
else
    command -v brew >/dev/null || die "Homebrew not found; install it first (https://brew.sh)"
    if ! brew list --versions llama.cpp >/dev/null; then
        say "Installing llama.cpp from Homebrew"
        # Keep brew from deleting unrelated caches as a side effect of this install.
        HOMEBREW_NO_INSTALL_CLEANUP=1 brew install llama.cpp
    fi
    PREFIX="$(brew --prefix)/bin"
    [[ -x "$PREFIX/llama-server" ]] || die "$PREFIX/llama-server not found after brew install"
fi

# --- 2. directories -----------------------------------------------------------
# Own-only (700): the config dir holds the API key, the logs hold prompts.
say "Preparing config=$CONFDIR state=$LOGDIR"
mkdir -p "$CONFDIR" "$LOGDIR" "$HOME/Library/LaunchAgents"
chmod 700 "$CONFDIR" "$LOGDIR"

# --- 3. env file and API key --------------------------------------------------
if [[ ! -f "$ENVFILE" ]]; then
    sed -e "s#__MODELDIR__#$MODELDIR#g" -e "s#__CONFDIR__#$CONFDIR#g" \
        "$HERE/$ENV_EXAMPLE" > "$ENVFILE"
    say "Wrote $ENVFILE — review model path, context and port"
else
    say "$ENVFILE already exists; leaving it untouched"
fi

# shellcheck disable=SC1090
source "$ENVFILE"
[[ -n "${LLAMA_SERVER_ARGS:-}" ]] || die "LLAMA_SERVER_ARGS is empty in $ENVFILE"
# Optional NAME=value pairs the server runs with (launchd passes no shell env).
LLAMA_SERVER_ENV="${LLAMA_SERVER_ENV:-}"
for kv in $LLAMA_SERVER_ENV; do
    [[ "$kv" == [A-Za-z_]*=* ]] || die "LLAMA_SERVER_ENV entry '$kv' is not NAME=value in $ENVFILE"
    case "${kv%%=*}" in
        *_FILE|*_VOCAB|*_PATH) [[ -e "${kv#*=}" ]] || die "${kv%%=*} path '${kv#*=}' not found; fix $ENVFILE" ;;
    esac
done

# The API key is opt-in: generate the file only when the env file asks for it.
if [[ " $LLAMA_SERVER_ARGS " == *" --api-key-file $KEYFILE "* && ! -s "$KEYFILE" ]]; then
    (umask 077; openssl rand -hex 32 > "$KEYFILE")
    say "Generated API key in $KEYFILE"
fi

# Validate paths and pick out the port before rendering, so a wrong model path
# fails here rather than in a crash loop after install.sh reports success.
port=""
set -- $LLAMA_SERVER_ARGS
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model|--api-key-file)
            [[ -n "${2:-}" ]] || die "$1 has no value in $ENVFILE"
            [[ -e "$2" ]] || die "$1 path '$2' not found; fix $ENVFILE"
            shift 2 ;;
        --port)
            [[ -n "${2:-}" ]] || die "$1 has no value in $ENVFILE"
            port="$2"; shift 2 ;;
        --host)
            [[ -n "$TAILSCALE_SERVE_PORT" && "${2:-}" != 127.0.0.1 ]] \
                && warn "--host ${2:-} already reaches the tailnet directly; tailscale serve is redundant"
            shift 2 ;;
        *) shift ;;
    esac
done
port="${port:-8080}"

# --- 4. render plist ----------------------------------------------------------
# Expand each whitespace-separated flag into its own <string> element, written
# to a file and streamed in when the placeholder line is reached.
args_file="$(mktemp)"
env_file="$(mktemp)"
tmp_plist="$(mktemp)"
trap 'rm -f "${args_file:-}" "${env_file:-}" "${tmp_plist:-}"' EXIT
xml_escape() { local v="${1//&/&amp;}"; v="${v//</&lt;}"; printf '%s' "${v//>/&gt;}"; }
for tok in $LLAMA_SERVER_ARGS; do
    printf '        <string>%s</string>\n' "$(xml_escape "$tok")" >> "$args_file"
done
for kv in $LLAMA_SERVER_ENV; do
    printf '        <key>%s</key>\n        <string>%s</string>\n' \
        "$(xml_escape "${kv%%=*}")" "$(xml_escape "${kv#*=}")" >> "$env_file"
done

say "Rendering $PLIST"
awk -v argsfile="$args_file" -v envfile="$env_file" '
    /__LLAMA_SERVER_ARGS__/ {
        while ((getline line < argsfile) > 0) print line
        close(argsfile)
        next
    }
    /__LLAMA_SERVER_ENV__/ {
        while ((getline line < envfile) > 0) print line
        close(envfile)
        next
    }
    { print }
' "$HERE/com.ggml.llama-server.plist.example" \
    | sed \
        -e "s#__PREFIX__#$PREFIX#g" \
        -e "s#__WORKDIR__#$MODELDIR#g" \
        -e "s#__LOGDIR__#$LOGDIR#g" \
    > "$tmp_plist"

plutil -lint "$tmp_plist" >/dev/null || die "generated plist failed validation"
mv "$tmp_plist" "$PLIST"

# --- 5. (re)load the agent ----------------------------------------------------
domain="gui/$UID_NUM"
# The model overcommits small Macs on its own; a second engine would swap both.
for other in com.antirez.ds4-server com.vllm-mlx.server com.mlx-serve.flashnext; do
    if launchctl print "$domain/$other" 2>/dev/null | grep -q 'pid = '; then
        die "$other is running; stop it first (launchctl bootout $domain/$other)"
    fi
done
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
# Truncate so the readiness poll matches THIS boot's "listening on" line.
: > "$LOGDIR/llama-server.err.log"
# RunAtLoad=true: bootstrap starts it.
launchctl bootstrap "$domain" "$PLIST"

# --- 6. wait for readiness ----------------------------------------------------
# bootstrap returns once the process is spawned, not when it serves. Poll the
# server's own ready line so a crash on boot (bad model, port in use) is loud.
ready_log="$LOGDIR/llama-server.err.log"
say "Waiting for llama-server to report ready"
ready=""
for _ in $(seq 1 300); do
    if grep -q 'listening on' "$ready_log" 2>/dev/null; then ready=1; break; fi
    sleep 1
done
[[ -n "$ready" ]] || die "llama-server did not report ready within 300s; check $ready_log and: launchctl print $domain/$LABEL"

# --- 7. tailnet publish -------------------------------------------------------
# serve (tailnet only), never funnel (public internet). A separate HTTPS port
# keeps 443 free for whatever else this Mac serves.
url="http://127.0.0.1:$port"
if [[ -n "$TAILSCALE_SERVE_PORT" ]]; then
    ts="$(command -v tailscale || echo /Applications/Tailscale.app/Contents/MacOS/Tailscale)"
    [[ -x "$ts" ]] || die "tailscale CLI not found; install Tailscale or unset TAILSCALE_SERVE_PORT"
    say "Publishing $url to the tailnet on HTTPS port $TAILSCALE_SERVE_PORT"
    "$ts" serve --bg --https="$TAILSCALE_SERVE_PORT" "$url" >/dev/null
    "$ts" funnel status 2>/dev/null | grep -qi 'funnel on' \
        && warn "Funnel is ON on this machine; something is reachable from the public internet"
    url="$("$ts" serve status 2>/dev/null | grep -Eo "https://[^ ]+:$TAILSCALE_SERVE_PORT" | head -1)"
fi

cat <<EOF

$(say "Done — llama-server is listening.")
Binary : $PREFIX/llama-server
Config : $ENVFILE
Logs   : $LOGDIR
Agent  : $PLIST  (label $LABEL)
URL    : $url/v1

Manage:
  launchctl print $domain/$LABEL          # status
  launchctl kickstart -k $domain/$LABEL   # restart
  launchctl bootout $domain/$LABEL        # stop + unload
  tail -f $LOGDIR/llama-server.err.log

Change flags: edit $ENVFILE then re-run ./install.sh.
EOF
