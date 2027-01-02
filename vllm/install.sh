#!/usr/bin/env bash
#
# Install vllm-server (vLLM OpenAI API) as a systemd service backed by a
# pre-built container — the NVIDIA NGC image nvcr.io/nvidia/vllm by default, or
# vllm/vllm-openai (Docker Hub) for newer vLLM; selected via VLLM_IMAGE.
#
# No build: the container is pre-built for DGX Spark / GB10 (aarch64, sm_121).
# This installs the systemd unit + env template and pre-creates the HF cache.
# Run as a normal user (NOT root); privileged steps call sudo themselves.
#
#   ./install.sh                 # install unit + env, prepare cache, daemon-reload
#   sudoedit /etc/vllm/vllm-server.env
#   sudo systemctl enable --now vllm-server
#
# Override defaults via environment, e.g.  PREFIX=/etc/vllm STATE=/srv/vllm ./install.sh
set -euo pipefail

# --- configuration ------------------------------------------------------------
CONF="${CONF:-/etc/vllm}"
STATE="${STATE:-/var/lib/vllm}"
CACHE="${CACHE:-$STATE/cache}"
OPT="${OPT:-/opt/vllm}"          # holds the ExecStart wrapper (vllm-run.sh)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[[ $EUID -ne 0 ]] || die "run as a normal user, not root (sudo is used per-step)"

# --- 1. prerequisites ---------------------------------------------------------
# The unit runs `docker run --gpus all`; both docker and the NVIDIA container
# toolkit must be working before the service can start.
command -v docker >/dev/null || die "docker not found; install Docker first"
if ! docker info 2>/dev/null | grep -qiE 'nvidia|cdi: nvidia'; then
    say "WARNING: NVIDIA container runtime not detected in 'docker info'."
    say "         Install nvidia-container-toolkit, or the service will fail at start."
fi

# --- 2. HF cache --------------------------------------------------------------
# Bind-mounted into the container as HF_HOME; weights download here on first run.
# 0755 so a host-side huggingface-cli can read/pre-seed it. docker runs the
# container as root, so root owns files written inside — that is fine here.
say "Preparing $CACHE"
sudo install -d -m 0755 "$STATE" "$CACHE"

# --- 3. launch wrapper --------------------------------------------------------
# ExecStart runs this wrapper (not `docker run` inline) so a shell — not systemd
# — assembles the docker argv. systemd's EnvironmentFile mangles JSON-valued
# flags like --speculative-config; the shell quotes them correctly. See the unit.
say "Installing launch wrapper to $OPT/vllm-run.sh"
sudo install -d -m 0755 "$OPT"
sudo install -m 0755 "$HERE/vllm-run.sh" "$OPT/vllm-run.sh"

# --- 4. systemd unit + env ----------------------------------------------------
say "Installing systemd unit and env template"
sudo install -m 0644 "$HERE/vllm-server.service" /etc/systemd/system/vllm-server.service
sudo install -d -m 0755 "$CONF"
if [[ ! -f "$CONF/vllm-server.env" ]]; then
    # 0640: the env file may carry HF_TOKEN. Keep it unreadable to other users.
    sudo install -m 0640 "$HERE/vllm-server.env.example" "$CONF/vllm-server.env"
    say "Wrote $CONF/vllm-server.env — EDIT IT (image tag, model) before starting"
else
    say "$CONF/vllm-server.env already exists; leaving it untouched"
fi
sudo systemctl daemon-reload

cat <<EOF

$(say "Done.")
Image  : pulled on first start (set VLLM_IMAGE in the env file)
Cache  : $CACHE  (bind-mounted as HF_HOME; weights land here)
Config : $CONF/vllm-server.env

NOTE: On gx10 vLLM is the RESIDENT engine: 'enable' it and 'disable'
      llama-server (the shared 128GB pool has no room for both). The unit's
      Conflicts=llama-server.service stops llama-server when vLLM starts;
      a manual 'start llama-server' stops vLLM until the next start/reboot.
      See README.md.

Next:
  1. Edit  $CONF/vllm-server.env   (pin VLLM_IMAGE tag, set VLLM_MODEL)
  2. sudo systemctl disable llama-server         # if it is installed
     sudo systemctl enable --now vllm-server
  3. journalctl -u vllm-server -f       # watch image pull + model load
  4. curl http://127.0.0.1:8000/v1/models
  5. sudo systemctl start llama-server  # fallback only — stops vLLM
EOF
