# inference-deploy

Systemd deployments for running local LLM inference engines on a single
**NVIDIA DGX Spark / GB10** box (Grace Blackwell, sm_121, 128 GB unified memory).
Three engines are packaged here; they share the one memory pool and are run
**one at a time**.

## Engines

| Dir | Engine | Role | Build |
| --- | --- | --- | --- |
| [`llama.cpp/`](llama.cpp/) | llama.cpp `llama-server` | Fallback — the multi-model router; **disabled on gx10**, `start` it to swap vLLM out | from source (CUDA) |
| [`ds4/`](ds4/) | DwarfStar `ds4-server` | On-demand — disk-KV-cache experiments | from source (`make`) |
| [`vllm/`](vllm/) | vLLM (OpenAI API) | **Resident on gx10** — `vllm-server` is the enabled, always-on engine | container (`nvcr.io/nvidia/vllm` or `vllm/vllm-openai`) |

All three target the GB10 but are parameterized (`CUDA_ARCH`, `PREFIX`, env
files). Each subdirectory has its own README with full install/upgrade steps.

### macOS / Apple Silicon (Metal)

Four servers are also packaged as per-user **LaunchAgents** for Apple Silicon
Macs — the Metal counterparts of the GB10 units. launchd has no `Conflicts=`, so
each Mac is expected to run one engine at a time (the installers warn, they do
not auto-evict).

| Dir | Engine | Build |
| --- | --- | --- |
| [`ds4-macos/`](ds4-macos/) | DwarfStar `ds4-server` (`--metal`) | from source (`make`) |
| [`vllm-mlx/`](vllm-mlx/) | vllm-mlx `serve` (OpenAI API, MLX backend) | pip (dedicated venv) |
| [`llama.cpp-macos/`](llama.cpp-macos/) | llama.cpp `llama-server`, on demand on an 18 GB M3 Pro (mrx33 runs whisper-server) | Homebrew |
| [`whisper.cpp-macos/`](whisper.cpp-macos/) | whisper.cpp `whisper-server` (speech-to-text, not an LLM), the resident service on the 18 GB M3 Pro | Homebrew |

**The resident engine on the 128 GB Mac is `mlx-serve`, which is not
packaged here** — a tuned source build (commit `7d426060`) installed under
`~/opt/mlx-serve-tuned/<commit>/`, with its own patched `libmlx` and
`mlx.metallib` in `bin/lib/` so nothing resolves from the Homebrew Cellar, and
driven by a hand-written `com.mlx-serve.flashnext` agent. The Homebrew build
(26.12.4) stays installed as the rollback: the agent's plist is kept beside it
as `com.mlx-serve.flashnext.plist.brew-26.12.4.bak`. It holds
Qwen3.8-Flash-Next (~70 GB) with vision at 138 tok/s for 256 tokens and
~100 tok/s for ~1500 tokens (`lmx speed-test`, `reasoning-v1`, 2026-12-22; the
Homebrew build measured 137 and 89 back to back, within run-to-run spread),
which is why the ds4 and vllm-mlx agents are `RunAtLoad=false`
and started on demand. Its thinking control also differs from everything else in
this repo: `chat_template_kwargs={"enable_thinking": …}` is ignored and a
top-level `reasoning_effort` (`low`/`medium`/`xhigh`) is the only switch, with
the default OFF.

Measured numbers for Apple Silicon — MLX 4-bit format ranking, vllm-mlx thinking
control, and vllm-mlx vs a Metal-built llama.cpp — are in
[`llama.cpp/EVALUATIONS-macos.md`](llama.cpp/EVALUATIONS-macos.md). Headline:
on Apple Silicon the bandwidth law flips the GB10 ranking — MLX `mxfp4` beats
both MLX `nvfp4` and a Metal llama.cpp GGUF at equal bit width.

DeepSeek V4 Flash on ds4 is measured separately in
[`ds4-macos/EVALUATIONS.md`](ds4-macos/EVALUATIONS.md): the 0731 weights are not
distinguishable from their predecessor on single-shot coding tasks, and decode
falls from ~30 tok/s to 4–15 once the rest of the desktop competes with the
model's ~90 GB wired working set — quitting Docker alone restored 4.2 → 30.7.

Qwen3.8-27B was desk-studied in
[`docs/QWEN3.8-27B-PREP.md`](docs/QWEN3.8-27B-PREP.md) and then measured on both
boxes (2026-08-19). On GB10 it settled on llama.cpp `UD-Q4_K_XL` with
`draft-mtp` (33.2 tok/s at `spec-draft-n-max = 6`; FP8 on vLLM is 7.8), kept as
an on-demand vision model rather than a resident — see
[`llama.cpp/EVALUATIONS.md`](llama.cpp/EVALUATIONS.md).

## Mutual exclusion — run one engine at a time

The 128 GB pool fits only one engine's working set at a time. The units
declare `Conflicts=` (vllm-server conflicts with llama-server, ds4 with both),
so systemd swaps engines for you — no manual stop needed:

```bash
sudo systemctl start llama-server    # stops vLLM, llama.cpp gets the pool
# ... run the comparison ...
sudo systemctl start vllm-server     # stops llama-server, vLLM resident again
```

- **vLLM is the resident engine on gx10** — `vllm-server` is the only unit
  `enable`d (starts on boot); `llama-server` is `disable`d and is the fallback.
  Starting llama-server by hand stops vLLM until the next
  `start vllm-server` or reboot. See [`vllm/README.md`](vllm/README.md).
- **llama.cpp and ds4 are on demand** — `start` them for an experiment, never
  `enable` them on gx10.
- Which model and engine are in production, and the measurements behind that
  choice, are in [`eval/README.md`](eval/README.md).

## Layout convention

Each engine directory follows the same shape:

| File | Purpose |
| --- | --- |
| `install.sh` | build/pull → install to `/opt` → create service user → install unit |
| `*-server.service` | the systemd unit (hardened: `ProtectSystem`, `NoNewPrivileges`, …) |
| `*-server.env.example` | runtime flags template → copy to `/etc/<engine>/<engine>-server.env` |
| `README.md` | engine-specific install, design notes, and current config |

Local, machine-specific `*.env` files are gitignored; only the `*.env.example`
templates are tracked.

## Hardware

NVIDIA DGX Spark (GB10): 20-core ARM Neoverse-V2 CPU + Blackwell GPU sharing
**128 GB unified LPDDR5x** at ~273 GB/s. The bandwidth — not capacity — is the
binding constraint for decode throughput, so MoE models with few **active**
parameters run far faster than dense models of similar total size. See
[`llama.cpp/EVALUATIONS.md`](llama.cpp/EVALUATIONS.md) for measured numbers.
