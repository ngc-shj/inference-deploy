# vLLM vllm-server — systemd deployment (container)

Runs vLLM's OpenAI-compatible API as a hardened systemd service from a
**pre-built container**. The default image is the NVIDIA NGC container
`nvcr.io/nvidia/vllm` (NVIDIA ships and QA's it for DGX Spark / GB10), but the
unit is image-agnostic — set `VLLM_IMAGE` to the Docker-Hub `vllm/vllm-openai`
(e.g. `:nightly`) when you need a newer vLLM than the NGC stable tag carries
(see the NVFP4 note below). Targeted at GB10 (Grace Blackwell, sm_121) but
parameterized.

Unlike the `llama.cpp` and `ds4` deployments here (bare-metal binaries built from
source), there is no source build to fight with CUDA 13 / aarch64 wheels — the
systemd unit just runs a container via a small launch wrapper.

## Layout

| Path | Purpose |
| --- | --- |
| `nvcr.io/nvidia/vllm:<tag>` or `vllm/vllm-openai:<tag>` | the container image (pulled on first start) |
| `/var/lib/vllm/cache` | `HF_HOME` bind mount — model weights download here |
| `/etc/vllm/vllm-server.env` | runtime config (image tag, model, host/port, flags) |
| `/opt/vllm/vllm-run.sh` | launch wrapper — `ExecStart` runs this so a shell (not systemd) builds the `docker run` argv, preserving JSON flags like `--speculative-config` |
| `/etc/systemd/system/vllm-server.service` | the unit (runs the wrapper) |

## Install

```bash
./install.sh                 # install unit + env template, prepare HF cache
sudoedit /etc/vllm/vllm-server.env   # pin VLLM_IMAGE tag, set VLLM_MODEL
sudo systemctl disable llama-server  # gx10: vLLM is the resident engine
sudo systemctl enable --now vllm-server
journalctl -u vllm-server -f         # watch image pull + model load
...
sudo systemctl start llama-server    # fallback: stops vLLM until the next start/reboot
```

`install.sh` does no build — it installs the unit, writes the env template
(0640, it may hold `HF_TOKEN`), and pre-creates `/var/lib/vllm/cache`. It warns
if the NVIDIA container runtime is missing from `docker info`. Re-running is
idempotent and leaves an existing env file untouched.

Override paths via env: `CONF=/etc/vllm STATE=/srv/vllm ./install.sh`.

## ⚠️ One engine enabled at a time

The GB10 has **128GB of unified memory shared by GPU and CPU**, and the
`llama.cpp` router can hold its resident set at up to **~93GB** (see
[`../llama.cpp/README.md`](../llama.cpp/README.md)). vLLM cannot live alongside
it, so exactly one of the two is enabled:

- **Resident (gx10).** vLLM is the box's server and llama-server is disabled.
  gx10 runs this way since 2026-12-14 (example in `vllm-server.env.example`;
  model choice and measurements in [`../eval/README.md`](../eval/README.md)):

  ```bash
  sudo systemctl disable llama-server
  sudo systemctl enable --now vllm-server
  # back to llama.cpp:
  sudo systemctl disable --now vllm-server && sudo systemctl enable --now llama-server
  ```

- **Never enable both**: at boot, whichever unit systemd reaches first wins.
- The unit declares **`Conflicts=llama-server.service`**, so
  `systemctl start vllm-server` makes systemd **stop llama-server first**,
  freeing the whole pool for vLLM, and starting llama-server stops vLLM.

```bash
sudo systemctl start vllm-server     # stops llama-server, vLLM gets the pool
# ... compare ...
sudo systemctl start llama-server    # stops vLLM; llama.cpp is not resident on gx10
                                     # (resident again: enable --now vllm-server)
nvidia-smi ; free -g                 # check the unified pool either way
```

`--gpu-memory-utilization` is a **fraction of *total* device memory, reserved up
front** (not of free space). Because `Conflicts=` clears llama.cpp out of the
way, this deployment can run it high — it ships at **`0.60`** (≈73GB). If you
ever deliberately run both at once, drop it hard (`0.20`) or the box OOMs.

> Note: `Conflicts=` is declared on the vLLM unit, so starting vLLM reliably
> stops llama-server. The reverse (starting llama-server stops vLLM) also holds
> because systemd treats Conflicts as mutual. In on-demand use the flow is:
> start vLLM → experiment → start llama-server to restore. On a box where vLLM
> is resident, starting llama-server by hand stops it until the next
> `start vllm-server` or reboot.

## Design notes (the non-obvious bits)

- **Container unit, foreground.** `ExecStart` runs `docker run --rm` *without*
  `-d`, so systemd supervises the container as its own process and journald
  captures vLLM's logs directly. `ExecStartPre` removes any stale
  `vllm-server` container left by an unclean shutdown (else `--name` collides).
- **`--shm-size=8g`.** vLLM's worker processes pass tensors over `/dev/shm`; the
  Docker default (64MB) deadlocks engine startup. This is the single most common
  cause of a "hangs at load" container.
- **`--host 0.0.0.0` *inside* the container, bind address *outside*.** The
  process listens on `0.0.0.0:8000` within the container; host exposure is
  controlled by the `-p ${VLLM_HOST}:${VLLM_PORT}:8000` mapping. Binding to
  `127.0.0.1` inside the container would make it unreachable. Default
  `VLLM_HOST=127.0.0.1` keeps the API local-only; set `0.0.0.0` to expose on the
  LAN (then firewall it — vLLM has no auth unless you add `--api-key`).
- **Pin the image tag.** Tags are monthly (`YY.MM-py3`). Use an explicit tag,
  not `:latest`, so restarts are reproducible. DGX Spark / GB10 support landed in
  `26.01-py3`; use that or newer. **But the NGC stable tag lags vLLM main** — a
  brand-new quant/loader (e.g. ModelOpt NVFP4 MoE) may need `vllm/vllm-openai:nightly`
  from Docker Hub instead. NGC `26.05-py3` (vLLM 0.20.1) cannot load
  `nvidia/Qwen3.6-35B-A3B-NVFP4` (`KeyError: ...experts.w2_input_scale`); the
  nightly (0.23.1rc1+) does. See [`../llama.cpp/EVALUATIONS.md`](../llama.cpp/EVALUATIONS.md).
- **Entrypoint is normalized to `--entrypoint vllm`.** The unit forces the
  container entrypoint to the `vllm` CLI and passes `serve …`. This works for
  both image families: NGC's entrypoint is a plain shell, while Docker Hub's
  `vllm/vllm-openai` bakes in `vllm serve` (so without the override, `serve <model>`
  doubles to `vllm serve serve <model>` → `unrecognized arguments: <model>`).
- **No GGUF.** vLLM serves Hugging Face `safetensors` repos directly (and many
  pre-quantized formats: FP8, AWQ, GPTQ, NVFP4). Point `VLLM_MODEL` at the HF
  handle; the GGUF files under `/var/lib/llama/models` are for llama.cpp only.

## Models

The resident model on gx10 is Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (since
2026-12-22; config in `vllm-server.env.example`, measurements in
[`../eval/README.md`](../eval/README.md)). The rows below are the cross-engine
comparison models, kept as examples.

| Model | Format | Notes |
| --- | --- | --- |
| `openai/gpt-oss-20b` | MXFP4 (HF) | OpenAI MoE; ~14GB weights, NVIDIA's Spark vLLM example. Deliberately the **same** 20B that llama.cpp serves (as GGUF) and Ollama serves (as a blob) — so this instance is a like-for-like cross-engine comparison. Served at `--gpu-memory-utilization 0.60`, `--max-model-len 32768`. |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | NVFP4 (~19GB) | The **same 35B-A3B** llama.cpp serves as Q4_K_XL GGUF — cross-engine FP4 comparison. Needs `vllm/vllm-openai:nightly` (NGC stable can't load it). Blackwell-native FP4 + MTP spec-decode hits 94–122 tok/s (nightly-dependent), matching/beating the GGUF. Full DGX-Spark serve flags are on the HF model card; measured in [`../llama.cpp/EVALUATIONS.md`](../llama.cpp/EVALUATIONS.md) — which also covers why the Unsloth NVFP4 variants are ~15% slower here. |

The 20B weights exist in three formats on this box on purpose (Ollama blob,
llama.cpp GGUF, vLLM safetensors) — they are not shareable across engines, and
keeping all three is what lets you compare them. If you only want vLLM to cover
ground llama.cpp can't, point `VLLM_MODEL` at something else (e.g. a Qwen FP8
checkpoint) instead.

vLLM serves **one model per process** — there is no llama.cpp-style router. To
run a second model, copy the env file, change `VLLM_MODEL` and `VLLM_PORT`, and
start a second instance.

## Smoke test

```bash
curl -s http://127.0.0.1:8000/v1/models | jq -r '.data[].id'
curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"openai/gpt-oss-20b","messages":[{"role":"user","content":"2+2?"}]}'
```
