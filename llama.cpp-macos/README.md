# llama.cpp on macOS (LaunchAgent)

Resident `llama-server` from Homebrew, run as a per-user LaunchAgent on an
Apple Silicon Mac and published to the tailnet with `tailscale serve`. The
Linux/systemd router deployment for GB10 is in [`../llama.cpp/`](../llama.cpp/).

The default config targets **mrx33** (M3 Pro, 18 GB) serving
`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` at `IQ2_XXS` — a 21.5 GiB model on
an 18 GB machine.

**mrx33 no longer runs it (2026-12-17):** the agent was booted out and
disabled with `launchctl disable gui/$(id -u)/com.ggml.llama-server`, and the
model directory was deleted. To bring it back, download the model again, run
`launchctl enable gui/$(id -u)/com.ggml.llama-server`, then `./install.sh`;
`launchctl bootstrap` refuses a disabled service.

## Install

```bash
# 1. model (23.1 GB; resumable)
mkdir -p ~/models/qwen4-35b-a3b-uncensored && cd ~/models/qwen4-35b-a3b-uncensored
curl -fL -C - --retry 10 -O \
  https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf
shasum -a 256 Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf
# 9ace77da00c20fcd78bb4b3cb5e7d5d71b5c97566e5dbaf878fcdc6108301b1b

# 2. agent
./install.sh
```

`install.sh` installs `llama.cpp` from Homebrew if missing, seeds
`~/.config/llama/llama-server.env` from
[`llama-server.env.example`](llama-server.env.example), generates an API key in
`~/.config/llama/api-keys` (0600), renders and loads the agent, waits for the
server's ready line, and runs `tailscale serve --bg --https=8443` in front of
`127.0.0.1:8080`.

| Variable | Default | |
| --- | --- | --- |
| `MODELDIR` | `~/models/qwen4-35b-a3b-uncensored` | substituted into a newly seeded env file |
| `TAILSCALE_SERVE_PORT` | `8443` | empty = local-only, no tailnet publish |

## Use

```bash
curl https://<host>.<tailnet>.ts.net:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

Thinking is on by default (the answer arrives with a `reasoning_content`);
turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`.

## Exposure

The server binds `127.0.0.1` only and requires the API key. `tailscale serve`
makes it reachable from tailnet devices, not from the LAN or the internet.
**Do not use `tailscale funnel`** for this: Funnel publishes to the public
internet, and the installer warns if it finds Funnel on.

## Measured (mrx33, llama.cpp 1.1.1, 2026-12-06)

| Offload | pp (tok/s) | tg (tok/s) | Free memory |
| --- | ---: | ---: | --- |
| `-ngl 99` (chosen) | 219 (pp64) / 397 (pp512) | 32.3 (tg32) / 33.7 (tg512) | ~15-23%, ~0.5-1 GB swap |
| `-ngl 0` | 21-24 | 18-21 | ~66-70% |
| `-ngl 99 -ncmoe 99` | 42 | 14.0 | ~66% |

Through the server with `-c 32768`: a 13k-token prompt processed at 386 tok/s
and decoded at 31.3 tok/s afterwards. The weights are mmap'd: the GPU
working-set limit is 14.3 GB and the file is 21.5 GiB, yet full offload is the
fastest mode because the experts a token touches stay in the page cache. Leave
the Mac otherwise idle — other memory-heavy work pushes those pages out.

llama.cpp reports the model as `qwen4exp`, 56.38B parameters, and ignores its
MTP (`nextn`) layer.
