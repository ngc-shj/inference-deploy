# llama.cpp on macOS (LaunchAgent)

Resident `llama-server` from Homebrew, run as a per-user LaunchAgent on an
Apple Silicon Mac, listening on all interfaces like the other boxes. The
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
`~/.config/llama/api-keys` (0600) if the env file asks for one, renders and
loads the agent, waits for the
server's ready line. With `TAILSCALE_SERVE_PORT` set it also runs
`tailscale serve --bg --https=$TAILSCALE_SERVE_PORT` in front of `127.0.0.1:8080`.

| Variable | Default | |
| --- | --- | --- |
| `MODELDIR` | `~/models/qwen4-35b-a3b-uncensored` | substituted into a newly seeded env file |
| `TAILSCALE_SERVE_PORT` | empty | empty = local-only; a port (e.g. `8443`) publishes to the tailnet |
| `LLAMA_BIN_DIR` | empty | directory of a `llama-server` to run instead of Homebrew's |
| `ENV_EXAMPLE` | `llama-server.env.example` | template a missing env file is seeded from |

Besides `LLAMA_SERVER_ARGS`, the env file can set `LLAMA_SERVER_ENV`: space-separated
`NAME=value` pairs written into the agent's `EnvironmentVariables` (launchd passes
no shell environment to the server).

## z1mn: Qwen4-35B-A3B with MTP on the fork

z1mn (M5 Max, 128 GB) serves `unsloth/Qwen4-35B-A3B-GGUF` UD-Q6_K_XL with its MTP
layer, on the [ngc-shj/llama.cpp](https://github.com/ngc-shj/llama.cpp) fork (branch
`arch/qwen4`): its verify rows are computed as the single-token decode does, so the
greedy output is byte-identical to decoding without MTP. Settings and measurements
are in [`llama-server.env.qwen4-mtp.example`](llama-server.env.qwen4-mtp.example).

```bash
# 1. model at a pinned revision (49.6 GB) and the draft vocabulary
R=3260a77d6f04ad2a5b227b1915b6a1d148140fad
D=~/models/qwen4-35b-a3b-gguf-3260a77; mkdir -p $D/UD-Q6_K_XL
for f in Qwen4-35B-A3B-UD-Q6_K_XL-0000{1,2}-of-00002.gguf; do
  curl -fL -C - --retry 10 -o $D/UD-Q6_K_XL/$f \
    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$R/UD-Q6_K_XL/$f
done
curl -fL -o $D/draft-vocab-98560.txt \
  https://huggingface.co/datasets/noguchis/Qwen4-35B-A3B-draft-vocab/resolve/fd28bf4b87f04b448e8c30aca7c3362ad6865caf/draft-vocab-98560.txt
shasum -a 256 $D/UD-Q6_K_XL/*.gguf $D/draft-vocab-98560.txt
# 106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33  ...-00001-of-00002.gguf
# 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e  ...-00002-of-00002.gguf
# fe7d0b3c32999e4dd238ac42c4f78838a61b1f9f20ac9351cbfb435d35126257  draft-vocab-98560.txt

# 2. the fork at a pinned commit, installed to its own prefix
git -C ~/src clone https://github.com/ngc-shj/llama.cpp llama.cpp-qwen4-prod
cd ~/src/llama.cpp-qwen4-prod && git checkout --detach 8bbcd5ebd
P=~/.local/opt/llama.cpp-qwen4-8bbcd5ebd
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DCMAKE_INSTALL_RPATH=@loader_path/../lib -DCMAKE_INSTALL_PREFIX=$P
cmake --build build -j 12 && cmake --install build

# 3. agent
cd <inference-deploy>/llama.cpp-macos && MODELDIR=$D ENV_EXAMPLE=llama-server.env.qwen4-mtp.example LLAMA_BIN_DIR=$P/bin ./install.sh
```

A resident server holds ~50 GB and the GPU: stop it (`launchctl bootout
gui/$(id -u)/com.ggml.llama-server`) before benchmarking anything else on the Mac.

## Use

```bash
curl http://<mac-ip>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

Thinking is on by default (the answer arrives with a `reasoning_content`);
turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`.

## Exposure

The server binds `0.0.0.0:8080` with no API key, like the other boxes, so the
home LAN and the tailnet (via the Tailscale interface) can use it. Append
`--api-key-file $HOME/.config/llama/api-keys` to `LLAMA_SERVER_ARGS` to require a key, or set
`--host 127.0.0.1` for a Mac-only API, optionally fronted by
`TAILSCALE_SERVE_PORT` (`tailscale serve`).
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
