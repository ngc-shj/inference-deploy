# whisper.cpp on macOS (LaunchAgent)

Resident `whisper-server` from Homebrew, run as a per-user LaunchAgent on an
Apple Silicon Mac. It serves speech-to-text on the OpenAI transcription route.

**mrx33** (M3 Pro, 18 GB) runs it since 2026-12-24 with `large-v3-turbo`. The
box is too small for the LLMs measured in [`../eval/`](../eval/README.md); a
1.6 GB speech model leaves it most of its memory.

## Install

```bash
# 1. model (1.6 GB)
mkdir -p ~/models/whisper && cd ~/models/whisper
curl -fL -C - --retry 10 -O \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin

# 2. agent
./install.sh
```

`install.sh` installs `whisper.cpp` from Homebrew if missing, seeds
`~/.config/whisper/whisper-server.env` from
[`whisper-server.env.example`](whisper-server.env.example), renders and loads
the agent `com.ggml.whisper-server`, and waits until the port answers. Logs go
to `~/.local/state/whisper/logs`. `MODELDIR` (default `~/models/whisper`) is
substituted into a newly seeded env file.

## Use

```bash
curl http://<mac-ip>:8080/v1/audio/transcriptions \
  -F file=@talk.mp3 -F language=ja -F response_format=text
```

`response_format` is `json` (default), `text`, `verbose_json`, `srt` or `vtt`.
Without `language` the server detects it. WAV and MP3 uploads were tested;
other containers need `--convert` and ffmpeg on the Mac.

The server binds `0.0.0.0:8080` like the other boxes, for the home LAN and the
tailnet, and has no API key option. Set `--host 127.0.0.1` for a Mac-only API.
**Do not use `tailscale funnel`** for this.

## Measured (mrx33, whisper.cpp 1.9.6, 2026-12-24)

One 1,235 s Japanese reading (LibriVox, 太宰治「ろまん燈籠」part 1),
`large-v3-turbo`, language set to `ja`. Accuracy was only read by eye, not
scored against the text.

| Engine | Decoding | Time | Speed | Memory |
| --- | --- | ---: | ---: | ---: |
| `mlx-whisper` (`mlx-community/whisper-large-v3-turbo`) | greedy | 63.8 s | 19.3x real time | 2.5 GB |
| `whisper-cli` | greedy (`-bs 1 -bo 1`) | 83.5 s | 14.8x | — |
| `whisper-cli` | beam 5 (its default) | 121-125 s | 10x | 2.3 GB |
| `whisper-server` (this agent, MP3 upload) | server default | 100.6 s | 12.3x | 2.2 GB |

- The three transcripts agree on 94-96% of characters. Shared errors are
  homophones (燈籠 → 道路, 大家 → 大化).
- Beam 5 appended a sentence that is not in the audio (「ご視聴ありがとうござ
  いました。」). `mlx-whisper` broke the second half into phrase-sized lines.
- whisper.cpp spends most of its time in the encoder, 686 ms per 30 s window;
  4 and 5 threads give the same time.
- `mlx-whisper` is faster but its CLI needs ffmpeg and it ships no server, so
  the resident service is whisper.cpp.
- A 60 s WAV sent to the server came back in 4.1 s.

### Kotoba-Whisper v2.0 (not adopted)

`kotoba-tech/kotoba-whisper-v2.0-ggml` (`ggml-kotoba-whisper-v2.0.bin`, 1.5 GB),
the Japanese distillation of large-v3, against `large-v3-turbo` with
`whisper-cli -l ja` and its default beam 5. Character error rate is over the
266 utterances of FLEURS `ja_jp` dev (3,390 s), after NFKC and with
punctuation and spaces removed.

| Model | FLEURS CER | Exact utterances | FLEURS time | Long reading, beam 5 | Long reading, greedy | Long reading output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `large-v3-turbo` | **3.38%** | 131 / 266 | 257 s | 121 s | 83.5 s | 7.6-7.7k characters |
| Kotoba-Whisper v2.0 | 4.85% | 94 / 266 | 230 s | 93 s | 70 s | 5.8-6.0k characters |

- Kotoba is 1.1 to 1.3 times faster, not the 6.3 times of its model card: both
  share the large-v3 encoder, which is where whisper.cpp spends its time
  (680 ms per window for either).
- On the 20-minute reading it drops about a fifth of the text and invents
  phrases at segment starts. Its card runs long audio through a chunked
  pipeline, which whisper.cpp does not do.
