# Model selection per machine (2026-12)

Which model each box should serve, chosen by measured answer quality first,
then speed, with different model families on different boxes where quality
allows it. All quality numbers come from one harness, run the same way on
every box.

## Machines

| Box | Hardware | Memory for weights | Bandwidth |
| --- | --- | --- | --- |
| z1mn | M5 Max | 128 GB unified | 614 GB/s |
| gx10 | GB10 (DGX Spark class) | 121 GB unified | 273 GB/s spec |
| ul9c | RTX 4090 (eGPU, WSL2) | 22.9 GB WDDM budget | 938 GB/s measured |
| ul9c (2nd GPU) | RTX 4090 Laptop, same WSL2 | 16 GB | 576 GB/s spec |
| mrx33 | M3 Pro | 18 GB unified, shared with the OS and a Colima VM | 150 GB/s |

## Method

**Benchmark.** LiveCodeBench `code_generation_lite` `test.jsonl` (release v1,
contests 2023-05 to 2024-03), reduced to the 219 problems whose public tests
are all stdin/stdout. `bench.py` draws 40 of them with `random.Random(0)`, so
every model sees the same 40 problems in the same order.

**Prompt.** The problem statement, then "Write a Python program that reads
from standard input and writes to standard output. Return only one Python code
block."

**Scoring.** The first fenced code block of the reply is run with
`python3 -I` against every public test case (10 s each). A problem passes only
if every case exits 0 and matches the expected output token for token. An
empty reply fails.

**Generation.** Greedy (`temperature 0`), `max_tokens 32768`, thinking on
(`chat_template_kwargs.enable_thinking=true`); gpt-oss runs use
`reasoning_effort=high`. One run per model.

**Speed.** Taken from llama.cpp's per-request `timings`: decode is total
generated tokens over total generation time across the 40 requests; prefill
the same for prompt tokens. Wall time is generation plus prefill time, and
s/pass divides it by the number of passes.

```sh
python3 eval/bench.py --base-url http://HOST:PORT --model NAME --label LABEL \
    --thinking on --max-tokens 32768 --lcb-only --data-dir DIR --out eval/results-bench
python3 eval/analyze.py eval/results-bench/LABEL.jsonl
```

On boxes without a recent Python (mrx33 has 3.9) the harness runs on gx10 and
sends requests to the model server over the tailnet. The tests then run on
gx10's Python 3.15.

## Results (LiveCodeBench 32k, 40 problems)

| Box | Model | Server | Pass | Empty | Decode tok/s | Prefill tok/s | Wall s | s/pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gx10 | **Inkling 2 Mini** official checkpoint + DSpark (7 tokens) | vLLM image `inkling-2-mini` (v0.1.dev25855+g7cb5dae22), `--gpu-memory-utilization 0.33 --max-model-len 49152` | **36/40** | 4 | 64.5 † | — | 4,055 | 113 |
| gx10 | Inkling 2 Mini UD-Q4_K_XL + DSpark draft (same files as ul9c) | fork 40c48bc36, CUDA, `-c 49152 -ub 2048` | 33/40 | 6 | 61.2 | 1,064 | 5,052 | 153 |
| ul9c | **Inkling 2 Mini UD-Q4_K_XL** + DSpark draft | fork d59ed98d4, CUDA, `-c 131072 -ub 2048` | **31/40** | 7 | **215.5** | **4,726** | **1,406** | **45** |
| gx10 | Qwen4-35B-A3B UD-Q6_K_XL + MTP | fork 40c48bc36, CUDA, `-c 32768` | 28/40 | 4 | 95.1 | 1,360 | 2,763 | 99 |
| gx10 | Qwen3.8-27B UD-Q4_K_XL + MTP, effort medium | fork 40c48bc36, CUDA, `-c 32768` | 28/40 | 6 | 20.4 | 692 | 16,792 | 600 |
| z1mn | Qwen4-35B-A3B UD-Q6_K_XL + MTP | fork 4d6888025, Metal, `-c 32768` | 27/40 | 7 | 76.6 | 783 | 3,639 | 135 |
| mrx33 | Qwen4-35B-A3B Uncensored IQ2_XXS | upstream 1579b0254 (brew), Metal, `-c 32768` | 25/40 | 10 | 32.4 | 371 | 12,308 | 492 |
| ul9c 16 GB | Gemma 4 26B-A4B UD-IQ4_XS | fork d59ed98d4, CUDA, `-c 32768` | 24/40 | 16 | 82.5 | 2,830 | 8,594 | 358 |
| gx10 | Gemma 4 26B-A4B UD-Q6_K_XL | upstream 9d77fa172, CUDA, `-c 32768` | 21/40 | 19 | 43.4 | 1,606 | 17,706 | 843 |
| mrx33 | gpt-oss-20b MXFP4, effort high | upstream 1579b0254 (brew), Metal, `-c 32768` | 11/40 | 29 | 39.3 | 463 | 24,688 | 2,244 |
| gx10 | gpt-oss-120b MXFP4, effort high | upstream 9d77fa172, CUDA, `-c 49152` | 9/40 | 19 | 46.7 | 1,037 | 14,999 | 1,667 |

Not completed:

- **Gemma 4 31B Q8_0 (gx10).** Stopped after 4 problems (3 passed). It
  decoded at 6.4 tok/s, under the 50 tok/s floor, and needed about 30 min per
  problem.
- **Gemma 4 26B-A4B UD-IQ4_XS (mrx33).** The first request failed with Metal
  `kIOGPUCommandBufferCallbackErrorOutOfMemory`, even at `-ub 512` and with
  the Colima VM stopped. Why the larger resident IQ2_XXS file (21.5 GB) runs
  there and this one does not is not yet explained. The same file was measured
  on ul9c's 16 GB GPU instead.

† vLLM returns no per-request timings. Its decode figure is completion tokens
over the whole request time, prefill included, so it reads slightly low
against the llama.cpp rows. The run shared gx10 with the production Qwen4
server; the gx10 GGUF Inkling run shared it with the production vLLM server.

The raw replies and timings are in `results-bench/<label>.jsonl`.

### How far apart the scores are

Forty problems give a standard error of about 7 points (3 problems), so
compare the problems each pair of models disagrees on, not the totals:

| Against Inkling (ul9c GGUF) | Only the other model passed | Only Inkling passed | Two-sided sign test |
| --- | --- | --- | --- |
| Inkling vLLM gx10 | 6 | 1 | p ≈ 0.12 |
| Inkling GGUF gx10 (same file) | 3 | 1 | p ≈ 0.62 |
| Qwen4 gx10 | 2 | 5 | p ≈ 0.45 |
| Qwen4 z1mn | 2 | 6 | p ≈ 0.29 |
| Qwen3.8-27B gx10 | 2 | 5 | p ≈ 0.45 |
| Qwen4 IQ2_XXS mrx33 | 1 | 7 | p ≈ 0.07 |
| Gemma 4 26B-A4B IQ4_XS | 2 | 9 | p ≈ 0.07 |
| Gemma 4 26B-A4B Q6_K_XL | 4 | 14 | p ≈ 0.03 |
| gpt-oss-20b | 0 | 20 | p < 0.001 |
| gpt-oss-120b | 0 | 22 | p < 0.001 |

- Inkling on vLLM is the only run that beats gx10 Qwen4 on its own: 9
  problems against 1 (p ≈ 0.02). Against the GGUF Inkling it leads 6 to 1,
  which this sample cannot separate from noise. The same GGUF on gx10 scored
  33/40 and trails vLLM by 1 to 4 (p ≈ 0.38): whether Q4_K_XL costs quality
  against the official NVFP4 checkpoint is still open, but at most it is a
  few problems.
- The same GGUF Inkling scores 31 on ul9c and 33 on gx10 (3 vs 1 disagreeing
  problems), like the Qwen4 Metal-vs-CUDA pair below.
- On gx10 both engines decode near the 273 GB/s ceiling: 61.2 tok/s for
  llama.cpp, 64.5 † for vLLM. vLLM finished the 40 problems 20% sooner
  (4,055 vs 5,052 s).
- GGUF Inkling, Qwen4 on gx10 and z1mn, and Qwen3.8-27B form one group that this
  sample cannot rank. Qwen3.8 and gx10 Qwen4 split 4/4 on the problems they
  disagree on.
- Qwen4 IQ2_XXS and Gemma IQ4_XS sit just below it (p ≈ 0.07 each).
- Gemma Q6_K_XL and both gpt-oss models are clearly below that group.
- Gemma IQ4_XS (24) beat Gemma Q6_K_XL (21), but the two disagree on only 7
  problems (5 vs 2, p ≈ 0.45): the lower-bit file is not worse, not
  demonstrably better.
- The same Qwen4 file differs on 11 of 40 problems between Metal (z1mn) and
  CUDA (gx10), with nearly the same total (27 vs 28). Small numeric
  differences change the greedy reasoning path. Treat a difference of one to
  four problems as noise.
- Three problems were solved by no model.

### Why the weaker models score low

The empty column is replies that never left the reasoning phase. Each one
spent the whole budget thinking and was scored as a fail.

- gpt-oss-20b ran out of budget on 29 of 40 problems, gpt-oss-120b on 19, and
  Gemma 4 26B-A4B on 19.
- Raising the gpt-oss-120b budget from 16k to 32k did not help: it scored
  9/40 at both budgets, and its empty replies went from 18 to 19.
- Under this protocol, reasoning that runs long is a quality loss, not a
  measurement artefact. A model that cannot finish within 32k tokens cannot
  answer in practice either.

## Decisions

| Box | Model | Basis |
| --- | --- | --- |
| ul9c | **Inkling 2 Mini** | Highest score (31/40) and fastest by 2.3x. It fits the 22.9 GB budget. |
| ul9c 16 GB | **Gemma 4 26B-A4B IQ4_XS** | 24/40 at 82.5 tok/s, the only family outside Inkling and Qwen4 that cleared the bar. Served by the same router (`device = CUDA1`, `--models-max 2`) as model `gemma-4-26b-a4b` since 2026-12-14. |
| z1mn | **Qwen4-35B-A3B Q6 MTP** | In the top group at 27/40. Already in production. |
| gx10 | **Inkling 2 Mini on vLLM** | 36/40 at 64.5 tok/s, beating Qwen4 (28/40, 95.1 tok/s) on 9 problems to 1. It also gives family diversity with z1mn. The same model as a GGUF under llama.cpp scored 33/40 at 61.2 tok/s and took 25% longer overall; it is not a reason to switch back. Qwen3.8-27B tied Qwen4 at 28/40 but decodes at 20 tok/s, a dense 27B on 273 GB/s. |
| mrx33 | **None** (since 2026-12-17) | Qwen4-35B-A3B Uncensored IQ2_XXS scored 25/40, the best of what runs there, but was removed: the `llama-server` agent is disabled and the model deleted. gpt-oss-20b scored 11/40; Gemma IQ4_XS does not load. |

Since 2026-12-14 gx10 runs `vllm-server` (enabled) instead of `llama-server`
(disabled), on the same `0.0.0.0:8080`, as model `inkling-2-mini`:
`--gpu-memory-utilization 0.40 --max-model-len 131072 --max-num-seqs 2`, DSpark
with 7 tokens, `--enable-auto-tool-choice --tool-call-parser inkling` (clients
send `tool_choice: auto`; without them vLLM answers 400), `HF_HUB_OFFLINE=1`. That holds 368k tokens of KV (2.8 requests
at full length). To go back: `systemctl disable --now vllm-server && systemctl
enable --now llama-server`; Qwen4 there needs fork build 40c48bc36 or later
(earlier builds hit a CUDA illegal memory access when a decode crosses a QSA
pool bucket).

## Caveats

- **Contamination.** Release v1 problems are from 2023-05 to 2024-03, before
  every candidate's training cutoff. Absolute scores may be inflated. The
  ranking is only a fair comparison if every model was exposed equally, which
  cannot be checked.
- **One task type.** Competitive-programming code in Python, in English.
  Japanese instruction following and agentic coding are not covered.
- **One run, greedy.** No sampling variance is measured. The Metal/CUDA
  difference above shows how far a single run can move.
- **Different quantizations.** Inkling is Q4_K_XL and Qwen4 is Q6_K_XL. Each
  box uses the quantization it serves in production, so the scores describe the
  deployed configurations, not the base models.
- **Context differences.** All Qwen4 and Gemma runs used `-c 32768` with
  `max_tokens 32768`, so the prompt (about 500 tokens) came out of the
  reasoning budget. gpt-oss-120b had `-c 49152` and a full 32k budget. Inkling
  had `-c 131072`.
- **Thinking control.** Inkling reasons even when `enable_thinking=false` is
  sent, so its runs are thinking-on in practice whatever is requested.
