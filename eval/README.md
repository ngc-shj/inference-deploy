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
| ul9c | **Muse Glimmer 1.5 30B** Meta INT4-Q4_K + DFlash-2 draft (INT4-Q4_K, 15 tokens), effort xhigh | upstream 8fc9d4a59, CUDA, `-c 49152` | **39/40** | 0 | 135.8 | 1,199 | 1,912 | 49 |
| gx10 | Muse Glimmer 1.5 30B Magnitude IQ3_XXS + Meta DFlash-2 draft (Q4_K, 15 tokens), effort xhigh | upstream 8fc9d4a59, CUDA, `-c 49152` | **39/40** | 1 | 50.2 ‡ | 755 | 6,229 | 160 |
| gx10 | **Muse Glimmer 1.5 30B** official NVFP4 checkpoint + DFlash-2 (15 tokens), effort xhigh (default) | vLLM image `muse-glimmer-15` (0.36.0rc1.dev494+g3f8ad8ccd), `--gpu-memory-utilization 0.40 --max-model-len 49152` | **38/40** | 0 | 54.2 † | — | 4,473 | 118 |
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
- **Nemotron-Labs Cascade-3 30B-A3B BF16 (gx10, vLLM v0.35.0).** Stopped
  after 5 problems (4 passed). Only BF16 weights are published, and they
  decoded at 27 tok/s with no speculative decoding, under the 30 tok/s floor.
  To be retried once a GGUF quant is available.
- **Muse Glimmer 1.5 30B Magnitude IQ3_XXS + DFlash-2 (mrx33, upstream
  8fc9d4a59, Metal, `-c 32768`, 2026-12-24).** Not run on LCB: a 700-token
  probe decoded at 9.7 tok/s without the draft and at best 22.3 tok/s with it
  (draft length 3 / 4 / 5 / 7 / 9 / 15: 17.3 / 18.8 / 20.7 / 22.3 / 13.5 /
  14.4 tok/s), under the 30 tok/s floor, and prefill ran at 60 tok/s against
  371 for Qwen4 IQ2_XXS. A dense 30B model is bound by GPU compute on the M3
  Pro, not by bandwidth: longer drafts make the verify batch cost more than
  the extra accepted tokens save. It loads, with about 14.7 GB wired against
  the 14.3 GB working-set limit.

† vLLM returns no per-request timings. Its decode figure is completion tokens
over the whole request time, prefill included, so it reads slightly low
against the llama.cpp rows. The run shared gx10 with the production Qwen4
server; the gx10 GGUF Inkling run shared it with the production vLLM server.
The Glimmer run had gx10 to itself (production stopped); DFlash-2 accepted a
mean 5.0 tokens per step.

‡ Median per problem. The mean over all tokens is 43.8 tok/s, pulled down by
the one reply that ran to the 32k cap. The Magnitude run also had gx10 to
itself; the draft accepted 26% of drafted tokens, about 4.9 tokens per step.

The raw replies and timings are in `results-bench/<label>.jsonl`.

### How far apart the scores are

Forty problems give a standard error of about 7 points (3 problems), so
compare the problems each pair of models disagrees on, not the totals:

| Against Inkling (ul9c GGUF) | Only the other model passed | Only Inkling passed | Two-sided sign test |
| --- | --- | --- | --- |
| Muse Glimmer 1.5 Q4_K ul9c | 8 | 0 | p ≈ 0.008 |
| Muse Glimmer 1.5 IQ3_XXS gx10 | 8 | 0 | p ≈ 0.008 |
| Muse Glimmer 1.5 vLLM gx10 | 7 | 0 | p ≈ 0.02 |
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

- Muse Glimmer 1.5 (NVFP4) scores 38/40; its two failures are abc325_f and
  abc338_f, and no reply was empty. Against Inkling vLLM it leads
  2 to 0 (p ≈ 0.50, not separable); against gx10 Qwen4 11 to 1 (p ≈ 0.006).
  It is a 30B dense model: without DFlash-2 it would decode near 16 tok/s on
  gx10's bandwidth, so the draft is what makes it usable there.
- Magnitude's IQ3_XXS (11.3 GB, against 17.5 GB for NVFP4) loses nothing
  measurable: 39/40, and the two Glimmer runs differ on one problem only
  (abc338_f, which IQ3_XXS solved). Its one failure, abc325_f, ran to the
  32k cap with an empty reply. It is the slower of the two: 50.2 tok/s median
  per problem against 66.5, and 6,229 s wall against 4,473 s.
  Against Inkling vLLM it leads 3 to 0 (p ≈ 0.25); against gx10 Qwen4 12 to
  1 (p ≈ 0.003).
- On ul9c's 4090, Meta's INT4-Q4_K (15.7 GB, 17.9 GB in VRAM with the
  draft) also scores 39/40 with no empty reply; its one failure is abc338_f.
  It decodes at 135.8 tok/s (158.8 median per problem) on upstream llama.cpp
  with no tuning, against 215.5 for Inkling on the tuned fork, and finishes
  in 1,912 s against 1,406 s. It leads that Inkling 8 to 0 (p ≈ 0.008), gx10
  Qwen4 11 to 0, and differs from the two gx10 Glimmer runs on one or two
  problems. The fork (d59ed98d4, based on upstream de96f03cd) lacks the
  Glimmer 1.5 and DFlash-2 fixes upstream merged since, so this run used
  upstream.
- Inkling on vLLM beats gx10 Qwen4 on its own: 9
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
- Every problem was solved by at least one model; abc338_f only by Glimmer IQ3_XXS.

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
| ul9c | **Muse Glimmer 1.5 30B INT4-Q4_K + DFlash-2** (since 2026-12-23) | 39/40 on upstream, leading Inkling 8 to 0 (p ≈ 0.008). Runs tuned on fork common 92d1e7ad7 as its own instance `llama-server@glimmer` on port 8080, seeing only the 24 GB card: tree verification of 15 nodes (T 1.4), `-bs -lm none`, token embedding in VRAM, `-c 131072`, 19.9 GB peak. LCB on the fork build 0c9b9e074 (before the tree): 39/40 at 162.0 tok/s; the production build has not been run on LCB. Measurements in `../llama.cpp/GLIMMER-TUNING.md`. Inkling 2 Mini (31/40, 215.5 tok/s) was the model from 2026-12-14 to 12-23. |
| ul9c 16 GB | **Gemma 4 26B-A4B IQ4_XS** | 24/40 at 82.5 tok/s, the only family outside Inkling and Qwen4 that cleared the bar. Model `gemma-4-26b-a4b` since 2026-12-14. Since 2026-12-23 the router, moved to port 8081, sees only this card (`CUDA_VISIBLE_DEVICES` = its UUID, preset `device = CUDA0`); before that it shared the router with Inkling (`device = CUDA1`). |
| z1mn | **Qwen4-35B-A3B Q6 MTP** | In the top group at 27/40. Already in production. |
| gx10 | **Muse Glimmer 1.5 30B NVFP4 on vLLM** (since 2026-12-22) | 38/40 at 54.2 tok/s with no empty reply. It leads Inkling vLLM (36/40, 64.5 tok/s) 2 to 0, which this sample cannot separate, but it never ran to the 32k cap (Inkling did 4 times) and it adds a third family beside ul9c's Inkling and z1mn's Qwen4. Long-prompt prefill matches Inkling: 53 s for 106k tokens against 55 s for 116k. Magnitude's IQ3_XXS scored 39/40 but decodes slower under llama.cpp (50.2 against 66.5 tok/s median). Inkling 2 Mini on vLLM was the engine from 2026-12-14 to 12-22. |
| mrx33 | **None** (since 2026-12-17) | Qwen4-35B-A3B Uncensored IQ2_XXS scored 25/40, the best of what runs there, but was removed: the `llama-server` agent is disabled and the model deleted. gpt-oss-20b scored 11/40; Gemma IQ4_XS does not load. Retests left it empty: Inkling 2 Mini UD-IQ3_XXS reached 20 tok/s (2026-12-23) and Muse Glimmer 1.5 IQ3_XXS 22 tok/s with 60 tok/s prefill (2026-12-24). Only an A3B-class MoE clears 30 tok/s there, and at 18 GB that means IQ2; the box is a client of ul9c and gx10 instead. |

Since 2026-12-14 gx10 runs `vllm-server` (enabled) instead of `llama-server`
(disabled), on the same `0.0.0.0:8080`. Since 2026-12-22 it serves model
`muse-glimmer-1.5` (image `vllm/vllm-openai:muse-glimmer-15`):
`--gpu-memory-utilization 0.30 --max-model-len 131072 --max-num-seqs 2`,
DFlash-2 with 15 tokens, `--enable-auto-tool-choice --tool-call-parser
muse_glimmer` (clients send `tool_choice: auto`; without them vLLM answers
400), image input off, `HF_HUB_OFFLINE=1`. That holds 1,005,714 tokens of KV
(7.7 requests at full length). The Inkling settings it replaced are in
`../vllm/vllm-server.env.example`. To go back to llama.cpp: `systemctl disable
--now vllm-server && systemctl enable --now llama-server`; Qwen4 there needs
fork build 40c48bc36 or later (earlier builds hit a CUDA illegal memory access
when a decode crosses a QSA pool bucket).

Since 2026-12-23 ul9c runs two units: `llama-server@glimmer` (port 8080, model
`muse-glimmer-1.5`, env `/etc/llama/llama-server-glimmer.env`, from
`../llama.cpp/llama-server-glimmer.env.example`) and the
router `llama-server` (port 8081, Gemma only). WSL2 reaches the LAN only
through the Windows `netsh interface portproxy` listeners, one per host
address, and the "llama-server island" firewall rule; both cover 8080 and
8081 (8081 added 2026-12-23). The previous state is kept as `/opt/llama.prev-d59ed98d4`
and `/etc/llama/*.bak-20261223`.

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
