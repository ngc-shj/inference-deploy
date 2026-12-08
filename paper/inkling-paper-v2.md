# Tuning a Hybrid MoE Model on a Single eGPU: Inkling 2 Mini in llama.cpp

2026-12-08 · Shoji NOGUCHI

DOI: [10.5281/zenodo.24693931](https://doi.org/10.5281/zenodo.24693931) (version 1, 2026-12-01). This is version 2.

## Abstract

On one RTX 4090 behind an eGPU link, a tuned llama.cpp fork serves Inkling 2 Mini at 11.8k tok/s prefill (llama-bench, pp2048, bitwise reproducible) and 168-173 tok/s generation with a DSpark speculative draft on a coding prompt; the LocalMaxxing speed test measures 268.6 tok/s. The upstream version the fork is based on fits at ubatch 512 and reaches 2.1k tok/s prefill and 65-78 tok/s generation with the same draft; upstream of 2026-12-06 reaches 4.6k and 113-121 tok/s. The model mixes recurrent state, sliding-window and full attention with a relative-position bias, and MoE experts.

Three findings carry the paper. First, generation time is spread over many small, latency-bound kernels: the weight-streaming kernels already run at 82-100% of the card's streaming rate, and in a fixed-expert 4-token benchmark step of 12.5 ms, emptying every small kernel saves 2.56 ms and removing their nodes as well another 0.63 ms; at the 2.50 committed tokens per step measured on the server, no single category is estimated at 1 ms per committed token (all together, a bound no change can reach, about 1.02 ms). Cutting kernel counts did not help; rewriting the costliest families, prefetching the next weights into L2 beside the attention and removing host waits took a step from 16.1-16.9 ms (v1) to 11.8-12.2 ms. Second, on this link prefill is held back by host-device traffic and synchronization as much as by kernels: removing waits for checkpoint copies, staging buffers and graph gaps raised server prefill by 19-88% across 2k-120k prompts in the sessions of 2026-11-29 and 30 (5.2-8.6k to 8.5-10.9k tok/s, absolute values unchecked, see section 3); v2 measures 7.7-10.0k tok/s on the prompts of this version (2k sent right after another prompt, see section 4). Third, memory decides what can run: the graph changes cut the compute buffer at ubatch 2048 from 13.5 GB to 0.8 GB, and parts kept in host memory brought the tracked device allocations to 22,726 MiB, under the driver's 22,993 MiB budget for the card.

The fork is split into a common layer and one branch per architecture, meeting at a few contact points: a generated fusion table, architecture options, model hooks, and graph opt-ins for inputs and numerical shortcuts. The common layer alone is 1.2-1.3x as fast as its base with upstream's numerics; the model-specific layer adds 4.5x prefill and 1.9x generation. Reviews of the split and repeated cold runs found races in the background state copies, one of which changed the greedy output of about one cold 105k-token request in ten, model-specific numerics in the common layer and a DSpark state the common graph did not read; after the fixes the common layer gives upstream's greedy output byte for byte on the tested prompts of four other models and of Inkling's upstream graph, draft acceptance included, and the four models' logits agree with upstream within the storage noise of the KLD check.

Changes were judged by in-session A/B comparisons, mostly ABBA, and by bit-identical greedy output, including long prompts re-sent with a partly reused cache; a change meant to alter the numerics was also checked by KL divergence against a CPU reference. Version 2 adds the generation work of 2026-12-01 to 2026-12-06 and re-measures v1, v2 and two upstream versions in one session.

## 1 Introduction

This hybrid model is hard to serve fast on one consumer GPU because its cost is spread over many small operations, not a few large ones. Inkling 2 Mini combines a recurrent controller, short convolutions, depth mixes across layers, sliding-window attention, full attention with a learned relative-position bias, and MoE experts. Each token touches all of these, so a decode step is a long chain of kernels of a few microseconds each.

The deployment adds two constraints. The GPU sits behind an eGPU link under WSL2, so every host-device copy and every synchronization is expensive. And the model nearly fills the card: WSL gives the 4090 a local budget of 22,993 MiB, nvidia-smi shows 23,364 MiB in use with the production server (24,072 MiB for v1), and the driver moves allocations past the budget to system memory instead of failing them.

This paper reports what made the model fast in that setting, what did not, and how the resulting changes were split so that the next model can reuse the generic half. Version 2 adds the generation work of 2026-12-01 to 2026-12-06, measures v1 and v2 side by side, adds a comparison with the latest upstream, and states which earlier numbers the guest-clock fault leaves unchecked.

## 2 System and workload

| Item | Setting |
| --- | --- |
| GPU | RTX 4090 24 GB (sm_89) on an eGPU link (Thunderbolt 3), driver 610.47; default clocks |
| Host | laptop with an i9-13900HX, Windows with WSL2 (Ubuntu 22.04); guest clock checked, systemd-timesyncd off |
| Target model | Inkling 2 Mini, UD-Q4_K_XL, 16.4 GiB, weights as published |
| Draft model | DSpark draft, Q8_0: 3 layers plus the target's LM head, cut to 40,960 of 200,058 vocabulary rows (v1: the full head) |
| Server | llama-server, context 131072, one slot, ubatch 2048, draft n_max 3, backend sampling, token embeddings in pinned host memory, fixed-order MoE sum, `--cache-ram-min-tokens 1024` |
| Production build | 5081c2ba4, measured as f1ee40935 before the fixes of sections 4 and 8 (branch `inkling-v3`), whose goldens and 105k cache-reuse test `arch/inkling2` df8a9a6b6 on `common` 99f5346fa reproduces; v1: 4daa09cf8 |
| Baseline | upstream llama.cpp 36d818e16 |

The workload is a chat server: long prompts (2k to 120k tokens) and multi-turn conversations that append a short reply each turn. Server prefill is measured on wikitext prompts of about 2k, 8k, 45k and 120k tokens. Generation uses three fixed prompts (a LocalMaxxing reasoning prompt, a hash-table explanation, a prime-number function) at 512 greedy tokens, and a 105k-token summary request for long context. The LocalMaxxing speed test is the external check.

## 3 Method

A change was kept only if an in-session comparison showed a gain, or a memory saving that something else needed, and it passed the exactness rule below. Single runs reversed a conclusion twice; run-to-run and session-to-session variance is about 5%.

- **Exactness.** From 2026-12-04 on, a change that claims to compute the same values (common-layer changes, refactors, data movement, kernel rewrites) must keep greedy output bit-identical: three prompts x 512 tokens, a 105k-token prompt sent cold, and the same prompt re-sent so that it reuses part of the cache. A lower KL divergence does not excuse a different greedy output. An Inkling-only change of the numerics is taken only when it is deterministic, no worse in KLD and top-1 agreement against a 32-chunk CPU reference (16,384 tokens), and worth its cost; two such groups were taken (section 6): fusions matched independent of buffer placement, and the tile list and head packing of the verify flash attention.
- **Throughput.** Builds alternate A, B, B, A in one session; the first request after a server start is dropped as cold.
- **Generation.** Greedy output, and with it draft acceptance, depends on the prompt and on the per-request nonce of the benchmark client, which moves tok/s by several percent. Changes are compared by milliseconds per verify step without a tracer (spread about 0.3%); the final verdict is the server's wall time per committed token.
- **Time to first token.** Separate server processes in ABBA order, cold and warm requests reported apart, p50 and p95 over 40 warm requests, outputs compared.
- **Memory.** Any change that adds more than about 100 MB is run with a 120k prompt before it is kept. A server is started only once about 22.9 GB of the card are free again: the driver returns a stopped process's memory lazily, and a server started into a card still holding it gave a different, recurring greedy output and twice hung WSL.
- **Attribution.** A subsystem's in-graph cost is measured by leaving it out of the graph, or by editing the captured CUDA graph so that every kernel of a category becomes an empty kernel or is removed. Kernel times come from a CUPTI activity tracer, because nsys cannot record kernels under this WSL2 driver; the tracer slows the host path about 2.5x, so host-side changes are judged without it.
- **Clocks.** The WSL guest clock ran up to about 6% off while systemd-timesyncd fought WSL's own time sync. It was disabled on 2026-12-03; absolute speeds before that date are unchecked, while ratios from one session are not affected. GPU clocks were locked from the Windows side from 2026-11-30, but the lock is lost on every Windows restart, and the locked memory clock (P2, 10,251 MHz) made decoding about 2% slower. All numbers new in this version run at default clocks.
- **Build hygiene.** Before each test: the build exited 0, the binary is the intended commit, and the changed library differs between arms. A WSL hang can leave 0-byte binaries that the build system considers current.

## 4 Results

Generation got 1.3x faster between v1 and v2 at the same prompts, and prefill ended about 3.5% below v1 at 45k and 120k, the price of a reproducible MoE sum, and above it at 8k. The table compares the two production builds in one session (2026-12-06, ABBA, a fresh server per arm, each with its own production options):

| Production build | v1 (4daa09cf8) | v2 (f1ee40935) |
| --- | --- | --- |
| ms per verify step (warm) | 16.1-16.9 | 11.8-12.2 |
| Generation, LocalMaxxing prompt (tok/s) | 164-185 | 223-243 |
| Generation, hash table (tok/s) | 129-133 | 172-174 |
| Generation, prime function (tok/s) | 164-176 | 223-225 |
| Same output on every run | no | yes |
| Prefill 2k / 8k (tok/s) | 8,462-8,484 / 9,961-9,993 | 8,460-8,670 / 9,172-9,895 |
| Prefill 45k / 120k (tok/s) | 9,979-10,072 / 8,258-8,327 | 9,522-9,568 / 7,948-7,961 |
| VRAM in use (nvidia-smi) | 24,072 MiB | 23,364 MiB |

Generation is 512 greedy tokens, two runs per prompt and arm. v1 runs with the full-vocabulary draft and the atomic MoE sum it was published with; that sum is why its acceptance counts, and so its tok/s, differ between runs of the same request (hash: 265/738 and 277/699 tokens accepted), while v2 repeats them exactly. It also gives v1 most of its prefill lead at 45k and 120k: on the v2 code, the atomic sum adds 3.5% at 45k and 2.8% at 120k (2026-12-08, ABBA). The other 1% came from capturing each prefill graph in 8192-node chunks; a graph captured again before it was ever replayed now goes out in 512-node chunks, which brings 45k to 9,691-9,709 and 120k to 8,030-8,039 tok/s with generation unchanged. Summing the slots in order at the end of the down GEMM instead of in a separate kernel kept the output but ran 1% slower, and a fixed-point sum was no faster than that; what remains is the traffic of writing the slot rows and reading them back. The fix of section 8 for the rare output change costs 170 MiB of VRAM, and a prompt sent right after another without generating waits 35-45 ms for the previous checkpoint copy: 2k server prefill measured back to back drops from 8.3k to 7.7-7.8k tok/s, while time to first token, measured with generation between requests, is no worse (2k medians 346-351 against 354-362 ms, 8k 1,092-1,099 against 1,108-1,114 ms, final builds against f1ee40935). llama-bench pp2048 is 11,781-11,826 tok/s for v1 and 11,759-11,798 for v2 with the fixed-order sum; v1 reported 13,095 with the atomic sum and locked clocks.

Server prefill rose at every prompt length, most at 2k (tok/s, DSpark draft, ubatch 2048, 131072 context):

| Prompt | Start of 2026-11-29 | Production 0b68a2797 | Change |
| --- | --- | --- | --- |
| 2k | 5,200 | 9,773 | +88% |
| 8k | 7,500 | 10,934 | +46% |
| 45k | 8,600 | 10,478 | +22% |
| 120k | 7,200 | 8,548 | +19% |

The table shows how v1 got its prefill: server prefill rose 19-88% across prompt lengths over 2026-11-29 and 2026-11-30, on top of earlier kernel work. The gain shrinks with length as attention at depth takes a larger share of each ubatch: each 1k tokens of depth adds 1.27 ms to a 2048-token ubatch (177 ms at depth 8k, 304 ms at 112k), about 158 TFLOPS on the 8 full-attention layers. Short prompts were held back by host-device waits and checkpoint copies, which the changes in section 6 removed.

On the LocalMaxxing speed test, the external check, v1 ran at 200.8 tok/s (2026-12-01) and v2 at 252.7-265.8 tok/s over 7 runs on 2026-12-06 (submitted best 268.6), with 70-75% of draft tokens accepted; tok/s follows acceptance, which the client's per-request nonce changes. Time to first token on that test went from 116.8 ms (2026-12-05) to 95.7-97.6 ms. At long context a step after a 105k-token prompt takes about 17.7 ms, against 23 ms when first measured on 2026-12-03.

## 5 Where the time goes

A generation step of the production server takes about 12.0 ms without a tracer (16.1-16.9 ms for v1 in the same session): the 4-token verify graph, the 3-token draft graph, and host work between them. Traced in llama-bench at depth 1024, the verify graph went from 12.89 ms to 9.58 ms. Its kernels take 9.36 ms of that and the gaps between them 0.23 ms (v1: 11.42 and 1.48 ms), with 1,389 kernels on the main stream instead of 1,746. The draft graph was 1.19 ms when last traced (2026-12-04). By kernel family:

| Kernels of the 4-token verify | v1 (us) | v2 (us) | What bounds it |
| --- | --- | --- | --- |
| MoE experts, NVFP4 (layers 0-19) | 3,947 | 4,013 | bandwidth: 96% of the card's streaming rate on the distinct expert bytes; L2 serves the experts that several tokens share |
| Dense Q8_0 GEMVs | 2,268 | 1,591 | bandwidth; in v2 a side stream prefetches the next pass's weights into L2 during attention |
| Flash attention and its fixup | 850 | 852 | latency: about 13 us per call at short context |
| Gated controls | 758 | 615 | latency |
| MoE experts, Q8_0 (layers 20-23) | 731 | 583 | bandwidth |
| Depth mixes | 492 | 236 | latency |
| Router | 465 | 175 | was 4 blocks per row at ~120 GB/s; one block per row in v2 |
| Norms and q8 quantization | 439 | 277 | latency; fewer kernels after fusions |
| Convolution updates | 317 | 273 | latency |
| Relative-position bias | 313 | 94 | one kernel per pass in v2 |
| Other kernels | 834 | 647 | latency |
| **Kernels in all** | **11,415** | **9,356** | |

The large kernels are at the card's limit: the weight-streaming kernels run at 82-100% of the measured 938 GB/s and could return about 0.56 ms per step together, no single one 1 ms. The small kernels were bounded by editing the captured CUDA graphs of a 4-token llama-bench step (depth 1024, experts fixed to 20 distinct ones so every arm does the same MoE work) so that every kernel of a category became an empty kernel or was removed. Of a 12.49 ms step, emptying all small kernels saved 2.56 ms; removing their nodes as well saved another 0.63 ms, an upper bound on what their boundaries and dependency edges cost. Converted with the 2.50 committed tokens per step measured separately on the short server prompts, no single category is estimated to reach 1 ms per committed token; all of them together, a bound no change can reach, come to about 1.02 ms. Cutting kernel counts alone did not move the step; rewriting the four costliest families with their arithmetic unchanged took the step from 12.58 to 12.21 ms.

Two more limits shape every policy decision:

- **Verify rows.** A verify row costs about 1 ms (3 rows 12.0 ms, 4 rows 13.0 ms, 6 rows 14.9 ms at depth 1024 in v1), while an accepted draft token is worth several. Sweeps of n_max 1-6 put the optimum at 3 in v1 and again on later builds, and cutting low-confidence drafts gains at most 0.4% even with the measured costs.
- **The VRAM budget.** Under WSL the card's local budget is 22,993 MiB, but allocations past it succeed and are silently moved to system memory: past about 24,100 MiB in use a verify went from 13 to 63 ms for the rest of the run. v2 keeps parts of the layers that only their stacked copy needs in host memory and builds the prefill bias table in chunks, which brought tracked device memory from 24,112 to 22,726 MiB.

On the host side, graphs queued back to back start 8 us apart, but a launch into an idle GPU starts 75-190 us late (WSL2), and a kernel queued behind another stream's event 200-230 us late; v2 runs all contexts of a device on one stream. A captured linear chain also stalls 10-15 us after every 16 kernels; the side-stream L2 prefetch breaks the chain up, which is part of its gain. The host path from the verify's sync to the next draft launch is about 94 us, and a delay probe showed the host about 20 us ahead of the GPU there, so at short context the host is not on the critical path. At 105k it was: filling the 105k-column masks and indexes took about 0.55 ms per step until the fills read the cell positions directly.

## 6 Optimizations adopted

The gains came in four groups. Kernel and graph changes took llama-bench pp2048 from 2.1k (the fork's base upstream at its best ubatch) to 11.8k tok/s. Removing host-device waits raised server prefill by 19-88% over 2026-11-29 and 30 (5.2-8.6k to 8.5-10.9k tok/s then, absolute values unchecked). Generation work took a verify step from 17.4 ms at the start of 2026-11-29 to 16.1-16.9 ms in v1 and 11.8-12.2 ms in v2 (both measured again in one session): draft-side changes, kernels with fewer serial passes, weights prefetched into L2 beside the attention, fewer host waits between graphs and a reduced draft vocabulary. Long-context and time-to-first-token changes removed host work that a request paid at 105k tokens and before its first token. The table lists the changes with the largest measured effect; the tuning log holds all of them.

| Change | Layer | Measured |
| --- | --- | --- |
| **Prefill** | | |
| No dense FA mask when FA takes the mask from positions | common | -524 MiB VRAM; let ubatch 2048 fit (45k 6750 to 8650) |
| Checkpoint KV copied while the next ubatch runs | common | 8k 7493 to 7639, 45k 8660 to 8913 |
| Free-block cache for state buffers (fresh buffers were zeroed by THP, 15-40 ms per checkpoint) | common | 8k to 9571-9600 |
| Deferred input-upload sync, device-side waits, Q8_0 rows gathered raw | common | 2k 7114 to 9200 |
| FA KQ in FP16 accumulators | common | pp2048 at depth 32k 9195 to 9899; KLD 0.00248 to 0.00191 |
| Pinned KV cells for background checkpoint copies | common | 8k 10221 to 10934 |
| DSpark injections return only the last block_size + 1 rows (was 19 MB per ubatch) | common | GPU gap before each prefill ubatch 6.42 to 0.39 ms |
| Depth mix normalizes its own output | arch | pp2048 11524 to 11791 |
| **Generation** | | |
| Verify reads draft tokens on the device | common | ms per verify step -2.3% |
| DSpark greedy draft builds no sampled draws | arch | ms per verify step -1.9%; generation 153.8 to 159.4 |
| Control and depth-mix kernels: one launch for the q, k, v controls, norms done by the last block, one-pass mix | arch | tg128 at depth 1024 109.7 to 116.3 |
| A side stream prefetches the next pass's dense weights into L2 at each attention | arch | tg128 119.4 to 126.7, pp4 328 to 353 |
| Small host-device copies of a stream run as one kernel | common | ms per step 14.75 to 14.19 |
| Full-vocabulary sampler rows stay on the device until read | common | temperature 0.8: ms per step 16.18 to 14.15 |
| A second scheduler for batches with outputs, so the draft's two graphs are reused | common | ms per step 13.06 to 12.61 |
| One main CUDA stream per device (a kernel behind another stream's event starts 200-230 us late under WSL) | common | GPU idle per step 1.10 to 0.91 ms |
| Layer parts in host memory where only their stack is read; the prefill bias table built in chunks | arch | 24,112 to 22,726 MiB tracked device memory |
| Draft drafts from 40,960 of the 200,058 vocabulary rows (rows copied, no retraining) | model file | tok/s +3.9% mean over four prompts, greedy output identical |
| Fusions matched independent of buffer placement (class N: changes the greedy output, deterministic, KLD within noise) | arch | output now the same for any graph shape; KLD within noise |
| Flash attention with an indexed bias: K/V tile list from the mask and the three Q heads of a K/V head packed (class N; only graphs that pass an indexed bias reach it) | common | 105k GPU busy 17.91 to 17.14 ms |
| The F32 bias table of a verify in one kernel with its sink subtraction (bit-identical) | arch | short step 13.00 to 12.83 ms |
| Four small-kernel families rewritten with their arithmetic unchanged (control mix, conv update, depth mix, bias table) | arch | step 12.58 to 12.21 ms, bit-identical |
| **Long context** | | |
| Kept graph inputs: decode masks and the distance index upload only the 4 KiB chunks that changed | common | 105k: 22.32 to 20.76 ms per step |
| Decode mask and distance index filled from the cell positions on the host | common | 105k: 17.92 to 17.78 ms per step |
| **Time to first token** | | |
| Short slots not saved to the prompt cache (`--cache-ram-min-tokens 1024`) | common | 145 to 79-90 ms |
| Device type read once; CUDA graphs keyed by node count and shapes | common | first decode step -2.68 ms |
| No scheduler reserve when a slot gets back a sampler chain it was reserved with | common | p50 98.9 to 83.2 ms, p95 103.7 to 85.6 ms |
| **Serving** | | |
| Fewer server checkpoints near the prompt end | common | prompt time per turn 225-240 to 72-125 ms |

The largest prefill gains are not kernels. They are copies that no longer block the next ubatch, buffers that are no longer zeroed, and graphs that no longer wait for the host.

## 7 Negative results

More changes were dropped than kept, and the dropped ones bound what is left to gain. Each was measured and logged with its numbers; most are kept as patches.

| Attempt | Measured | Why it failed |
| --- | --- | --- |
| Draft cut by confidence (built after an offline model predicted +4.5 to +7.2%) | 5 of 6 prompts slower at ubatch 1536; at 2048 the per-size schedulers pushed VRAM to about 24,130 MiB, verify 13 to 63 ms | the offline model assumed a cut also shortened the draft block, which it does not; a verify row saves only 1 ms |
| Adaptive n_max from last step's acceptance | +3% offline | each verify size rebuilds its graph, up to 8 ms |
| Pausing the draft while it loses (adaptive drafting, two versions) | -11 to +11% by prompt, then within noise | greedy drafting beats plain decoding even on long-form text |
| One CUDA stream shared by draft and target | generation 146.4 to 145.9 | the gaps were not event waits; about 0.2 ms between back-to-back graphs is the floor |
| Double-buffered layer inputs (inject overlaps the next ubatch) | 8k 10437 to 9737 | the two streams contend on the GPU; a single run had shown a gain |
| Alternating two executable CUDA graphs | 8k 10613 to 9543 | slower |
| Kernel-count cuts (empty nodes, controller batching, norm-q8 fusion, q8 copies written by the producer) | within noise | small-kernel cost is work and latency, not launch |
| Fusing the per-pass chains (control down + mix + norm with grid barriers; conv + depth mix per token) | 16.3 to 35 us; 5.7 to 4.8 us per pass but the graph slower | a grid barrier costs 2-5 us, and one block per token leaves most SMs idle |
| One persistent kernel per pass (microbenchmark) | about 0.6 us per op saved, about 8% of a token at best | not built: the L2 write, sync and re-read of each op stay |
| CUDA graph chunking, one graph of child graphs, extra fork edges, the multi-stream optimizer | within noise, or slower at long context | launch latency grows with the graph; too few independent branches |
| PDL (programmatic dependent launch) | not possible | needs sm_90 |
| One-launch decode attention, three versions | tg128 120 to 98-111 | upstream's vector kernel is faster |
| Expert prefetch into L2 for the next pass (router run early, or last step's experts) | MoE call 45.7 to 38-41 us, the 4-token graph 10.44 to 10.5-11.9 ms | the local gain is lost to cache capacity and contention with the dense prefetch |
| Sharing expert weight loads across the 4 tokens of a verify | gate_up 67.4 to 72.0 us, down 35.8 to 39.7 us | L2 already serves the repeats; fewer busy blocks cost more |
| Coarse n_kv padding (2048 cells) with the verify FA split by visible block | 105k step 17.73 to 17.55 ms | a 105k prompt re-sent with part of its cache reused gave a different greedy output; reverted. A version with identical outputs did not gain (17.71 to 17.79) |
| Launching prompt graphs without capture; building the first verify graph ahead of time | illegal memory access; no VRAM for a second scheduler | the uncaptured path is not exercised on this setup; 22.73 of 22.99 GB are in use |
| Prefill kernel variants (register-direct NVFP4, 16-warp MoE GEMM, GQA packing, 3-stage ring) | +16 to +58% time, or register spills | the 64x64 warp tile leaves no register headroom |

Three lessons generalize. An offline model of a speculative policy must use the measured cost per verify row and the host-path cost, not throughput at a different n_max. Any change that allocates must be run long enough to see the VRAM cliff, because paging shows up as a sudden slowdown, not an error. And an exactness test must cover cache reuse and must not overcommit the card: the coarse padding passed the fixed prompts and failed only on a re-sent long prompt, while two exact changes looked inexact until every server start waited for the card's memory to come back.

## 8 Separating common and model-specific code

The fork is split so that a new model needs no edits to another model's code. The common layer must build and run every model on its own; an `arch/<name>` branch adds one model and only that model's files: `src/models/`, `ggml/src/ggml-cuda/arch/<name>/`, its section of FORK.md and its rows in the per-model tables of `src/llama-arch.cpp`.

The branch layers:

- upstream (ggml-org/llama.cpp)
  - `common`: generic kernels, backend APIs, scheduler, KV and state handling, server
    - `arch/<name>`: one model's graph, kernels, fusions and options
- contact points between `common` and an arch: the generated fusion table, arch options, model hooks, and graph opt-ins (inputs and numerical shortcuts)

Five mechanisms keep model code out of the common layer:

- **Fusion table.** `ggml_cuda_try_fuse` first calls the fusions defined under `ggml-cuda/arch/<name>/`, listed in a table that the build generates (so a static link keeps them, in a fixed order); each checks before it launches that the nodes it skips are not outputs and are not read after its range. Moving Inkling's fusions there took about 1150 lines out of `ggml-cuda.cu`.
- **Arch options.** `llama_set_arch_option(ctx, key, value)` replaces model-named API calls; the graph reads the value and graph reuse compares it.
- **Model hooks.** Virtual methods on `llama_model`, such as `reserve_as_embd()`, let an arch change a context decision without the context naming the arch.
- **Opt-in graph inputs.** A graph input layout that only some graphs read is requested by the graph. Without this, the common layer broke prefill of the upstream Inkling graph with a `get_rows` assertion, because the positions-only relative-position layout was on for every graph.
- **Numerical opt-ins.** A shortcut that changes results is off unless the graph asks: FP16 KQ accumulation in flash attention (`fa_prec_acc`), exact F32 OUT_PROD (`ggml_prec_set_acc`), and a MoE sum in any order (`moe_sum_any_order`, which Inkling enables only with `--arch-option inkling2.moe_sum_any_order=1`).

An external code review of the split (Codex) found faults that were also in the production build: a background state copy could write into a buffer after a failed save, a memory clear or a dropped checkpoint; the FP16 attention accumulation and an exact OUT_PROD applied to every model; a fusion skipped a node without checking that it was unused; and the fused MoE sum was not reproducible. Each fault was fixed and tested:

| Check | Result |
| --- | --- |
| State-copy lifetime, a test that holds the copies at a hook (failed save, clear during save, reused checkpoint block) | 3 of 3 fail on the old code, 3 of 3 pass |
| Server stress: cancels during checkpoint copies, restores, slot save/restore | no errors, before or after |
| Four other models (LFM2-1.2B, Llama-3.2-1B, Qwen3-1.7B Q8_0, Qwen3-0.6B BF16) on both layers | logits within the storage noise of the KLD check, the same as upstream against itself; greedy text byte-identical (5 prompts x 384 tokens) |
| Inkling, 4-token batches | KLD 0.002375, as before |
| Inkling, 512-token batches | KLD 0.002160 on every run (was 0.00221-0.00239) |
| Inkling server with its options, ABBA against the old build | prefill 2k 9.5k vs 9.5k, 8k 10.2k vs 10.0k; generation equal |

The byte-level comparison found one more fault the KLD check could not see: a fusion of SiLU and multiply that also wrote the quantized blocks of the next product changed LFM2's greedy text. It was bisected and removed. `scripts/check-common-layer.sh` finds no model name in the code the common layer adds; the two lines inside upstream's DSpark decoder carry an explicit exception marker.

The layers were sorted twice more as the tuning went on. On 2026-12-03 the 17 generic changes made on `arch/inkling2` since the split moved to `common`, leaving the combined tree identical. On 2026-12-05 the decode mask fill moved to `common` and a DSpark weight placement moved to the arch branch. Each time `common` was checked against upstream on the four other models: KLD 0 at ubatch 512 and 1, greedy bytes identical with and without backend sampling, and a speculative pair identical. Production no longer enables `moe_sum_any_order`: with the atomic sum, greedy output varied from request to request even within one process, for about 5% of prefill speed.

Measuring for this version found two more faults in `common`, both invisible to the four dense check models. First, the DSpark draft kept its context state on the device, but the graph that reads those rows was on the arch branch: on `common` alone the draft ran with a zero state and accepted 87 of 335 tokens instead of upstream's 120 of 237. Second, three kernels summed or rounded differently from the reference for every model: a short-K F32 product and a skinny product in place of cuBLAS, and a top-k MoE fusion that multiplies by the reciprocal of the biased sum where the graph divides. Bisecting the greedy text of Inkling (upstream's graph) against upstream found the kernel commit, and switching each candidate off found these two causes, after the graph, the tensor offsets and the fusion decisions had been shown identical. The state read moved to `common`. The three kernels now run only on nodes flagged `GGML_TENSOR_FLAG_ANY_ORDER`, which a model sets for its whole graph through `graph_any_order()`; Inkling 2 and its DSpark draft do, so the production goldens are unchanged. `common` alone now gives upstream's text and acceptance on Inkling, with and without the draft.

A review of this version found the opposite fault as well: `arch/inkling2` carried generic CUDA changes, namely the flash-attention work for indexed biases, a fix to the flash-attention kernel routing and the CUDA graph chunk size. They moved to `common`, leaving the combined tree unchanged, and `scripts/check-common-layer.sh` now also fails when an arch branch changes a file outside its own.

Running the backend tests on the moved code found one more fault of `common`, older than this version: 6 to 14 of the 4,430 flash-attention cases failed with CUDA graphs and none without. The check that decides whether a captured graph can be replayed compared each source's address, shape and strides but not its type, so a bf16 case after an f16 case of the same shape replayed the f16 kernels. Upstream has the same gap but replays a graph only after a repeated call; this fork captures every graph. With the type compared, all 21,095 backend tests pass, and the outputs above are unchanged.

Repeated cold runs of the 105k-token test found a fault that timing decided: about one cold request in ten gave a different greedy text, from one token of the second verify after the prompt on. The cache state after the prompt was the same on every run. A checkpoint taken 1,024 tokens before the end of the prompt is copied in the background, and the copy pins the cache cells it reads. When the next tokens would reuse a pinned sliding-window cell, the slot search took other cells, so the cell order, and with it the order the attention sums in, depended on whether the copy had ended. Upstream has no background copies and no such fault. A batch that would reuse a pinned cell now waits until the copy has read it, and the sliding-window cells of a save are copied on the device when it is made, so they are never pinned and nothing waits for them. Tests that hold a copy at a hook give other logits and other cells on the old code and the same on the new, and the wait is free of races under ThreadSanitizer. Every cold run since the fix gives the same text (over 100 across its versions, 13 on the final builds, against 3 of 3 differing on the old production build in the same session); the checks against upstream above are unchanged; section 4 gives its cost.

## 9 How much transfers to other models

Upstream supports Inkling 2 Mini, so a fair comparison runs each build where it fits in memory. At ubatch 2048, the fork's base upstream (36d818e16) has a compute buffer of 13.5 GB and needs 31.4 GB of the 24.5 GB card: the driver pages, server prefill of a 2k prompt falls to 34-47 tok/s, and DSpark generation to 5 tok/s. Upstream has moved on since: on 2026-12-06 it fits ubatch 2048 and is much faster. The table compares each build at its best fitting ubatch, all in one session on 2026-12-06 and 07 at default clocks.

| Build | Best ubatch | llama-bench pp2048 (tok/s) | Generation with DSpark (tok/s) | 4-token batch at depth 1024 (tok/s) |
| --- | --- | --- | --- | --- |
| Upstream 36d818e16 (the fork's base, 2026-11-25) | 512 | 1,964-2,106 | 65-78 | 151-154 |
| Upstream 2ed8d0971 (2026-12-06) | 2048 | 4,002-4,603 | 113-121 | 247-249 |
| Common only (4599b8442) | 512 | 2,624-2,631 | 81-96 | 170-171 |
| Common + arch/inkling2, v1 (4daa09cf8) | 2048 | 11,781-11,826 | 140-144 | 291-292 |
| Common + arch/inkling2, v2 (production f1ee40935) | 2048 | 11,759-11,798 | 168-173 | 346-347 |

Generation is one coding prompt, 200 greedy tokens, the full DSpark draft, server at 32k context, two runs per server and two servers per build in ABBA order; every build accepts 120 of about 236 drafted tokens, so the column compares speed at equal acceptance. The 4-token batch has the shape of a verify. Both arch rows use the fixed-order MoE sum (v1 reported 13,095 tok/s with the atomic sum). The v2 row was measured on the production tree; arch/inkling2 df8a9a6b6, the same code after the fixes of section 8, gives the same goldens and 105k results. The common row was measured on 4599b8442; the tagged `common` 99f5346fa adds the commits moved from the arch branch and the CUDA graph and cell-placement fixes of section 8 and the prefill graph chunks of section 4, and was checked for identical output, not timed again.

Ratios here are taken between the midpoints of the ranges. The common layer alone, with upstream's numerics, is 1.29x as fast as its base in prefill, 1.24x in generation and 1.12x on the 4-token batch. The arch layer adds 4.5x prefill, 1.9x generation and 2.0x on the 4-token batch. Part of its prefill gain is memory: its graph changes cut the compute buffer at ubatch 2048 from 13.5 GB to 0.8 GB (32k context), which is what let the larger, faster ubatch fit when upstream could not. Against the latest upstream the lead is smaller but large: 2.7x prefill, 1.46x generation and 1.40x on the 4-token batch.

The common layer's parts apply to other models of the same kind:

- background checkpoint copies, pinned KV cells and the state-buffer cache, for any model that checkpoints recurrent or SWA state;
- tiled MoE kernels and batched copies, for MoE models;
- device-side draft tokens and verify, for any speculative draft;
- flash attention with a positional bias, for models with relative-position attention.

Models differ most in what limits them. Inkling's decode time is spread over many small latency-bound kernels and its prefill is held back by memory and host-device traffic, so model-specific graph rewrites and fused kernels paid off. A large dense model is usually bound by weight bandwidth, where fused kernels matter less and GEMV kernels and quantization formats matter more. The first step with a new model is a profile (kernels and time per token, bandwidth reached by the large kernels) and a check that its graph fits at the intended ubatch.

## 10 Limitations and conclusion

All numbers come from one machine, one model and one quantization. The eGPU link and WSL2 make host-device traffic far more expensive than on a native PCIe host, so the gains from removing transfers may be smaller elsewhere. Generation depends on draft acceptance and was compared as milliseconds per verify step or at equal acceptance; the upstream comparison uses one prompt and a 32k context, not the production 131072. Absolute speeds measured before 2026-12-03 ran with a guest clock up to 6% off and are unchecked; ratios within a session are not affected, and every number new in this version was measured with the clock checked.

What is left of the step is mostly dependency latency. The weight-streaming kernels could return about 0.56 ms per step at the card's limit, and removing every kernel boundary at most about 0.6 ms, which bounds what a persistent kernel would win by boundary elimination alone (keeping values on chip between ops is not part of that bound); no single small-kernel category is worth 1 ms per committed token. At 105k tokens a step is about 5.5 ms longer, most of it the full-attention layers reading their K/V cache at about 94% of the streaming rate.

The practical result is a serving setup at 11.8k tok/s prefill (llama-bench) and 168-173 tok/s generation on a coding prompt, 268.6 tok/s on the LocalMaxxing speed test, with greedy output that is the same on every run. The fork's model-specific code is confined to one branch: a new model starts from the common layer, which keeps upstream's numerics unless a model's graph opts in and reproduced upstream's output on the models and paths tested, adds its own `arch/<name>` branch, and opts into faster numerics only through its graph.

## Code

The code is at [github.com/ngc-shj/llama.cpp](https://github.com/ngc-shj/llama.cpp), tag `inkling2-paper-v2`: branch `common` (99f5346fa, the generic layer over upstream 36d818e16) and `arch/inkling2` (df8a9a6b6, Inkling 2 Mini on top of it). Production runs branch `inkling-v3` (5081c2ba4). Tag `inkling2-paper-v1` keeps the code of version 1, branch `inkling-exp2` the tuning history whose commit hashes version 1 cites, and `llama.cpp/INKLING-TUNING.md` of [github.com/ngc-shj/inference-deploy](https://github.com/ngc-shj/inference-deploy) (branch `docs/inkling-tuning`) logs every change since, adopted or dropped, with its measurement.
