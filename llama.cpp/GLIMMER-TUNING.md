# Muse Glimmer 1.5 30B on ul9c: tuning log

Muse Glimmer 1.5 30B (INT4 Q4_K) with the DFlash draft, served by llama-server on ul9c: WSL2, one RTX 4090 24 GB on an eGPU link (UUID GPU-848cdd43-17a2-335a-81c4-c2b26738055e). Fork github.com/ngc-shj/llama.cpp, layers as in `FORK.md` (upstream -> `common` -> `arch/<name>`).

This file records what was adopted and what was tried and dropped, with the measurement that decided it, in the form of `INKLING-TUNING.md`. Numbers are server tok/s unless stated.

## Upstream baseline (8fc9d4a59)

| test | result |
|---|---|
| LCB 32k (`run-lcb.sh`) | 39/40, 135.8 tok/s, 1,912 s, 17.9 GB |
| lmx reasoning-v1, 1024 tokens (`run.sh`) | 161.2 tok/s, acceptance ~31% |

The 256-token lmx run (441.7 tok/s) is not used: the model echoes the prompt there.

## Rebase of common onto upstream 8fc9d4a59 (2026-12-22)

`common` 4552edd3d (78 commits over de96f03cd) rebased onto 8fc9d4a59 as branch `common-8fc9d4a59` (70 commits). Where upstream and the fork both implement a feature, upstream's version is kept and the fork's dropped; fork-only features are re-layered on upstream's code; what does not port is deferred to the rebase of `arch/inkling2`.

Upstream changes that met fork code, and what was done:

| upstream | fork code | result |
|---|---|---|
| #33180, #33995 indexed bias in the FA MMA kernel, GQA grouping | MMA bias machinery (positional bias, bias segments, K/V tiles from positions, pipelined one-head kernel, FP16 KQ accumulation) | upstream kept; fork's not ported. CUDA reports the positional bias unsupported (`get_best_fattn_kernel` NONE), `llama_fa_pos_bias_supported` falls back to the materialized bias. Deferred to `arch/inkling2` (only Inkling builds positional biases) |
| #34392 BF16 short-row mat-vec | BF16 short-K mmvf (348602900) | upstream kept, fork's dropped |
| #34122 convert scratch (q8_1 rows written by the producer) | q8_1 reuse across products of the same src1 | kept, used only when upstream's lookup misses |
| #34725 split of common.cuh, `mm.cu` | glu_param (SITU GLU), short-K / skinny F32 matmul, tiled NVFP4 MoE, arch fusion table | re-layered on the new files |
| #34202 draft context shares the target's compute buffers (child scheduler) | deferred uploads, `sched_other` | deferred uploads set on the child too |
| #34340 DSpark greedy draws no chain | DSpark device state rows | device rows without host rows count as greedy |
| #34101 checkpoint thinning | background checkpoint copies | `ckpt_wait()` before each erase |
| #33562 `preempt_slot` | deferred drafts | the victim's deferred draft is collected before cleanup |
| #32303 disk prompt cache | `cache-ram-min-tokens` | both kept; save goes through upstream's `prompt_save(slot)` |
| #34398 `ggml_backend_sched_fit_graph` | kept inputs, deferred uploads, host weight reads | wait for uploads, then fit |
| internal async ops | graph chunking, xfer batching, shared stream | chunks cut only with no internal async op open; synchronize flushes xfers, then serves async ops |
| #35075 split of test-backend-ops.cpp | argmax cases, `GGML_OP_COUNT` | moved to `tests/test-backend-ops/` |

Commits skipped (all FA MMA bias work, or gates of dropped kernels):

- de1ca6218 skip the bias gather for padding query columns in the indexed FA bias
- ec4203666 spread the visible K/V blocks of a verify over its stream-k ranges
- 37873f429 pack the GQA heads of a verify with a per-head indexed bias
- 5a17155dc gather the GQA bias of a verify query-major
- bffd30bce overlap the K preload with the bias gather, skip empty stream-k ranges
- f1be26172 send FA calls the pipelined one-head kernel cannot read to the tile kernel
- c7b11e35e the mma kernel takes an indexed bias only where the graph allows F16
- 09842649d the BF16 short-K mat-vec only on graphs that accept another summation order

The CUDA build on ul9c first failed in the two fork-only files `moe-tiled.cuh` and `xfer-batch.cuh`: they included `common.cuh`, which after #34725 no longer defines `ggml_backend_cuda_context`; they include `common-context.cuh` now (and `moe-tiled.cu` `common-float.cuh`), squashed into the commits that added them. Final branch head 6c7396892.

Checks (2026-12-22, ul9c, production stopped, upstream build `~/src/llama-glimmer-upstream`):

- Mac build (CPU + Metal) and CUDA build pass; `scripts/check-common-layer.sh 8fc9d4a59 common-8fc9d4a59` passes (notes only).
- `upstream-check.sh`: LFM2-1.2B Q8_0, Llama-3.2-1B Q8_0, Qwen3-1.7B Q8_0, Qwen3-0.6B BF16 and Inkling 2 Mini (upstream graph): KLD against upstream 0.000000 at ub 512 and ub 1, top-1 100% (Inkling ub 1 99.951 +-0.049%), greedy md5 the same on all five. `test-backend-ops -o FLASH_ATTN_EXT` CUDA 4959/4959.
- Greedy md5 upstream vs common with drafts: Glimmer without draft, Glimmer + DFlash n_max 15, Inkling without draft, Inkling + DSpark n_max 3: the same on all four. This covers the deferred uploads on a child scheduler (DFlash) and the DSpark greedy detection with device state rows.

Still open: `preempt_slot` with a deferred draft and background checkpoint copies of the victim; `sched_other` swapped on a child context (DSpark only); the commit messages of the kernel commit (5416ad436 before the rebase) still describe the dropped FA work.

## Goldens (common-8fc9d4a59 6c7396892, upstream graph)

Made 2026-12-22 on the 4090, a fresh server per run, two runs each; both runs gave the same values.

| check | arguments | result |
|---|---|---|
| CPU reference `~/work/glimmer-rebase/cpu32.kld` | wikitext-2 test, c 512, 32 chunks, CPU, `-fa off` | PPL 6.2485 +-0.17874 |
| KLD / top-1 vs cpu32, CUDA `-fa on` | ub 512 / 16 / 1 | 0.002155 / 0.002186 / 0.002200 (+-0.00007); 98.051 / 98.150 / 98.113% |
| greedy md5, 3 x 512 tokens | `-c 8192`, no draft | `hash 01433948a94e \| prime 941ff2bd0acb \| press 4484ea38a313` |
| greedy md5, 3 x 512 tokens | `-c 131072`, DFlash n_max 15 | `hash 79aa31fe4898 \| prime a7c135322b76 \| press 76b67315feb5` |
| long prompt (~105k), cold then 3 re-sends (97092 tokens reused) | `-c 131072`, DFlash n_max 15 | `81f082f3`, cold and every re-send |

The no-draft and DFlash md5s are the upstream build's too. With and without the draft they differ, on upstream as well: a 16-row verify sums in another order than a decode step, the known CUDA counterpart of the Metal exception in `TUNING.md`. Not yet run: `cold.sh 20` for the determinism of the long prompt, and peak VRAM at 131072.

Long prompt, 20 cold runs (`cold.sh 20`, DFlash 15, c 131072): `81f082f3` 20 of 20. Peak VRAM over those runs 19180 MiB of 24142.

## Model

52 layers, dense (no MoE), n_embd 6656, sliding window on 3 of 4 layers, a sigmoid gate on the attention output, pre and post norms around attention and FFN, final logit softcap, vocabulary ~200k. Weights 15.69 GB (Q4_K), of which ~14.93 GB are read per decode step (the token embedding is only gathered): at the card's 938 GB/s, 15.9 ms per step. DFlash draft 1.88 GB: a block of 16 drafted in one pass, conv layers and a selector over the target's hidden states.

## Where the time goes (2026-12-22, common-8fc9d4a59, short prompts)

Untraced server, `client.py gen` (3 prompts x 512 tokens, two runs each), c 131072, fresh server per arm, U C U C then without draft:

| arm | hash | prime | press | accepted / drafted |
|---|---|---|---|---|
| upstream, DFlash 15 | 97.6-98.9 | 135.7-136.7 | 91.6-92.0 | 359/2254, 403/1578, 349/2369 |
| common, DFlash 15 | 98.5-102.2 | 142.4-142.8 | 95.5-95.9 | the same |
| upstream, no draft | 50.9 | 50.8-50.9 | 50.8 | |
| common, no draft | 51.8-51.9 | 51.9 | 51.9 | |

common is 2-5% faster than upstream with the same tokens. The draft accepts 2.2-3.8 of 15 tokens per step (16-26%).

CUPTI kernel trace (`~/work/arch/libktrace.so`, same requests; `~/work/glimmer-rebase/stepana.py`, graphs split at GPU idle > 300 us). Traced step periods are about the untraced ones (hash ~34 ms per step untraced).

| per step, median | DFlash 15 | no draft |
|---|---|---|
| period | 33.1 ms | 19.5 ms |
| target graph (16 rows / 1 row) | 22.7 ms | 18.6 ms |
| of it: Q4_K matmuls | 18.4 ms (`mul_mat_q_few`, 402 calls, ~810 GB/s) | 16.2 ms (`mul_mat_vec_q`, 362 calls, ~920 GB/s) |
| of it: flash attention, norms, quantize, rest | 4.3 ms | 2.4 ms |
| draft graph | 3.6 ms (mmq 2.5, `mul_mat_f` 0.3, `k_bin_bcast` 0.16) | |
| small graph after the verify (35 kernels) | 0.35 ms | |
| GPU idle | 6.5 ms: 4.5 after the verify, 1.1 before the draft, 0.76 before the next verify | 0.8 ms |

Of a DFlash step: target 69%, GPU idle 20%, draft 11%. The 4.5 ms idle after each verify is host time; 16 rows of F32 logits over a 200k vocabulary are 12.8 MB, which at the eGPU link's few GB/s takes about that long (not yet confirmed). The 16-row verify costs 4.1 ms more than a 1-row decode, while 2.2-3.8 drafted tokens are accepted.

## Adopted

| change | correctness | measurement |
|---|---|---|
| `--backend-sampling` on the target (preset; the draft samples on the device by default) | class E: goldens, 105k cold and three re-sends unchanged (`81f082f3`), 5 of 5 cold | A B B A A B, DFlash 15, c 131072: hash 99.3-102.5 -> 112.1-114.3, prime 142.4-143.1 -> 160.1-161.2, press 95.8-96.4 -> 106.8-107.3 tok/s (+11-13%), same acceptance. Trace: GPU idle per step 6.5 -> 1.4 ms, the 4.5 ms after the verify gone (it was the host reading 16 rows of logits); step 33.1 -> 29.8 ms. The verify graph grows by the sampler chain, ~1 ms per step (top-k, top-p, min-p per row) |
| common 0c9b9e074: a greedy chain on the backend drops its cuts (top-k, top-p, min-p; kept when a non-cut sampler follows them) | class E: goldens and 105k (cold and three re-sends) unchanged; test-backend-sampler 18/18 on CUDA and Metal, the new case fails without the change | A B B A A B with `-bs`: hash 112.0-114.8 -> 117.2-119.6, prime 160.5-160.9 -> 167.7-168.2, press 107.0-107.5 -> 111.8-112.2 tok/s (+4%) |
| common 28b0b6c36, f7adf4048, a58934cf3: few-row MMQ reuses its q8_1 copy of src1 (q/k/v/gate and FFN gate/up quantized once, 208 fewer kernels per verify); DFlash2 keeps a graph each for injections and blocks (`LLAMA_DFLASH_ONE_GRAPH` reverts); the lattice copy takes only the top_k * (top_k + 1) values per row | class E: KLD ub16 0.002186 / ub1 0.002200 and top-1 unchanged, goldens and 105k (cold and three re-sends) unchanged | speed first, N O O N vs 0c9b9e074 (second pass of each prompt): hash 118.7-119.5 -> 121.3-121.6, prime 167.9-168.1 -> 170.4-170.9, press 111.9-112.1 -> 113.6-113.8 tok/s (+1.5-2%). Draft context graphs rebuilt per step 100% -> 4% (`LLAMA_HOST_TIME`), host prep 0.27 -> 0.16-0.24 ms per step |

| common eebb9b294 + 399280845: a greedy DFlash2 draft walks its lattice in the graph and writes the draft tokens to the token device buffer, the verify reads them there and is queued right behind the draft (`LLAMA_SPEC_DEV_TOKENS=0` reverts); a context sharing compute buffers with another (draft and target, upstream #34202) waits for it on the device instead of the host on CUDA (`LLAMA_SHARE_HOST_SYNC` reverts). Needs `-lm none`: with mmap the token embeddings stay in pageable host memory, the target cannot gather them from device ids, and the draft falls back to the host walk | class E: goldens (DFlash 15 and no draft, `-lm none` and mmap) and 105k (cold and three re-sends) unchanged; accepted counts identical | N O O N, `-lm none` both, vs a58934cf3: hash 123.0-123.3 -> 125.0-125.2, prime 173.0-173.4 -> 175.7-176.1, press 115.4-115.6 -> 117.3-117.5 tok/s (+1.5%); `-lm none` alone vs mmap on a58934cf3: +1.2%. Host wait for the draft 5.07 -> 0.27 ms per step; the 3.8 ms the verify then waited was `sched_sync_family` (host sync of the buffer-sharing context). VRAM 19,070 -> 19,092 MiB; with `LLAMA_SHARE_COMPUTE_BUFFERS=0` instead the same speed at 19,456 MiB |
| common 806d74c52: the few-row MMQ q8_1 buffer is also allocated inside a (relaxed) capture. Before it the buffer never existed in a captured graph, so the reuse of 28b0b6c36 never hit (debug count: 400 of 400 calls quantized again); the +1.5-2% credited above was the DFlash graph split and the lattice copy | class E: goldens and 105k unchanged | hash 124.9 -> 127.1, prime 176.1 -> 178.7, press 117.4 -> 119.2 tok/s (+1.5%) |
| common 1fd9a968e: few-row MMQ copies src0 with `cp.async.cg ... L2::256B` | class E (same math, a cache hint): goldens unchanged | prime 179 -> 185.8, press 119.4 -> 124 tok/s (+3.5-4%). L2::128B even with 256B; a whole-block `prefetch.global.L2` up front 175, rolling prefetch 4 / 8 stages ahead 174.5 / 178.7: dropped |
| common decb1e36d: consecutive few-row weight matmuls on one src1 run in one launch (q + gate, k + v, FFN gate + up; up to 4 members, tall and flat members split into two groups); graph_optimize moves a later same-src1 matmul behind the first within 64 nodes unless it feeds an ADD, ADD_ID, GLU or MUL_MAT (`GGML_CUDA_MM_GROUP=0` reverts). Each member keeps its own warp split of K, so the sums are unchanged | class E: goldens and 105k unchanged; group off equals the previous build | q + gate 38.4 -> 35.6 us, k + v 10.6 -> 6.3 us, FFN gate + up 180 -> 170 us. prime 186.7 -> 193.1 tok/s (+3.5%). The member selection must be branch-free with constant indices: a dynamic index copied the 120-byte group struct to the stack and cost 2.5% |
| common 21eb8474e: post-norm, residual add and the next pre-norm in one kernel (RMS_NORM MUL ADD RMS_NORM MUL), which also writes the few-row q8_1 copy for the following matmul. For up to 24 rows the residual input is kept alive to the second MUL (without it the allocator overlapped attn_norm with ffn_inp and half the chains could not fuse); a 1-row decode with a convert scratch keeps the MMVQ path | class E: goldens and 105k unchanged | 104 chains fused per verify. prime 193.1 -> 195.6 tok/s (+1.2%). VRAM 19,076 MiB |
| common 5f4419c18 + 8d749a650: k and v (the flat members of the q / gate / k / v group, 32 blocks on 128 SMs) run on a side stream beside the q and gate launch (`GGML_CUDA_MM_GROUP_FORK=0` reverts); the attention gate (sigmoid * attn) and the FFN SwiGLU write the q8_1 copy for the following few-row matmul in their own kernel (`GGML_CUDA_GATED_Q8=0` reverts) | class E: goldens (DFlash 15, no draft, `-lm none`, mmap) and 105k unchanged | env A/B on one build (second pass): hash 143.4 -> 144.4, prime 200.8 -> 203.0, press 134.2 -> 135.6 tok/s (+1%); each alone about half |
| common 2a5db2fb2: a deferred DFlash2 draft (the verify reads its tokens on the device) no longer copies its lattice to the host. The copy went to pageable memory through a staging buffer and the host waited there for the whole draft (CUPTI API trace: a 3.2 ms `cudaEventSynchronize` right after the draft launch), so the verify was queued only after the draft finished | class E: goldens and 105k unchanged | build A/B: hash 144.8 -> 147.3, prime 203.3 -> 206.3, press 136.0 -> 137.7 tok/s (+1.5%). GPU idle between draft and verify 369 + 77 -> ~70 us (median) |
| common 10849e6e4: the causal conv of a DFlash2 draft block (REPEAT, ADD, a MUL per tap, PAD, ADD chain: 6 kernels, 20 convs per draft) in one kernel with the same products and sums in the same order. Two convs per layer start before the matmul that makes their input: matched at the REPEAT, launched at the last ADD, alloc deps keep the input alive (`GGML_CUDA_DFLASH2_CONV=0` reverts) | class E: goldens and 105k unchanged, accepted counts identical | draft 334 -> 240 kernels, 3,269 -> 3,147 us; build A/B: prime 206.7 -> 207.8, press 137.8 -> 138.7 tok/s (+0.5%) |
| common 056c28d02: while short kernels run (norms, rope, FA, quantize), a side stream prefetches the next matmul group's weights into L2 (`prefetch.global.L2`, 4 MiB budget, 16 MiB when the window holds FLASH_ATTN_EXT; `GGML_CUDA_L2_PREFETCH=0` reverts, `GGML_CUDA_L2_PF_SMALL` / `_ATTN` set the budgets), joined at chunk cuts and the graph end | class E: goldens (DFlash 15, no draft, `-lm none`, mmap) and 105k unchanged | prime 195.6 -> ~201, press 130.5 -> 134 tok/s (+2.7%); no draft 51.9 -> 53.6 tok/s (+3.3%). VRAM 19,090 MiB |

ctest on ul9c at 399280845 (without test-backend-ops): 8 failures, all also at 0c9b9e074 (built separately in `~/src/llama-base8fc`) or environmental: test-jinja-py, test-conversion-fp8, test-kv-cache-scales (no torch), test-gguf-model-data (environment); test-llama-context and test-thread-safety abort with `CUDA error: the operation cannot be performed in the present state`, test-backend-sched fails `test_host_weight_read_by_several_splits`, test-moe-cache-ops fails `borrow`: the same on 0c9b9e074, and with `LLAMA_SHARE_HOST_SYNC=1` on 399280845. A fault of the common branch before this tuning, not yet investigated.

Env A/B on 0c9b9e074 (one gen + golden each): `GGML_CUDA_PDL=0`, `GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `GGML_CUDA_GRAPH_CHUNK_SIZE_RECAPTURED=8192`, `GGML_CUDA_NO_CUT_AT_JOIN=1`, `GGML_CUDA_GRAPH_OPT=1` (concurrent q/k/v streams) all within noise of the default, goldens unchanged. The 1.4 ms of gaps inside a verify graph are ~1 us per kernel boundary over ~1,525 kernels, not chunking or PDL: only fewer kernels shorten them.

## Sustained (common 0c9b9e074, `-bs`, DFlash 15, date pinned to 2026-12-22)

| run | upstream 8fc9d4a59 | common 0c9b9e074 + `-bs` |
|---|---|---|
| lmx reasoning-v1, 1024 tokens | 161.2 tok/s | 189.3 tok/s (+17%), TTFT 263 ms, prefill 1583 tok/s, 0 server errors |
| LCB 32k | 39/40, 135.8 tok/s, 1,912 s, 17.9 GB | 39/40, 162.0 tok/s (+19%; 257,306 tokens in 1,588 s of decode), 1,607 s, 18.1 GB peak, 0 server errors |

tok/s of LCB is the sum of the predicted tokens over the sum of their decode time, as for the baseline.

common 056c28d02, `-bs -lm none`, same lmx run: 239.2 tok/s (+26% over 0c9b9e074, +48% over upstream), TTFT 241 ms, prefill 1,726 tok/s, 0 server errors. LCB not yet re-run.

Trace notes (2026-12-23): the CUPTI trace shows a gap after every 16 kernels; it is the tracer's buffer flush. An untraced graph-launch microbenchmark (`~/work/gbench/gb.cu` on ul9c) shows in-graph boundaries of ~1 us, so traced busy time is the step time. At the norm-fusion build a verify is 23.9 ms busy, of which few-row MMQ 19.4 ms; then FA 0.74, unary 0.21, quantize 0.19, rope 0.19, set_rows 0.16, fixup 0.14, get_rows of the host-pinned tok_embd 0.10, logits scale / softcap / argmax ~0.1 ms.

## Tried and dropped

### 2026-12-22 (draft length)

`--spec-draft-n-max` with `-bs`, two passes in opposite order (tok/s; accepted / drafted):

| n_max | hash | prime | press | goldens |
|---|---|---|---|---|
| 15 | 110.8-114.3 (359/2254) | 160.3-161.1 (403/1578) | 107.1-107.5 (349/2369) | as above |
| 11 | 107.6-109.9 (349/1768) | 161.2-161.8 (401/1186) | 109.8-110.0 (349/1748) | as above |
| 8 | 104.3-109.5 (345/1314) | 154.7-155.0 (394/920) | 110.1-110.7 (347/1293) | as above |
| 6 | 103.4-105.0 (323/1114) | 152.4-153.0 (382/770) | 115.9-116.3 (341/1017) | other |
| 4 | 93.8-99.6 (309/801) | 135.7-136.5 (364/585) | 109.2-109.7 (328/731) | other |
| 3 | 97.2-98.8 (304/618) | 122.4-123.3 (345/497) | 97.2-97.6 (301/625) | other |

15 and 11 are even on these prompts (code, `prime`, gains most from a long draft, as shi3z also found for DFlash on an Arc B60: https://note.com/shi3zblog/n/n76a4d5cf56cf) (hash -3%, press +2.5%); below 8 the lost acceptance outweighs the shorter verify. n_max stays 15; the real workloads (LCB, lmx) decide it if it is revisited.

### 2026-12-22 (the 16-row verify matmul)

The verify's Q4_K products run the few-row MMQ (`mul_mat_q_few<Q4_K, 2 column groups, 32-row tiles>`) at 760-820 GB/s in the graph, the 1-row mmvq at ~920. ncu (caches flushed, test-backend-ops at Glimmer's shapes):

| kernel, shape (m x k), columns | duration | DRAM | registers | blocks per SM (limit) | achieved occupancy | grid |
|---|---|---|---|---|---|---|
| few-row MMQ, 6656 x 19968 (ffn down), 16 | 103.5 us | 752 GB/s (76.5%) | 252 | 2 (registers, shared memory) | 13.7% | 208 (0.81 waves) |
| few-row MMQ, 19968 x 6656 (gate, up), 16 | 94.1 us | 825 GB/s (84.0%) | 252 | 2 | 16.2% | 624 |
| mmvq, 6656 x 19968, 1 | 84.5 us | 916 GB/s (93.3%) | 56 | 9 | 70.8% | 6656 |

Too few warps in flight: a block is 4 warps that split K, at most 2 blocks fit an SM, and the ffn down has 208 blocks for 128 SMs (80 SMs with two, 48 with one).

| tried | result | why dropped |
|---|---|---|
| `__launch_bounds__` min blocks 3 / 4 (registers 252 -> 168 / 128) | down 103.5 -> 104.2 / 101.5 us, gate/up 94.1 -> 93.6 / 101.6 us, q 16-col 22-27 us; occupancy unchanged (shared memory still allows 2 blocks; the grid is the limit); test-backend-ops MUL_MAT passes | no gain |
| 16- vs 32-row tiles (env override, test-backend-ops perf) | 32-row tiles faster, which the graph already picks; perf runs with the weights partly in L2 vary 50-75 us and do not match the graph's 98 us | measurement unusable for bandwidth, already the default |

What would help changes the summation order (class N): more blocks by splitting K over blocks (stream-k with a fixup, as the large MMQ does) or more warps per block over K. The warps' partial sums are added in a fixed order today, so any other split moves the numbers. Upper bound ~2 ms of the ~28 ms step (down 98 -> ~80 us, gate/up 91 -> ~81 us at 920 GB/s, x 52 layers).

Bar for implementing a candidate: at least 1 ms per generated token recoverable. With layers counted right (52, not 40) the optimistic MMQ bound is (98 - 80) us x 52 + (91 - 81) us x 2 x 52 = 1.98 ms per verify before any stream-k fixup, 0.56 ms per token at 3.56 tokens per verify: below the bar. If it is ever taken up, it is a new path that Glimmer's graph opts into, with the existing kernel left as it is for every other model.

### 2026-12-22..23 (fusion and the draft: recoverable time)

The chat template puts `Current date: <today>` into the system prompt (`strftime_now`), so the goldens moved at midnight with no change to the build (`hash 16eb331a2fc3` on 2026-12-23, both the new and a saved build). All checks now pass `--chat-template-kwargs '{"current_date":"2026-12-22"}'`; with it the goldens are the ones above again.

One traced run (common 0c9b9e074, `-bs`, DFlash 15, `client.py gen`, 3072 tokens over 863 verify graphs = 3.56 tokens per verify; `~/work/glimmer-rebase/chains.py`). Chains are the maximal runs of kernels between matmul and attention kernels in a verify graph (adjacent producer -> consumer, one stream). Saving = the chain's span minus its largest kernel, i.e. the whole chain fused into one kernel at the cost of its largest member:

| chain (between matmuls) | per verify | union | span | optimistic saving |
|---|---|---|---|---|
| rms_norm, rms_norm, quantize q8_1 (post-norm of attention / FFN output, then the pre-norm of the next block) | 101 | 624 us | 787 us | 514 us |
| rms_norm_mul_rope, quantize q8_1 (Q/K norm and rope) | 80 | 263 us | 434 us | 275 us |
| logits: scale, softcap, pad, 16 x argmax split/reduce, set_rows, xfer | 0.7 | 78 us | 281 us | 272 us |
| unary gated op (SwiGLU / sigmoid gate), quantize q8_1 | 102 | 341 us | 347 us | 147 us |
| set_rows K, V | 51 | 116 us | 119 us | 60 us |
| rest | | | | 132 us |
| all chains | | 1.77 ms | 2.35 ms | 1.40 ms = 0.39 ms per token |

Below the bar even fused completely: not implemented. The draft graph is 3.57 ms per verify (few-row MMQ 2.53 ms, `mul_mat_f` 0.30, 104 `k_bin_bcast` 0.16); it reads ~1.66 GB (5 layers of FFN and attention, conv projections, fc), 1.77 ms at 938 GB/s, so at most ~1.7 ms per verify = 0.47 ms per token: below the bar too. GPU idle is 1.37 ms per verify (0.39 ms per token). Step period 28.4 ms: verify 23.4, draft 3.6, idle 1.4.

The bar was lowered afterwards (2026-12-23): any class E gain is taken, 0.1 ms included. The items above are reopened under that rule.

### 2026-12-23 (after the L2 prefetch)

- Larger L2 prefetch budgets (`GGML_CUDA_L2_PF_ATTN` 24 / 32 MiB, `GGML_CUDA_L2_PF_SMALL` 8 MiB, both): within noise of 4 / 16 MiB (prime 199.9-201.2 against 201.3-201.4). Kept the defaults.
- A small first CUDA graph chunk, so the GPU starts while the host launches the rest (`GGML_CUDA_GRAPH_CHUNK_FIRST` 64 / 200 / 500 nodes, a test patch): prime 205.6 -> 206.0-206.8, hash and press unchanged. Within noise: not committed.
- lmx varies with the acceptance of the sampled output, not with the step time: two runs of the same build (2a5db2fb2) gave tokSOut 217.2 and 248.2 at 23.5-23.8 ms per draft-and-verify step in both (acceptance 0.26-0.30 against 0.30-0.32). A single lmx run does not rank builds 5% apart; the `gen` A/B (greedy, fixed prompts) does.
- L2 prefetch with real loads (`ld.global.cg`) instead of `prefetch.global.L2`, 128 blocks instead of 64, and real loads with 6 / 24 MiB budgets (test patch): all within noise (prime 207.0-207.8 against 207.4-207.8). The windows between the matmuls are already used up.
- `--spec-draft-sampling probabilistic` (class N: rejection sampling instead of match), lmx once: tokSOut 236.3, acceptance 0.25-0.32 as greedy, step 24.0 ms (the host walks the draft). No gain: not proposed.
- A plain streaming read on this RTX 4090 (`~/work/bw/bw.cu`, 150 MB per pass, buffers rotated past L2) peaks at 893-909 GB/s. Few-row MMQ runs at 827-912 GB/s per phase (lm_head 912, FFN gate + up 893): it is at the ceiling.

## Where the time goes (2026-12-23, common 10849e6e4)

A step is a draft (240 kernels, 3.15 ms) and a verify (1,069 kernels, 19.4 ms) plus ~0.2 ms of GPU idle: ~23.6 ms in `gen` and in lmx alike. The verify reads ~14.9 GB of weights (52 layers of 272 MB, lm_head 756 MB): 16.6 ms at 900 GB/s. Per layer 347 us, of which the four matmul phases 307 us; the rest is FA 12.3, the two norm chains 5.3 each, rope 4.4, the gated ops 5.6, set_rows 2.2, the FA fixup 1.6 us and the boundaries between them, partly hidden by the L2 prefetch. The draft reads ~2.6 GB (2.9 ms at 900 GB/s). The class E headroom left is the small-kernel time of the verify (~2 ms), which the dependencies in a layer serialize.

lmx over five runs of the builds since 2a5db2fb2 (tokSOut, the median of three iterations each): 217.2, 248.2, 236.6, 234.4, 223.4; mean 232. The iterations differ in their prompt (lmx adds a nonce) and so in acceptance (0.26-0.33); 250 needs ~6.0 accepted tokens per step at 23.6 ms, the runs average ~5.4.

## Class N: tree verification from the DFlash2 lattice (estimate, 2026-12-23)

The DFlash2 draft predicts all 15 positions of a block in one pass: each position has its top-16 candidates (independent of the path) and transition scores between neighbours. Logged under lmx (one run, 784 steps, `LLAMA_SPEC_DEV_TOKENS=0`, a debug patch), the target's actual tokens against those candidates (`~/work/glimmer-rebase/lat.py`):

| verify of | tokens per step |
|---|---|
| the greedy chain of 15 (now) | 5.21 |
| a best-first tree of 15 nodes | 5.65 (+8.4%) |
| 16 / 24 / 32 / 48 nodes | 5.67 / 5.80 / 5.89 / 6.03 |
| any path through the candidates | 7.84 |

The tree probabilities use the scores along the greedy path (the log holds one transition row per position), so the numbers are an estimate. At the same 16 verify rows the step time stays ~23.6 ms: lmx ~232 -> ~250 on average; 24 rows ~+11% minus the cost of the extra rows.

## Class N: tree verification (implemented, 2026-12-23)

Opt-in, off by default: with `--spec-draft-tree 0` (the default) and without `GGML_CUDA_GRAPH_CHUNK_FIRST` the goldens of every configuration are the ones above, re-checked after each commit (DFlash 15 and no draft).

| commit (fork / ul9c) | change |
|---|---|
| 1e3ba4a6a / 65b6e2b2a | `--spec-draft-tree`: the verify batch is a best-first tree over the DFlash2 lattice (path log-probability, anchor = candidate 0, children from the transition scores of the parent's candidate). Each node sits at pos0 + depth; the KV mask lets a tree token see the cells before the batch and its ancestors (`llama_set_tree`); after the walk the rejected cells are freed (`llama_tree_keep`). Server only, n_parallel 1, greedy match. test-kv-cache has a tree case that fails without the mask |
| 8666398db / 78ec68860 | `--spec-draft-tree N` takes the node count |
| 6cbe2da38 / 9c284c2f6 | `GGML_CUDA_GRAPH_CHUNK_FIRST` caps the first chunk of a captured graph (default 0 = off): on WSL2 the first launch of an 8192-node chunk costs ~450 us with the GPU idle |
| 2a7460ca5 / 1c7b9f4aa | the tree is injected into the draft context whole (tree mask) right after the verify, the rejected branches freed after the walk |
| 79d80e24f | a lone DFlash2 tree draft is built when it is collected (the server queues the verify with placeholders and rewrites positions); `LLAMA_SPEC_TREE_DEFER=0` reverts |
| db54fc885 | `--spec-draft-tree-temp T` divides the draft scores by T for the tree order (T = 1: the same tree) |

Goldens, date pinned (hash | prime | press):

| configuration | md5 |
|---|---|
| tree 15, T 1 | `4087904828f4 \| 412e5bee9529 \| a7582fd10667` |
| tree 15, T 1.4 | `79aa31fe4898 \| cd49d3094d89 \| 4f7892203dc5` |

Each is the same over two runs and with mmap. 105k long prompt, tree 15: `81f082f3` cold and three re-sends (r97092), the same as without the tree. Against no draft, tree 15 diverges about as early as the chain (token of first difference: hash 22 / 22, prime 89-108 / 24, press 125 / 125): the 16-row verify sums in another order, as with the chain.

lmx, five runs each (tokSOut):

| build | runs | mean |
|---|---|---|
| chain (DFlash 15) | see above | ~232 |
| tree 15, first version | | 266.8 |
| + whole injection | 265.9 / 268.3 / 274.0 / 275.3 / 294.6 | 275.6 |
| + defer, T 1.4, `GGML_CUDA_GRAPH_CHUNK_FIRST=512` (preset) | 273.5 / 278.6 / 265.3 / 285.2 / 276.2 | 275.8 |

`gen` with the tree: prime ~252, press ~160, hash ~156 tok/s; step ~23.1 ms (chain 22.59). GPU idle per step 1.35 ms (first version) -> 1.07 (whole injection) -> ~0.42 ms (defer + CHUNK_FIRST 512).

Tried and dropped:

| tried | result |
|---|---|
| tree 24 / 32 nodes | `gen` prime 197 / 181 vs 231: few-row MMQ stops at 16 rows |
| `GGML_CUDA_GRAPH_CHUNK_SIZE` 4096 / 2048 / 1024 | no change |
| `GGML_CUDA_GRAPH_CHUNK_FIRST` 256; 1536 / 2048 / 3072 | worse; no gain over 384-512. On the chain path 512 is slightly worse, hence off by default |
| `LLAMA_KV_PAD` 1024 / 2048 | step 23.23 / 23.83 ms, slower |
| a static tree shape | offline estimate equal to the chain |
| tree temperature per depth band, depth bonus | overfit to the replayed log or worse |

Tree temperature by offline replay of full lattice logs (`treesim2.py`, 99% agreement with the live tree at T 1): lmx T 1.2 +0.6%, T 1.4 +1.05%, T 2.0 -1%; the `gen` prompts flat. TTFT with and without CHUNK_FIRST 512: no systematic difference. Host per step: `yield_to_queue` already optimal, pre-decode host work 0.1-0.25 ms; graph rebuilds over 6 requests 27 (target) / 34 (draft).

Gap trace of the preset (CUPTI, `gapnames.py`): per step 406 us between the end of the draft and the verify's input upload (the host reads the lattice, builds the tree, sets and launches the verify), 171 us from the upload to the first verify kernel, 65 us after the KV writes.

| commit (fork / ul9c) | change |
|---|---|
| b48a7b670 / 1d2978c4b | the draft graph builds the tree (`ggml_spec_tree`, CPU and CUDA, one warp) into device buffers; the target reads its tokens (token device buffer), positions (a tensor of their own) and mask (`ggml_tree_mask`: the row of each node's depth from a chain's mask, the tree columns from the ancestor bits) on the device, so the verify is queued right behind the draft; the cells move to their depth when the shape is read back (`llama_tree_reshape`). `LLAMA_SPEC_TREE_DEV=0` reverts to the host tree |

A first version read the positions through a view of the tree buffer: the view node sat between RMS_NORM, MUL and ROPE of the first layer's Q and broke that fusion (`rope_norm` once per verify in the kernel trace), and the goldens moved (`9b06084f4498 | 147c098f5360 | 5c32e9ede444`, 0 of 1000 trees and 0 of 2000 masks different from the host's in a debug check). With the positions a whole tensor the goldens are the host tree's.

Checks: goldens tree 15 T 1 (`-lm none` and mmap, which keeps the host tree), T 1.4, chain and no draft all as above; 105k `81f082f3` cold and three re-sends; test-backend-ops SPEC_TREE 5/5 and TREE_MASK 4/4 on CUDA; test-kv-cache has a case for the device mask and the reshape that fails without either.

| run (tree 15, T 1.4) | host tree | device tree |
|---|---|---|
| `gen` ms per step (CHUNK_FIRST 512) | 23.135 | 22.587 (-0.55 ms, -2.4%), same tokens per step |
| `gen` ms per step, no CHUNK_FIRST | | 22.603: CHUNK_FIRST no longer matters |
| lmx, five runs | 275.8 | 262.1 / 291.4 / 296.2 / 306.2 / 260.8, mean 283.3, 0 server errors |

LCB 32k with the preset (db54fc885, `-bs -lm none --spec-draft-tree 15 --spec-draft-tree-temp 1.4`, `GGML_CUDA_GRAPH_CHUNK_FIRST=512`, c 49152): 38/40, 234.3 tok/s (268,501 tokens in 1,146 s of decode; chain 0c9b9e074 162.0, upstream 135.8: +45% / +73%), 1,163 s wall (upstream 1,912), peak VRAM 18,164 MiB, 0 server errors. Failed abc321_e and abc325_f; the chain run failed abc338_f, which passes here. bench.py sends no temperature, so the server samples at its default temperature with a random seed and no two runs produce the same tokens: one problem in 40 is within run-to-run variance, not attributable to the tree.

## Faults in common fixed (2026-12-23)

The ctest failures that were there before the tree work, all in common. After the fixes ctest passes on ul9c (CUDA) and the Mac (Metal) except the three python tests that need jinja2, numpy and torch.

| commit (fork / ul9c) | failure | cause |
|---|---|---|
| be2219313 / 14f4f02b3 | test-moe-cache-ops borrow; test-backend-sched host_weight_read_by_several_splits ("copy callback ran 0 times") | the early upload of CPU split outputs and the async-inputs path took host weights before the copy callback, so a MoE batch uploaded all experts. Host weights now skip both when a copy callback is set |
| e6532af0b / 490812de2 | test-llama-context under `GGML_SCHED_DEBUG_REALLOC=1`: rf on 28 models (CUDA), replay on bailingmoe3 (Metal) | the graph optimizer adds scratch and dep nodes by shape, so a decode's node count differs from the reserve's; the scheduler replans in the existing buffers sized for that smaller graph, and the next larger graph of the same node count is replanned again, which the debug check took for an insufficient reserve. Only a growth of the buffers is reported now, as it already was for shared buffers. Bisect ends in the squashed base commits of common |
| d3c92f061 / 3049372e2 | test-llama-context with models in parallel, test-thread-safety ("operation cannot be performed in the present state") | one shared CUDA stream per device for all threads. It is now per thread; a draft and its target on one thread still share it |

The stream and callback fixes were checked against the full set: goldens tree 15 T 1 (`-lm none`, mmap), T 1.4, chain, no draft and 105k `81f082f3` all unchanged; `gen` step with tree 15 T 1.4 22.67 / 22.60 ms (22.59 before). The realloc fix only changes what is reported.

## After the device tree (2026-12-23, common 3049372e2)

Trace with kernels and runtime API on one clock (`libktrace_api.so`, `api.py`, `full.py`): a step is the verify (19.8 ms traced, GPU idle 0.24 ms) and the draft (3.3 ms, idle 0.12 ms). The verify's Q4_K few-row MMQ is 18.5 of it, at the read ceiling of the weights; the draft's MMQ 2.34 ms likewise. The idle left before the verify is the WSL launch of its first graph chunk (`cudaGraphLaunch` ~190 us host, the first kernel ~95 us after it).

| tried | result |
|---|---|
| `GGML_CUDA_GRAPH_CHUNK_FIRST` 32 / 128 / 512 with the device tree | step 22.61 / 22.57 / 22.60 against 22.61 ms; with 128 the idle moves to the boundary of the second chunk (its launch outlasts the first chunk), with 512 total idle 406 -> 335 us but no step change. Not taken |
| tree 23 (24 rows, 3 column groups of few-row MMQ) | `gen` step 23.33 ms, tokens per step +12% / +7% / +1.5% (hash / prime / press), mean `gen` 187.1 -> 193.4 tok/s; lmx three runs 265.7 / 266.6 / 287.6 against tree 15 285.3 / 273.9 / 277.6 |
| tree 31 with a 4th column group of few-row MMQ (opt-in `GGML_CUDA_MMQ_FEW_32`, a test patch; without it 25-32 columns go to MMQ and the step is 30.6 ms) | step 24.39 ms; lmx seven runs mean 284.1 against tree 15 284.6 (seven runs each, interleaved). No gain: reverted |
| tree 27 (28 rows, 4 groups) | `gen` step 24.44 ms, tokens per step as tree 23: worse |

lmx, tree 15 T 1.4 on the current build, seven runs: 285.3 / 273.9 / 277.6 / 294.5 / 294.8 / 274.2 / 292.2, mean 284.6.

Also found: test-backend-ops on CUDA aborted at MUL_MAT f32 x f32 with a batch stride of 1 mod 4 floats (`misaligned address` in cuBLAS's pointer-batched GEMM; upstream 8fc9d4a59 the same). Fixed in common (e462598b6 / 4589eab0d): inputs whose batch strides are not 16 byte aligned are copied into contiguous memory first. The SPEC_TREE and TREE_MASK tests left the sentinels uninitialized, so in a full run one case saw NaN in them: they are initialized now.

### Class N, the draft's read (2026-12-23)

| tried | `gen` step | tokens per step (hash / prime / press) | result |
|---|---|---|---|
| baseline, tree 15 T 1.4 | 22.60 ms | 3.56 / 5.28 / 3.88 | |
| draft lm head on the first 64k / 32k / 16k token ids (`LLAMA_DFLASH2_VOCAB`, a test patch; the rest at -inf) | 22.08 / 21.99 / 21.93 ms | 3.22 / 5.12 / 3.18; 2.81 / 4.20 / 2.86; 2.43 / 3.63 / 2.74 | the ids are not ordered by frequency: acceptance falls far more than the 0.5-0.7 ms saved. Dropped |
| draft requantized Q4_K -> Q3_K_S (1.88 -> 1.21 GB) | 22.17 ms | 3.01 / 4.03 / 2.94 | -0.43 ms per step for 15-24% fewer tokens. Dropped |

With the 32-column verify (above) and the tree size and temperature already swept, the class N levers on this model are spent at the current acceptance: the verify reads the target's 14.9 GB once per step, and every cheaper draft so far gives back more in acceptance than it saves.

Frequency-based draft vocabulary (no code change: the DFlash loader takes a draft `output.weight` of N target rows with a `d2t` map, `~/work/glimmer-rebase/mkvocab.py`). Counts from 88k tokens of the target's own outputs (48 prompts unlike `gen` and lmx, sampled at T 0.8, `corpus.py`) and the LCB replies of three runs: 7,502 distinct ids. The set is every observed id, the control and user-defined tokens, then the lowest ids up to N.

| N | `gen` step | tokens per step (hash / prime / press) |
|---|---|---|
| all 202,048 (checks the d2t path) | 22.64 ms | 3.56 / 5.28 / 3.88, as without d2t |
| 32,768 | 21.97 ms | 3.14 / 5.17 / 3.53 |
| 16,384 | 21.88 ms | 2.99 / 4.61 / 3.26 |
| 8,192 | 21.92 ms | 3.05 / 4.13 / 3.26 |

The vocabulary is long-tailed: 11-15% of the greedy `gen` tokens never occur in the 88k-token corpus, and 3.5-10% fall outside the 32k set. A miss ends the accepted run, so the 0.6-0.7 ms saved per step (3%) would need ~99.9% coverage, i.e. most of the vocabulary. Dropped.

## What is left per step (2026-12-23, common 92d1e7ad7, tree 15, T 1.4)

Two changes that need no code are faster, both measured on `gen` against 22.60 ms per step:

| change | class | `gen` step | tokens per step (hash / prime / press) | checks |
|---|---|---|---|---|
| `-ot token_embd.weight=CUDA0`: the token embedding (756 MB, Q4_K) in VRAM instead of pinned host memory. The gather of 16 rows read the host over the eGPU link: 52 us in the verify, 44 us in the draft | E | 22.51 ms (-0.09) | 3.56 / 5.28 / 3.88, unchanged | goldens tree T 1, T 1.4, chain, no draft and 105k `81f082f3` (cold, three re-sends) all unchanged. VRAM peak during the goldens 19,080 -> 19,800 MiB (19,938 with the 105k prompt) |
| draft with its 10 conv projections Q4_K instead of BF16 (222 -> 62 MB; `llama-quantize --pure --tensor-type selector=bf16 in out Q4_K_S`, every other tensor untouched, `~/work/glimmer-rebase/mkconv.sh`) | N (the draft, so the tree) | 22.44 ms (-0.16) | 3.58 / 5.39 / 3.88 | lmx, four runs each, interleaved: original 268 / 257 / 287 / 298.9 (mean 277.7), conv Q4_K 265.4 / 294 / 294.1 / 274.9 (mean 282.1) |
| both | N | 22.34 ms (-0.26, -1.1%) | 3.58 / 5.39 / 3.88 | goldens `01e9c126bba9 \| 841a28519178 \| 34ae08a624b2`, the same twice. 105k: cold `81f082f3`, the three re-sends `76c661cc` (equal to each other, not to the cold run; with the original draft all four are `81f082f3`) |

Conv projections as Q8_0: 22.47 ms, 3.61 / 5.57 / 3.61. Decided (2026-12-23): the token embedding in VRAM goes into the preset, about -0.09 ms per step with the original draft (the -1.1% is with the conv Q4_K draft); the conv Q4_K draft is not adopted (its lmx difference is within the run-to-run spread, and the file differs from the distributed one).

Tried and dropped:

| tried | result |
|---|---|
| the existing `nmt = 1` specialization of few-row MMQ for matrices under 8192 rows (`GGML_CUDA_MMQ_FEW_TALL_MIN`, a test patch) | 22.59 -> 22.76 ms, not taken. `nunits_stage` also goes 1 -> 2, so the K split of the warps and the sums change (class N): this is not a comparison of the tile height alone |
| a `nmt = 1, nunits_stage = 1` variant (same K split, 416 blocks) | not implemented: the bound is too small. Traced medians per layer: q + gate 37.0 us (30.7 MB, 830 GB/s), o 17.2 us (892 GB/s), FFN gate + up 168.9 us (885 GB/s), down 85.4 us (875 GB/s), lm_head 829 us (912 GB/s). q, o and down at 912 GB/s would give back at most 0.27-0.37 ms per step, 0.05-0.10 ms per token: under the bar of 1 ms per token. (The 752 GB/s of the ncu table above predates the L2 prefetch and `cp.async`) |
| tree 7 (8 rows, one column group) | step 21.75 ms (-3.8%), tokens per step 3.26 / 4.57 / 3.26 (-8 to -16%): worse |
| tree 11 | step 22.59 ms, tokens 3.58 / 5.28 / 3.63: worse |

Measured, not changed:

- GPU idle per step: 157 us before the draft (median 119, p10 15, p90 295), 73 us before the verify (70-73, constant). The first is the host between the verify's result and the draft's graph launch (~220 us of host work and kernel launches, then `cudaGraphLaunch` 150-190 us and ~95 us to the first kernel, less the ~290 us of verify kernels that still run after the result). Removing it needs the acceptance on the device and the draft queued behind the verify, as `draft_ahead` does for MTP: at most 0.7% of the step.
- Graph rebuilds in a 512-token request (`LLAMA_HOST_TIME` with a debug patch): the target's verify graph is rebuilt at the first verify, at each 256-cell step of the KV mask (twice; 0.3 ms build + 3.3 ms alloc, 2 ms uncaptured submit) and for each shrinking tree at the end of the token budget (five times, ~1 ms build and 2.5-4.5 ms submit). Estimated 15-25 ms per request, under 1% of lmx.

## Pre-flight of the production preset (2026-12-23, common 92d1e7ad7, test port)

Preset: `-ngl 999 -fa on --device CUDA0 -c 131072 -np 1 --jinja -bs -lm none --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 --spec-draft-tree 15 --spec-draft-tree-temp 1.4 -ot ^token_embd[.]weight$=CUDA0`, the original draft file, no tuning environment variables. `-ot` patterns are regular expressions searched in the name, hence the anchors; `[.]` instead of `\.` so that no layer of quoting (systemd, the preset file) can eat the backslash. Both forms were run and match the same tensor.

| check | result |
|---|---|
| slots, tree | `n_slots = 1`, `tree drafts enabled`, `DFlash2 tree of 15 nodes built on the device` |
| overridden tensors (`--verbose` load) | only the target's `token_embd.weight` (721 MiB, Q4_K), logged once in each of the loader's three passes; the draft file has no token embedding. VRAM +720 MiB |
| goldens, both cards visible and `--device CUDA0` | tree T 1.4 `79aa31fe4898 \| cd49d3094d89 \| 4f7892203dc5`, unchanged |
| 105k prompt | `81f082f3` cold and three re-sends |
| VRAM | 19,718 MiB after load; peak 19,938 MiB with the 105k prompt, 19,942 with 116,986 tokens, 19,926 with 130,164 tokens (the context limit less the reply): flat, the KV cache is allocated up front. The other card stays at 0 MiB. 24,564 MiB on the card |
| environment of the process | `CUDA_VISIBLE_DEVICES` (and `CUDA_DEVICE_ORDER`, `CUDA_HOME`, `CUDA_CACHE_PATH` of the test shell); no `GGML_*`, `LLAMA_*` or `MTP_*` |

Found on the way:

- With both cards visible to the process (as in production's `llama-server.env`) a step is 22.66-22.68 ms, with the RTX 4090 alone 22.49-22.50 ms (A B A, then repeated): +0.18 ms. `--device CUDA0` does not help. The CUDA launches cost about twice the host time (`LLAMA_HOST_TIME` submit per target step 3.2 against 1.6 ms, per draft step 0.38 against 0.20 ms), so the draft starts later after each verify. A process that should run at the tuned speed must see only its own card.
- Cold and re-sent output of a long prompt are not equal in general: with a prompt of 116,730 tokens the cold run gives `94e19053` and the re-sends `eebe6846`, for the tree and the chain alike, and without a draft `9fa85efe` against `8435f2d9`. At 105k and at 130k tokens they are equal. It comes from the base path (a prompt decoded in batches against one decoded from the cache), not from the tree or the draft.

## Production (2026-12-23)

`llama-server@glimmer` on ul9c, port 8080 (8081 for the first checks), build 92d1e7ad7 installed to `/opt/llama`, only the RTX 4090 visible, the preset above from `/etc/llama/llama-server-glimmer.env` (no other variables but `LLAMA_CACHE`). The router moved to port 8081 and keeps the laptop card (Gemma, `device = CUDA0`); Inkling 2 Mini is out of its presets.

- Log: `n_slots = 1`, `tree drafts enabled`, `DFlash2 tree of 15 nodes built on the device`, no errors. VRAM 19,718 MiB after load (the pre-flight's value with the token embedding in VRAM), 19,802 MiB after the checks.
- Goldens on the running instance, the date pinned per request (`chat_template_kwargs`): `79aa31fe4898 | cd49d3094d89 | 4f7892203dc5`.
- `gen`: 22.54 / 22.48 / 22.52 ms per step (mean 22.51), 157.5 / 234.4 / 171.9 tok/s. While Gemma was still loading next to it (nine cores busy) the steps were 24-26 ms.

`install.sh` needs `PATH=/usr/local/cuda/bin:/usr/bin:/bin` on this box: with linuxbrew's `ld` on the path the tools fail to link (OpenSSL and NCCL symbols undefined).
- lmx reasoning-v1 (1024 tokens) against the production instance on port 8080, five runs: 290.7 / 289.3 / 277.8 / 302.8 / 276.6 tok/s, mean 287.4; TTFT 232-236 ms, prefill 1,768-1,819 tok/s, 0 server errors. (Upstream 161.2, common 0c9b9e074 with the chain 189.3, the test preset before the token embedding moved 284.6 over seven runs.)

## Time to first token (2026-12-23)

Where the 236 ms of an lmx request go (traced with per-decode prints, since removed; an lmx request is 419 prompt tokens of which 145 match the previous request):

| part | time |
|---|---|
| prompt cache: the previous request's state (1,440 tokens, 101 MiB) copied to host memory | 57.5 ms |
| checkpoint restore, three checkpoint copies | 8 + 8 ms |
| target pass of 1 token, to recreate the checkpoint at the last user message | 20 ms |
| target pass of 269 tokens | 90 ms |
| target pass of the last 4 tokens | 22 ms |
| first draft and verify, both graphs rebuilt | 25 ms |

Every target pass reads all the weights, so a pass of one or four tokens costs about as much as a verify step. The 45 ms "build" of a small batch seen earlier is the draft context waiting in `ggml_backend_sched_alloc_graph` for the target's pass, not graph construction (0.03 ms).

Options that exist in common, same binary, two lmx runs each:

| preset | TTFT | prompt eval | prefill | goldens |
|---|---|---|---|---|
| production | 236-243 ms | 141-157 ms / 273 tokens | 1,733-1,774 | `79aa31fe4898 \| cd49d3094d89 \| 4f7892203dc5` |
| `--checkpoint-min-pos 1024` | 206-210 ms | 117-128 ms / 419 | 1,974-2,028 | `5f1313acd1f0 \| d0522fdb2d2f \| c5b0a8c45268` (class N: one batch instead of three) |
| `--checkpoint-min-pos 4096` | 204-211 ms | 118-125 ms / 419 | 1,976-2,046 | not run |
| `--cache-ram 0` | 175-178 ms | 146-152 ms / 273 | 2,361-2,405 | unchanged |
| `--cache-ram-min-tokens 4096` | 174-177 ms | 143-158 ms / 273 | 2,359-2,393 | not run (the save is skipped, nothing else changes) |
| both (`1024`) | 150 ms | 119-132 ms / 419 | 2,790-2,793 | not run |

`client.py ttft`, 2,000 / 8,400 characters (median): production 271.9 / 700.8 ms, `--cache-ram 0` 255.9 / 613.0, `--checkpoint-min-pos 1024` 216.0 / 690.8. The 105k long check is `81f082f3` cold and re-sent under all three. Generation speed does not move (273-295 tok/s in every preset).

Not applied to production: `--cache-ram 0` gives up returning to an earlier conversation without re-processing it (1,440 tokens: 57 ms to save against about 375 ms to process again), and `--checkpoint-min-pos` changes the numbers and makes a conversation under that length re-process from the start after a rollback.

Prefill rate itself (`client.py prefill`, cache off, second of two identical requests):

| preset | 516 tok | 1,824 tok | 8,810 tok | 36,243 tok |
|---|---|---|---|---|
| production | 2,784 | 2,123 | 3,449 | 3,169 |
| no draft | 2,840 | 3,376 | 3,504 | 3,213 |
| `-ub 2048` | 2,765 | 3,282 | 3,395 | 3,112 |
| `-ub 256` | 1,081 | 3,020 | 3,143 | 2,908 |

Kernel trace of the 8,810-token prefill without the draft (2,561 ms, GPU busy 2,380 ms): `mul_mat_q` 85.3% (2,030 ms), flash attention 5.5%, `quantize_mmq_q8_1` 2.7%, RMS norm 2.3%, stream-k fixup 1.8%. The many-row MMQ path has not been tuned for this model; everything so far went into the few-row path of the verify. An lmx prompt (419 tokens) takes 110 ms of device time in one batch, and the first token comes after the first draft and verify (25 ms), so its prefill figure cannot pass about 3,100 tok/s without a faster many-row matmul.

Tried and dropped: the prompt cache save in the background (a new `LLAMA_STATE_SEQ_FLAGS_ASYNC_DETACHED` on top of `ASYNC | ASYNC_ALL`, states up to 256 MiB, the checkpoint drops waiting for their own buffers only; `detach.diff`). The save call went from 57.5 to 26 ms, but the checkpoint restore and the checkpoint copies of the next prompt slowed down behind the 101 MiB transfer on the Thunderbolt link (restore 8 -> 13 ms, one checkpoint 1.9 -> 13.5 ms): prompt eval 153-187 ms against 141-157, lmx TTFT 209-236 ms against 236-243. About 10 ms net, for 101 MiB more VRAM; goldens and the A -> B -> A return not run.

## Prefill rate (2026-12-23, common 92d1e7ad7 + uncommitted `pf2.diff`)

No draft, `client.py prefill`, 8,810 tokens twice and 36,243 tokens. One 512-token batch is 2,620 us per layer: fused gate+up 1,284-1,340 us, down 583-609, q / gate / o 124-130 each, k and v 25 and 14 plus 12 us of fixup each, flash attention 132, `quantize_mmq_q8_1` 4 x 5.8 and 42.5 for the input of down, RMS norm 60, stream-k fixups 46.

Class E, kept in the working tree (not committed):

| change | 8,810 tok | 36,243 tok | checks |
|---|---|---|---|
| baseline | 3,523 / 3,517 | 3,222 | |
| A: the scheduler waits for the device only when a compute buffer is really freed (`ggml_gallocr_set_free_callback`), so the next batch is planned while this one runs | 3,604 / 3,603 | 3,332 | goldens with and without the draft, long `81f082f3` x4 both |
| A + B: the KQ mask of a single-sequence prompt batch is computed on the device from positions (`GGML_OP_KQ_MASK_POS`) instead of 5-9 MB of F16 uploaded per batch | 3,688 / 3,680 | 3,506 | same, `test-backend-ops -o KQ_MASK_POS` 6/6, ttft 267.5 / 680.0 ms |

Before A each batch waited for the previous one in `ggml_backend_sched_alloc_splits` (backend synchronize and the grow callback), then planned (3 ms), set inputs (3.3 ms) and submitted (3.5 ms) with the device idle: 174 ms idle of 2,561. After A + B the device is busy 2,406 of 2,438 ms (98.7%). Not checked: other backends, the full ctest suite, a compute buffer that grows mid-prompt.

Batch size with A + B: `-ub 1024` 3,685 / 3,678 / 3,506, `-ub 2048` 3,614 / 3,605 / 3,427, `-ub 384` 3,379 / 3,370 / 3,218. 512 stays.

The device is power capped during prefill: `nvidia-smi` shows 450 W of a 450 W limit (maximum 500 W), throttle reason `0x4`, and the clock at 2,460-2,520 MHz against 2,700 MHz under lighter load. The rate then follows energy per token, which is why none of the kernel variants below helped.

Tried and dropped (kernel variants of the Q4_K MMQ path, on top of A + B, 3,672 / 3,663 / 3,485 when re-measured):

| variant | 8,810 tok | output | note |
|---|---|---|---|
| `K_vram 512` | 5,723 | wrong (long `ff0a047f`) | invalid |
| 512 threads, same tile | crash | | illegal memory access |
| x scales read from shared memory at use | 3,535 (before A) | same | no gain |
| both halves of the y tile loaded at once | 3,598 / 3,594 | same | slower |
| J = 256, 256 threads | 2,861 / 2,860 | goldens differ (stream-k splits K by the tile count) | registers: 128 accumulators per thread |
| J = 256 fused only, 16 warps in two column groups | 3,070 / 3,067 | goldens differ | 128 registers per thread, 312 bytes of stack |
| J = 128, 16 warps in two column groups | 3,306 / 3,297 | same | 104 bytes of stack |
| next weight tile read into registers ahead of the dot products | 3,542 / 3,534 | same | |
| y scales as float in shared memory | 3,669 / 3,661 | same | no gain |
| x and y scales as float (tile row 84 ints) | 3,504 / 3,500 | same | slower |

The J = 128 kernels use 224 (stream-k) and 255 (fused, with spills) registers at 256 threads, one block per SM. Timing-only variants with wrong output: no dot product 526 us of 1,284 for gate+up, no x tile load 985, no float scaling 882; the differences are not an exclusive breakdown.

Layers (2026-12-24): A is common `8fba72f0a`; the op of B is common `3a031a1a0` behind `allow_mask_pos` of `build_attn_inp_kv_iswa()`, off by default (common alone: 3,601 / 3,599 / 3,324, same goldens); the Glimmer graph passes it in `arch/glimmer` `a13f2392e` (3,686 / 3,680 / 3,504).

C, common `adb11c080`: a dense `mul_mat_q` keeps its q8_1 copy for the next product of the same src1 (q, k, v and the attention gate read `attn_norm`; 4 quantizations of 5.8 us become one). 3,693 / 3,690 / 3,509 (3,705 / 3,694 on the run before the helper refactor), goldens and long unchanged with and without the draft.

Trace with A + B (8,810 tokens, 2,407 ms, busy 2,375): no gap is left at the batch boundaries (3 gaps over 1 ms, all around the state copies at the ends; 22 ms in 1,622 gaps of 5-20 us). `rms_norm_mul_rope` is 11.0 ms in all (0.46%, the norm included), so a RoPE table has under 0.3 ms per batch to give. `quantize_mmq_q8_1` 65 ms: 42.5 us per layer of it is the input of down (11.5 MB written from 40 MB of F32).

lmx on `arch/glimmer` `a13f2392e` (production preset, test port, five runs): tokSOut 291.3 / 292.3 / 284.9 / 275.7 / 269.7, mean 282.8; TTFT 223.2-227.6 ms (production build 232-236); prefill 1,841-1,868 tok/s (1,768-1,819); prompt eval 135-153 ms per 271-278 tokens; 0 server errors.

Generation is unchanged by A + B + C (`client.py gen`, T 0, three rounds each, same accepted counts): hash 160.9-161.0 -> 161.1-161.4 tok/s, prime 261.8-262.4 -> 262.0-263.3, press 171.5-172.1 -> 171.6-172.5.

C re-measured as ABBA in one binary (a test switch `Q8OFF`, 8,810 tokens x3 and 36,243, rates drift down over the session): off 3,651 3,647 3,644 / 3,468; on 3,658 3,651 3,650 / 3,469; on (3,281) 3,645 3,643 / 3,463; off 3,622 3,611 3,610 / 3,433; off 3,615 3,608 3,604 / 3,426; on 3,641 3,627 3,625 / 3,450; on 3,632 3,631 3,627 / 3,448; off 3,604 3,597 3,595 / 3,420. On against off per block: +0.5% and +0.7% (36k: +0.45%, +0.76%), the 0.6% that three saved quantizations of 5.8 us per layer predict.

### Audit of what is left (2026-12-24, 450 W fixed, class E only)

Target 4,000 tok/s is 128.0 ms per 512-token batch against 138.8 now: 10.7 ms. One traced run (A + B + C, 8,810 tokens, 17 batches, busy 142.1 ms per batch under the tracer), count x exclusive time:

| kernel | per layer | ms / batch |
|---|---|---|
| `mul_mat_q` fused gate+up (4x312) | 1 x 1,333 us | 67.45 |
| `mul_mat_q` stream-k: down 611, q 128, gate 127, o 130, k 27, v 14 us | 6 | 53.26 |
| flash attention | 1 x 131 us | 7.79 |
| `rms_norm_f32` (two pairs: 23 + 10, 17 + 10 us) | 4 | 2.86 |
| stream-k fixup | 4 x 12 us | 2.43 |
| `quantize_mmq_q8_1`: input of down 42 us, attn and FFN input 5.8 each, o 4 | 4 | 2.78 |
| `rms_norm_mul_rope` (q and k) | 2 | 0.55 |
| gated unary | 1 x 7.6 us | 0.36 |
| `k_set_rows` | 2 x 1.6 us | 0.16 |

Idle: 43 ms of 2,458, of which 19 ms in four gaps at the ends of the request (state copies) and 24 ms (1.4 ms per batch) in launch jitter spread over every kernel pair (medians 0.1 us); nothing waits at a batch boundary.

What a complete success could return, class E:

| candidate | at most, ms / batch |
|---|---|
| quantize the input of down in the write-back of gate+up | 2.02 |
| one kernel for each pair of RMS norms, the second writing q8_1 directly | about 1.5 of 2.86 |
| last layer of a prompt batch without outputs: q, gate, flash attention, o are not used | about 0.55 |
| gated unary and the quantization of o's input in one kernel | about 0.55 |
| RoPE table | under 0.3 |
| launch jitter | under 1.4, no known handle |
| sum | about 6.3 -> at best 132.5 ms, 3,860 tok/s |

Not countable by this rule: the x tile is decoded once per 128 columns (four times per batch). Kernels with parts removed bound it (no x load: -23% of gate+up) but that is not an exclusive time, and J = 256, 16 warps and the read-ahead all lost to the register limit (224-255 registers at 256 threads). The stream-k fixups (2.43 ms) only go away with another summation order (class N).

Closed: at 450 W and identical output there is no evidence for 4,000 tok/s on this configuration; the countable candidates end near 3,860.

### Reopened: producers of q8_1, the gate branch, co-residency (2026-12-24)

The stop rule changed: not "reaches 4,000 alone" but "cut to the limit at 450 W with identical output". A candidate is closed only when it was built with identical output, its path was seen to run, a sustained ABBA shows no gain, and the resource counters leave nothing to recover in the same order of computation. Nothing below is committed.

**Producers write the q8_1 copy of the next dense product** (test switch `Q8PROD_OFF`, one binary):

- the pair of RMS norms (51 of 100 pairs per batch fuse; in the other 49 the allocator puts the second result over the residual), the gated unary before o, and the fused gate+up reading the copy its producer left (`mmvq_node_src1` was only set around `compute_forward`, so the fused call never saw it);
- trace: `rms_norm_add_rms_norm_f32` 29.3 us, gated unary 8.1 us (was 7.6 + 3.8), `quantize_mmq_q8_1` 512x13 65 -> 17 per batch, busy 141.4 ms per batch;
- goldens without and with the draft and the 105k hash (cold + three re-sends) match, 0 errors, TTFT 258-262 / 667-693 ms;
- ABBA (8,810 x3 / 36,243 tokens): off 3649 3633 3631 / 3451; on 3657 3640 3640 / 3454; on 3644 3635 3638 / 3454; off 3634 3621 3618 / 3444; off 3255 3618 3615 / 3440; on 3649 3639 3633 / 3450; on 3648 3634 3633 / 3456; off 3628 3617 3616 / 3440. First quad +0.31% (+0.19%). Second quad +0.58% (+0.38%) without the 3,255, +2.3% with it; no rule for dropping a value had been set before the run, so the second quad counts as "+0.4% or more, one cold outlier on the off side".

**Critical path of the gate branch.** Q, K, V and gate only share the attention norm. From one trace (48 of 52 layers matched): gate + fixup 124 us, the rest of the attention block up to the gated multiply 340 us median; serial 23.34 ms per batch, ideal `max(main, gate)` 16.84: 6.5 ms at most, if both sides could run at full speed together. They cannot:

- The 4090 has 128 SMs (not 144) and every stream-k kernel puts one block on each.
- Nsight Compute launch values (the same as ptxas / `cuobjdump -res-usage`):

| kernel | block | registers (allocated) | shared memory | config | blocks per SM, limit |
|---|---|---|---|---|---|
| `mul_mat_q` stream-k | 256 | 224 (224) | 57,856 dynamic | 65,536 | 1: registers and shared memory |
| `mul_mat_q` fused gate+up | 256 | 255 (256) | 57,856 | 65,536 | 1 |
| flash attention | 128 | 222 (224) | 33,920 | 102,400 | 2 |
| `rms_norm_mul_rope` | 64 | 40 | 128 | 32,768 | 24 |
| `k_set_rows` | 256 | 18 (24) | 0 | 16,384 | 6 (warps) |
| stream-k fixup | 128 | 80 | 512 static | 32,768 | 6 |
| `quantize_mmq_q8_1` | 128 | 20 | 0 | 32,768 | 12 |

- 224 x 256 = 57,344 of the 65,536 registers of an SM: 8,192 are left beside an MMQ block. Two MMQ kernels never overlap (192 registers would not help: 192 x 256 x 2 > 65,536; 128 registers cost +45-53% each). A probe of 16 registers x 32 threads without shared memory does run beside the unchanged down kernel: 128 blocks 191 us alone, 480 us inside down, down 578 -> 600 us, pair 780 -> 601 us; 16,384 blocks 130 -> 467 us, down 585 -> 628 us (16 of 48 blocks per SM fit: the register budget explains it). Inside a CUDA graph the same probe is serialised unless a carve-out is set on it (any of 50..100).
- Probes that own shared memory share an SM only with a kernel of the same shared memory configuration; the carve-out attribute is honoured, and at 100% on both down costs +4.7%.

**Gate on a side stream** (`GGML_CUDA_MMQ_SIDE`, fork after the attention norm, join before the gated multiply): the gate (121.6 us) and RoPE of q (12 us alone) start together and end together; RoPE of k, both `k_set_rows` and flash attention follow. So the side stream hides the 12 us of RoPE and nothing else. ABBA, no draft: +0.39% / +0.47% (mode 4), +0.41% / +0.32% (mode 1); 105k hash matches.

Carve-out the other way round (the MMQ kernels untouched at their 65,536-byte configuration, the attribute set on the small kernels only; configuration read back with Nsight Compute): the value does not map evenly, `rms_norm_mul_rope` gets 16,384 at 1, 65,536 at 5 and 102,400 from 10 up; `k_set_rows` 16,384 up to 15, 32,768 at 20-25, 65,536 at 40-64, 102,400 from 75; flash attention drops to 65,536 and one block per SM below 75 (130 -> 159 us). With RoPE on the MMQ configuration (5), with `k_set_rows` on it (40), and at 50 / 75 / 100, RoPE of q still ends within 0.5 us of the gate and the kernels behind it start after: 3,691-3,706 tok/s against 3,697 without the attribute. The register budget is the limit: 8,192 registers beside the gate hold three RoPE blocks of 64 x 40 per SM where 24 run alone, so the 12 us take the whole 130 us window, and there is no room for the 7 us of RoPE k and `k_set_rows` in it. Closed: no setting of the small kernels adds to what the side stream already hides; 192 registers for the gate would free room for six blocks and return at most those 7 us per layer (0.27%) against a slower gate.

A race found by the date-pinned goldens (they changed from run to run with the side stream on, also without CUDA graphs): the stream-k fixup buffer of the product comes from the pool and goes back to it when the launch returns, so flash attention on the main stream took the same buffer for its own stream-k parts while the side stream still used it. Long prompts hid it (flash attention rarely needs the fixup there). The side stream now owns its fixup buffer. After the fix (`pf9`): goldens without and with the draft (twice) and the 105k hash match with `GGML_CUDA_MMQ_SIDE=4`, 0 errors, TTFT 255-260 / 659-677 ms, every product of a 512-row batch that was sent to the side overlaps (52 per batch). ABBA: off 3697 3692 3690 / 3503; on 3715 3708 3704 / 3518; on 3345 3706 3699 / 3515; off 3325 3681 3685 / 3495; off 3354 3679 3682 / 3494; on 3710 3700 3698 / 3515; on 3712 3702 3706 / 3517; off 3697 3683 3688 / 3495. The first request of a server is sometimes cold (3,3xx, on both sides), so from here on a server counts by the median of its three 8,810-token values: +0.46% and +0.53% (36k +0.50%, +0.62%); means with every value +0.49% and +2.0%. Generation unchanged (`client.py gen`, same accepted counts): hash 160.7-161.3 / 160.7-161.2, prime 261.8-262.9 / 261.5-262.8, press 171.8-172.2 / 171.8-172.1 tok/s off / side.

**The input of down quantized in the write-back of gate+up** (`pf8`, test switch `Q8FUSED_OFF`): an epilogue after the tile loop of the fused kernel, not code in its body. A thread holds 2 columns x 2 rows per step; the 32 rows of a scale group sit in warps w and w^2, which exchange the per-column maxima and sums through the y tile's shared memory (free by then), stage the bytes there and copy them out in 4-byte pieces. The kernel stays at 255 registers (stack 80 -> 72 bytes) and 1,329 us; `quantize_mmq_q8_1` is gone from the trace (0 launches), busy 141.36 -> 139.55 ms per batch. Goldens both ways and the 105k hash match, 0 errors, TTFT 255-262 / 658-677 ms; prefill 3,767 / 3,764 / 3,574. ABBA: off 3679 3679 3673 / 3488; on 3703 3697 3696 / 3507; on 3696 3692 3690 / 3504; off 3670 3661 3666 / 3479; off 3665 3662 3660 / 3477; on 3691 3682 3681 / 3498; on 3689 3684 3686 / 3498; off 3670 3660 3660 / 3476: +0.66% and +0.62% (36k +0.63%, +0.62%).

**The single RMS norm writing q8_1** (the 49 pairs per batch that do not fuse, `Q8NORM1_OFF`): the path runs (no dense quantize kernel left), the norm goes from 10 to 14.6 us where the quantize took 5.8. ABBA: off 3693 3682 3680 / 3496; on 3686 3680 3682 / 3495; on 3700 3676 3679 / 3492; off 3691 3686 3675 / 3492; off 3681 3678 3676 / 3493; on 3697 3677 3678 / 3491; on 3691 3681 3675 / 3492; off 3689 3676 3682 / 3491: -0.02% and +0.08%. Dropped: the work only moved.

**No F32 result when down is its only reader** (`pf10`, test switch `Q8ONLY_OFF`): the use count of the GLU node is 1 and it is not an output, so the fused kernel writes the q8_1 copy only (40.9 MB less per layer); a miss of the copy in the reader aborts. 255 registers, stack 72; the kernel 1,329 -> 1,326 us, busy 138.1 ms per batch. Goldens both ways and the 105k hash match, 0 errors; prefill 3,776 / 3,763 / 3,572. ABBA (medians per server): off 3710 3692 3697 / 3505; on 3723 3709 3705 / 3519; on 3721 3705 3705 / 3516; off 3703 3686 3683 / 3499; off 3700 3690 3677 / 3499; on 3337 3706 3701 / 3514; on 3372 3705 3698 / 3513; off 3309 3687 3684 / 3498: +0.42% and +0.34% (36k +0.44%, +0.43%).

**Candidate after the review pass** (`pf11.diff` against `829a73eb1`, not committed; the single norm removed, the quantization arithmetic shared between `quantize_mmq_q8_1` and the producers as `quantize_mmq_values`, the cuBLAS condition of `ggml_cuda_mul_mat` mirrored in `ggml_cuda_mmq_q8_wanted`, the F32-skip guard reset per graph, the side stream joined before a concurrent region and NVIDIA only):

- goldens without and with the draft and the 105k hash match with the side stream off and on (`GGML_CUDA_MMQ_SIDE=4`), 0 errors; TTFT 256-265 / 654-676 ms off, 253-259 / 658-669 ms on; prefill 3,802 / 3,793 / 3,605 (side off); busy 137.96 ms per batch, no dense `quantize_mmq_q8_1` in the trace.
- ABBA of all producers (off: `Q8PROD_OFF` and `Q8FUSED_OFF`): off 3665 3658 3661 / 3476; on 3724 3710 3712 / 3522; on 3715 3709 3713 / 3521; off 3319 3655 3654 / 3469; off 3299 3646 3646 / 3471; on 3718 3708 3710 / 3517; on 3724 3709 3707 / 3519; off 3324 3645 3646 / 3468. Medians per server: +1.50% and +1.76% (36k +1.41%, +1.40%); means with every value +3.1% and +5.0% (the cold first request hit three off servers and no on server in this series; it hit both sides in others).
- ABBA of the side stream on top: off 3722 3706 3706 / 3514; on 3739 3726 3721 / 3534; on 3737 3723 3723 / 3531; off 3718 3703 3707 / 3511; off 3706 3708 3702 / 3513; on 3729 3728 3719 / 3531; on 3728 3719 3722 / 3531; off 3717 3698 3701 / 3512. Medians +0.49% and +0.58% (36k +0.57%, +0.53%); means +0.48% and +0.51%.
- Generation (`client.py gen`, same accepted counts everywhere): all off hash 161.1-161.4, prime 261.9-262.9, press 171.7-172.4; on 161.1-161.2, 261.8-263.0, 172.0-172.2; on + side 160.9-161.3, 262.5-263.1, 171.7-172.4 tok/s (the first hash request of a server is 154-157 in all three).

Open: whether the side stream is on by default; full ctest and a non-CUDA build; the commit.

**Decision (2026-12-24): everything on.** `common` implements the producers of q8_1, the epilogue, the F32 skip and the side stream; the side stream only takes a product that the graph marks with `GGML_HINT_CONCURRENT`, and `arch/glimmer` marks the attention gate. No production setting; other models keep their path; `GGML_CUDA_MMQ_SIDE` stays as an override (0: off, n: positional, for A/B). No value is dropped in the final comparison.

Final build (`pf12.diff`, everything on by default): goldens without and with the draft and the 105k hash (cold + three re-sends, both) match, 0 CUDA errors in every log, TTFT 254-262 / 652-668 ms, prefill 3,803 / 3,799 / 3,598. Path counters per 17 batches: no 512x39 quantize (the input of down), 1,357 norm pairs and 816 gated unaries write q8_1, 291 quantize 512x13 left (inputs no producer can write), 51 products per 512-row batch overlap on the side stream (the last layer of a prompt batch is cut to the output rows: its gate is not dense).

| ABBA, 8 servers | 8,810 tokens, 12 values each | 36,243 tokens, 4 values each |
|---|---|---|
| all off | mean 3,649.3, median 3,648, range 3,635-3,663 | mean 3,467.8, median 3,465.5, range 3,464-3,476 |
| all on | mean 3,727.3, median 3,726.5, range 3,716-3,742 | mean 3,535.5, median 3,535, range 3,531-3,541 |
| gain | +2.14% mean, +2.15% median, ranges apart | +1.95% mean, +2.01% median, ranges apart |
| side off (producers on) | mean 3,701.3, median 3,703, range 3,692-3,712 | mean 3,508.3, range 3,505-3,511 |
| side on | mean 3,720.6, median 3,719, range 3,708-3,732 | mean 3,527.8, range 3,526-3,530 |
| gain | +0.52% mean, +0.43% median | +0.56%, ranges apart |

Raw, all on / all off: off 3661 3654 3660 / 3476; on 3736 3729 3731 / 3541; on 3742 3733 3727 / 3539; off 3663 3646 3646 / 3467; off 3654 3643 3641 / 3464; on 3722 3721 3725 / 3531; on 3726 3716 3720 / 3531; off 3650 3638 3635 / 3464. Side: off 3709 3704 3698 / 3511; on 3726 3716 3716 / 3526; on 3732 3717 3721 / 3527; off 3707 3694 3702 / 3509; off 3706 3692 3692 / 3508; on 3731 3719 3708 / 3528; on 3723 3719 3719 / 3530; off 3712 3704 3695 / 3505.

Generation, final build, 30 values a side per prompt (`client.py gen`, 5 servers a side, accepted counts identical in all 60 rounds: 371/2049, 425/1285, 380/1929):

| tok/s | all off | all on |
|---|---|---|
| hash | median 161.0, range 151.7-161.4 | median 161.1, range 146.3-161.4 |
| prime | median 262.6, range 261.7-263.0 | median 262.6, range 261.5-263.3 |
| press | median 172.0, range 171.5-172.4 | median 172.1, range 156.5-172.3 |

The low ends are the first request of a server (hash 146-157 on both sides) and one press value of 156.5 on the on side in the first series, which did not come back in three more servers.

Committed, not pushed: `common-8fc9d4a59` `03da3e626` (producers of q8_1, epilogue, F32 skip; verified alone: goldens both ways and the 105k hash match, 3,785 / 3,781 / 3,588) and `1e7f4e028` (side stream behind `GGML_HINT_CONCURRENT`); `arch/glimmer` rebased onto it, `79a3b444a` marks the attention gate. The tree of `arch/glimmer` is the verified `pf12.diff`. Production still runs `/opt/llama` 92d1e7ad7.

## How much context fits on the 4090 (2026-12-24, `arch/glimmer` 79a3b444a, install build, production preset with `-c` changed)

Per token the cache grows by 13,312 bytes: 13 of the 52 layers are global (the pattern is three sliding-window layers of 2,048 tokens, then one global), K and V are 2 heads x 128 in F16, 1,024 bytes a layer. Measured: +832 MiB per 65,536 tokens up to 262,144, a little more above (896 MiB between 425,984 and 442,368). Each row: the server loaded, then one prompt of about 95% of the context (wikitext), nothing truncated, 0 CUDA errors.

| `-c` | after load, MiB | prompt, tokens | prefill tok/s | peak, MiB |
|---|---|---|---|---|
| 131,072 (production) | 19,718 | 124,838 | 2,942 | 19,982 |
| 196,608 | 20,550 | 187,694 | 2,628 | 20,816 |
| 262,144 | 21,382 | 251,406 | 2,374 | 21,694 |
| 393,216 | - | 377,668 | 2,002 | 23,488 |
| 409,600 | 23,380 | 393,527 | 1,968 | 23,688 |
| 425,984 | 23,604 | 410,003 | 1,925 | 23,912 |
| 442,368 | 23,828 | 425,262 | 1,888 | 24,130 |
| 524,288 | 24,120 | 502,428 | about 600 (14 min by the log) | 24,132 |

The card reports 24,564 MiB, 23,757 free at rest; dedicated memory stops at about 24,130 MiB. Past it nothing fails: the rest goes to shared host memory, the prompt takes 14 minutes and short requests after it stay slow. 442,368 ran at the ceiling with the rate still on the trend (the rate falls with length because 13 layers attend to everything). The peak is 260-440 MiB over the load, close to one F16 mask of 512 rows x the cells in use plus 70-140 MiB (inferred from the numbers, not read from the allocator). Not measured at these lengths: generation, the draft's acceptance, checkpoints.

## The KQ mask of a prompt batch without its tensor (2026-12-24, prototype `mp4.diff` on `arch/glimmer` 79a3b444a, not committed)

The mask "from the positions" was still a tensor: `ggml_kq_mask_pos` allocates F16 `[n_kv, n_q]` and one kernel writes every value, 415 MiB at 425,262 cells and 512 rows, read by the 13 global layers. The prototype hands the positions to flash attention instead (`ggml_flash_attn_ext_set_mask_positions`): the MMA kernel fills its mask tile from `p0 != INT32_MAX && p0 <= p1 && (win == 0 || p1 - p0 < win)`, the K/V order and the sums are untouched, the `KV_max` scan reads the same predicate. The node keeps a mask of the same shape that is never read (a view of K without strides, shared by the nodes of one cache), so every kernel choice stays as with the dense mask. The positions sit in the slot of a bias that is not indexed, which every backend refuses, so the graph asks the device once (`cparams.fa_mask_pos`) and otherwise keeps the dense mask; `GGML_CUDA_FATTN_MASK_POS=0` refuses it in the same binary. The graph side needs no new opt-in: the model already allows masks from positions (`allow_mask_pos`).

Three faults on the way, all found by the 105k hash or the trace, none visible in the short goldens:

- Without a buffer for the mask, the reuse test of the graph skipped the `n_kv` comparison and a graph of an earlier ubatch ran over a longer cache (wrong hashes, and "faster"). The test now also runs when the positions have a buffer.
- The shape-only mask was first a view of the positions, an input in host memory: the scheduler put the view on the CPU side and copied it to the device for every node. Device busy time fell but idle time rose from 62 to 371 ms over an 8,810-token prompt. A view of K is on the device.
- One view per node was not the cause of the 561 norm pairs that fall apart with the prototype (2,092 fused against 2,653 in that trace); a shared view leaves the count where it was. See the note on the allocator below.

| check | result |
|---|---|
| `k_kq_mask_pos` launches, 8,810-token prompt | 72 -> 0 |
| goldens without the draft / with it | `01433948a94e \| 941ff2bd0acb \| 4484ea38a313` / `79aa31fe4898 \| cd49d3094d89 \| 4f7892203dc5`, both sides |
| 105k cold and three re-sends, without and with the draft | `81f082f3` x 4 (r97092), both sides, 0 errors |
| compute buffer of the target at `-c 425984` | 594.67 -> 181.42 MiB |
| after load, `-c 425984`, with the draft | 23,604 -> 23,462 MiB (-142) |
| peak over a 401,243-token prompt, generation, another request, the prompt again, a follow-up turn | 23,946 / 23,946 -> 23,740 / 23,746 MiB (-200 to -206) |
| flash attention kernels, 8,810 tokens (trace) | 290.7 -> 284.0 ms |
| ctest | CUDA (ul9c) 76/79, Metal (Mac) 78/81; the three that fail on both are the Python tests of the system interpreter, as before the change |

Same-binary ABBA, `-c 131072`, prefill (8,810 tokens, 12 values a side; 36,243 tokens, 4 a side):

| | 8,810 | 36,243 |
|---|---|---|
| without the draft, off | mean 3,733.8, median 3,729, range 3,709-3,767 | mean 3,531.5, range 3,512-3,558 |
| without the draft, on | mean 3,738.3, median 3,725.5, range 3,705-3,791 | mean 3,540.3, range 3,515-3,589 |
| with the draft, off | mean 3,629.8, median 3,628, range 3,619-3,650 | mean 3,445.5, range 3,443-3,448 |
| with the draft, on | mean 3,630.5, median 3,626.5, range 3,616-3,652 | mean 3,450.3, range 3,449-3,452 |

Raw, without the draft (the rate fell through the series on both sides): on 3791 3790 3788 / 3589; off 3767 3766 3761 / 3558; off 3743 3738 3736 / 3541; on 3735 3730 3723 / 3533; on 3728 3721 3723 / 3524; off 3722 3720 3709 / 3515; off 3719 3715 3710 / 3512; on 3713 3705 3713 / 3515. With the draft: on 3652 3636 3624 / 3452; off 3650 3627 3629 / 3448; off 3636 3619 3625 / 3446; on 3625 3628 3623 / 3449; on 3639 3625 3636 / 3450; off 3637 3620 3621 / 3443; off 3644 3630 3620 / 3445; on 3637 3616 3625 / 3450. No difference in rate at these lengths.

The production preset at `-c 425984` (date pinned), order on, off, off, on, one server each: a prompt of 401,243 tokens with 400 tokens generated, another request, the prompt again (401,238 tokens back from the cache), a follow-up turn on it, the goldens.

| | on | off | off | on |
|---|---|---|---|---|
| prefill tok/s, wall | 1,900, 217.8 s | 1,898, 217.9 s | 1,896, 218.2 s | 1,894, 218.4 s |
| generation after it, tok/s (accepted) | 64.6 (239/2336) | 64.9 (239/2336) | 65.0 (239/2336) | 65.0 (239/2336) |
| other request | 164.0 (219/1142) | 162.7 | 163.8 | 163.1 |
| the prompt again, wall | 9.0 s, 66.2 | 9.0 s, 66.1 | 9.0 s, 66.1 | 9.0 s, 66.0 |
| follow-up turn | 122.7 (313/1253) | 122.8 | 122.9 | 123.0 |
| hashes long / other / again / follow-up | `4ebd195c` `c1201b37` `4ebd195c` `8d3a7a26` | same | same | same |
| goldens after it | match | match | match | match |
| after load / peak, MiB | 23,462 / 23,740 | 23,604 / 23,946 | 23,604 / 23,946 | 23,462 / 23,746 |

Nothing slowed down after the long prompt on either side, 0 errors. With the dedicated ceiling at about 24,130 MiB the peak leaves 390 MiB with the prototype and 184 MiB without.

Why 415 MiB did not all come back: the compute buffer is shared with the draft's context and is the larger of the two needs. The target's fell to 181.42 MiB, the draft's is 452.41 MiB at its ubatch of 512 (226.09 at 256, below the target's at 128, about 0.88 MiB a row: the logits of every row of the token graph it is reserved with). `--spec-draft-n-ubatch 128` brings the load to 23,186 MiB (-418) but changes the output with the draft (goldens `71a929c26550 | 4e3252faecb8 | d8cfd71a9330`, other accepted counts, twice; the 105k hash stays), so it is class N. With `graph_per_outputs` the draft's token batches run on the scheduler of the graphs with outputs (14.08 MiB) and the one that holds the 452 MiB only runs injections; reserving it for what it runs would be class E and worth up to 271 MiB more. Not done.

Also seen, not from this change: the fusion of a norm pair depends on where the allocator puts the second norm's output. When it partly overlaps the residual input, which is free by then, the pair is not fused: 503 of 1,430 candidates in a 2,661-token prompt without the prototype, 560 with it (the allocator packs differently without the mask). Each costs two norm launches and a quantize.

The earlier guess that the peak over the load is the mask was wrong: it is 164-342 MiB with and without the mask tensor (the prototype lowers it by 60 MiB at 425,984).

## The draft's scheduler reserved for what it runs (2026-12-24, prototype `mp9.diff` on common 79a3b444a, not committed)

With `graph_per_outputs` (DFlash2 and DSpark drafts) every token batch of the draft context runs on the scheduler of the graphs with outputs, so the other one only runs injections. It was reserved with a token batch of 512 rows all the same, and a DFlash2 token graph makes logits for every row: the 452.41 MiB above.

- `graph_reserve()` builds an injection batch when `graph_per_outputs` is set and the scheduler of the graphs without outputs is selected, so the first reserve and every later one (memory update) agree. The scheduler of the graphs with outputs is reserved as before (16 rows here, 4 for the DSpark pair below).
- The first try changed nothing: the draft context reserves once in its constructor, before the speculative code calls `llama_set_graph_per_outputs()`, and a child context shares the grow-only buffers of the target. `graph_per_outputs` is now also a context parameter, set from the head of the draft model before the context is created.
- `--spec-draft-n-ubatch`, the way batches are split and the graphs that run are unchanged.
- The host side of the shared buffer grows from 27.66 to 65.01 MiB (pinned host memory): at construction the device buffer of the target's layer inputs does not exist yet, so the injection is reserved with host embeddings.
- The target warned at exit that its compute buffer is larger than expected (its children are gone by then); the check now remembers that the buffers were shared.

Reserve log at `-c 425984`: `graphs without outputs: 512 rows, logits = 0; graphs with outputs: 16 rows, logits = 1`, shared compute buffer 170.67 MiB (was 452.41), graphs with outputs 14.08 MiB.

The production preset at `-c 425984` (date pinned, `-lv 4` for the reallocation lines), one server each. Base is the installed configuration of 79a3b444a (`build-cuda`), new is `build` with both changes, so the rates of the two columns are not a same-binary comparison.

| | base | new |
|---|---|---|
| after load / peak, MiB | 23,604 / 23,958 | 23,180 / 23,524 |
| prompt of 401,243 tokens, 400 generated | `4ebd195c`, 1,952 tok/s, 65.4 tok/s, 239/2336 | `4ebd195c`, 1,911 tok/s, 64.9 tok/s, 239/2336 |
| another request | `c1201b37`, 163.6 tok/s, 219/1142 | `c1201b37`, 163.2 tok/s, 219/1142 |
| the prompt again (401,238 from the cache) | `4ebd195c`, 9.0 s, 239/2336 | `4ebd195c`, 9.0 s, 239/2336 |
| follow-up turn | `8d3a7a26`, 123.9 tok/s, 313/1253 | `8d3a7a26`, 122.5 tok/s, 313/1253 |
| same text, other question (rolls back to a checkpoint, 400,726 from the cache) | `c6b6f9d0`, 71.1 tok/s, 187/1624 | `c6b6f9d0`, 70.0 tok/s, 187/1624 |
| goldens after it | match | match |
| graph reallocations | 3 | 3 |
| errors | 0 | 0 |

With the dedicated ceiling at about 24,130 MiB the peak leaves about 606 MiB (172 on base, 390 with the mask change alone). The same-binary prefill of the mask change alone was 1,894-1,900 tok/s both ways at `-lv 0`; the reserve change touches no graph that runs.

The three reallocations are the same three on both sides and none of them is in the long prompt, the cache restore, the follow-up or the rollback: two in the short request and one in the first golden, all of the draft's block graph (616 nodes, same node count). Its KQ mask (16 rows x n_kv, F16) is reserved at the n_kv of the moment and grows with the padded n_kv of the draft: 8,192 -> 16,384 -> 24,576 bytes in the goldens. Not touched here.

Short checks on new, `-c 131072`: goldens without the draft `01433948a94e | 941ff2bd0acb | 4484ea38a313`, with it `79aa31fe4898 | cd49d3094d89 | 4f7892203dc5`, 105k `81f082f3` x 4 (r97092) on both, goldens again after it, 0 errors; after load / peak 17,320 / 17,494 MiB without the draft, 19,434 / 19,778 with it (19,718 / 19,988 before).

DSpark (Inkling 2 Mini UD-Q4_K_XL with its Q8_0 draft, `-c 49152`, `--spec-draft-n-max 3`), base against new: goldens `b360915977cd | 804e1cfe6617 | 7991c3eb2bfa` on both, before and after; the five requests of the scenario with a 29,333-token prompt give `6f27e8d1` `d45baa12` `5991104a` `8ec0e736` `3926f25b` and accepted 240/474, 150/444, 236/486, 236/487, 189/329 on both; one reallocation on both (256 nodes); after load 20,152 -> 19,674 MiB, peak 20,478 -> 20,012 MiB; `graphs without outputs: 512 rows, logits = 0; graphs with outputs: 4 rows, logits = 1`. (The first try of this check at `-c 131072 -ub 2048` filled the card on base, 24,124 MiB after load and 35 tok/s; stopped.)

`tests/test-flash-attn-mask-pos.cpp`: per device, one graph with the node that reads the mask of `ggml_kq_mask_pos` and the node that reads the positions, compared bit for bit over 16 shapes (1 to 2,048 tokens, 256 to 8,192 cells, windows, shuffled cells, three head layouts); the CPU must refuse the node. CUDA0 14 ok and 2 not supported, CPU 16 ok; Metal does not support the node. With the window test off by one (`<=` for `<`) at least six cases fail.

After the review pass (`mp9.diff`: one device helper for the keep rule shared by `k_kq_mask_pos` and flash attention, the A/B switch `GGML_CUDA_FATTN_MASK_POS` removed, a debug line when the probe falls back) the same checks again: goldens without and with the draft, 105k x 4, the five hashes and accepted counts of the 425,984 scenario, after load 23,180 MiB, peak 23,524 MiB, prefill 1,909 tok/s, 3 reallocations (the same three), 0 errors. ctest: CUDA (ul9c) 76/80 in the parallel run, the three Python tests and `test-gguf-model-data`, which passes alone; Metal (Mac) 79/82, the three Python tests. The layer check needs commits; over the working diff the only added lines that name a model are the `LLAMA_DSPARK_ONE_GRAPH` line (carries the allow marker, moved from where it was) and one comment.

### Gate: the reserve change at equal build conditions (2026-12-24)

Two sets of binaries from the same build directory (same CMake configuration and compiler), 450 W: the mask change alone (m) and with the reserve change (mr). The 425,984 scenario, one server each, order m, mr, mr, m:

| | m | mr | mr | m |
|---|---|---|---|---|
| prefill of 401,243 tokens, tok/s (wall) | 1,930 (214.5 s) | 1,906 (217.0 s) | 1,902 (217.6 s) | 1,899 (217.9 s) |
| generation after it, tok/s | 63.7 | 64.8 | 64.4 | 64.8 |
| other request / again / follow-up / other question, tok/s | 162.3 / 66.0 / 123.3 / 70.9 | 163.9 / 66.0 / 123.1 / 70.9 | 163.2 / 66.0 / 123.0 / 70.7 | 161.2 / 65.8 / 122.9 / 70.7 |
| after load / peak, MiB | 23,462 / 23,742 | 23,180 / 23,524 | 23,180 / 23,526 | 23,462 / 23,742 |

Hashes, accepted counts and goldens identical in all four, 0 errors. Prefill mean 1,914.5 (m) against 1,904 (mr), -0.5%; the rate fell through the series (1,930, 1,906, 1,902, 1,899) and both mr values lie inside the range of m. No difference. The 1,952 of the earlier base column was another build directory.

Kernel launches with the draft (8,810-token prefill and the goldens, traced): 511,345 on both, 90 kernels, the count per kernel identical.

Committed on common as 48dbcf50a (mask from positions in flash attention, with the test) and 6f68ab1eb (reserve); arch/glimmer rebased on it is aa2556225. Tagged `glimmer-context-v1` (https://github.com/ngc-shj/llama.cpp/tree/glimmer-context-v1). Layer check over common: no errors; the notes from these two are the `LLAMA_DSPARK_ONE_GRAPH` line with its allow marker and one comment. Production value: `-c 425984`.

Separate candidates, not part of these commits:
- three reallocations of the draft's block graph on short prompts (its KQ mask is reserved at the n_kv of the moment and grows with the padded n_kv of the draft), also on base;
- norm pairs that are not fused when the allocator puts the second norm's output partly over the freed residual input (503 of 1,430 candidates in a 2,661-token prompt).

### Production (2026-12-24)

`llama-server@glimmer` on ul9c: build aa2556225 (arch/glimmer on common 6f68ab1eb) installed to `/opt/llama`, `-c 131072` -> `-c 425984` in `/etc/llama/llama-server-glimmer.env` (the old file kept as `.bak`). `install.sh` needs `CUDA_ARCH=89` on this box besides the `PATH`: its default is 121.

- After load 23,180 MiB on the RTX 4090; 23,522 MiB after the checks below.
- Goldens on the running instance, the date pinned per request: `79aa31fe4898 | cd49d3094d89 | 4f7892203dc5`, before and after the long prompt.
- 105k prompt: `81f082f3` cold and three re-sends (r97092).
- lmx reasoning-v1 (1024 tokens) against the production instance, five runs: tokSOut 279.4 / 280.1 / 258.4 / 268.4 / 290.5, mean 275.4; TTFT 228.2 / 241.2 / 231.1 / 225.3 / 231.8 ms; prefill 1,831 / 1,725 / 1,805 / 1,859 / 1,807 tok/s; 0 server errors. (92d1e7ad7 in production: mean 287.4, 276.6-302.8; a13f2392e on the test port: mean 282.8, 269.7-292.3.) lmx follows the acceptance of its sampled output; the greedy `gen` on the same instance, twice: hash 157.1 / 157.2 / 157.4 / 157.6, prime 234.6 / 234.2 / 234.0 / 233.4, press 171.9 / 171.6 / 171.7 / 171.4 tok/s with 368/2103, 415/1404, 380/1920 accepted, as on 92d1e7ad7 (157.5 / 234.4 / 171.9).

### lmx after the change of context (2026-12-24, aa2556225)

The five runs above (mean 275.4) and five more on the same instance an hour later (269.6 / 283.8 / 289.0 / 275.2 / 282.0, mean 279.9; TTFT 223.8-239.3 ms) stayed below the 287.4 of 92d1e7ad7: ten runs, mean 277.6, median 279.8. The instance had served the 105k prompt and `gen` before them and held 23,522-23,628 MiB.

Whether the context size costs anything: production stopped, the same binary and the arguments of production on the test port, `-c 131072` against `-c 425984`, one server each in the order below, five runs a server.

| server | `-c` | tokSOut | mean | after load, MiB |
|---|---|---|---|---|
| 1 | 131072 | 296.5 / 292.4 / 301.8 / 289.4 / 289.7 | 294.0 | 19,434 |
| 2 | 425984 | 312.7 / 301.9 / 291.6 / 284.2 / 293.4 | 296.8 | 23,180 |
| 3 | 425984 | 297.5 / 299.2 / 273.9 / 282.9 / 291.8 | 289.1 | 23,180 |
| 4 | 131072 | 281.9 / 258.5 / 287.8 / 287.4 / 278.7 | 278.9 | 19,434 |

131072: mean 286.4, median 288.6, range 258.5-301.8. 425984: mean 292.9, median 292.5, range 273.9-312.7. TTFT 218.7-245.5 ms and prefill 1,719-1,913 tok/s on both, 0 errors. The context size costs nothing; the means fell through the series on both sides.

Production started again, nothing else sent to it (20 requests in the log, the five runs of four): 283.8 / 298.3 / 292.6 / 291.2 / 283.6, mean 289.9, median 291.2; TTFT 223.5-226.8 ms; prefill 1,843-1,879 tok/s; 23,414 MiB. So the build and the context are as fast as before in lmx (92d1e7ad7: 287.4). Why the instance gave 277.6 earlier in the evening is not known; what differs is that it had processed long prompts. Not followed up.

A run between the two (283.8-290.9 tok/s with a TTFT of 3.9-4.0 s) is void: two copies of the script were sending at once, each request waited for one of the other's.
