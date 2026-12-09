# Inkling 2 Mini on ul9c: tuning log

Inkling 2 Mini (UD-Q4_K_XL, 16.4 GiB) with the DSpark draft (Q8_0), served by llama-server on ul9c: WSL2, one RTX 4090 24 GB on an eGPU link (UUID GPU-848cdd43-17a2-335a-81c4-c2b26738055e), driver 610.47. Private fork `inkling-exp2` of llama.cpp; production builds from branch `inkling-v2` in `~/src/llama.cpp-inkling/build-install`.

This file records what was adopted and, just as much, what was tried and dropped, with the measurement that decided it. Numbers are server tok/s unless stated.

## Fork layout

Write-up: "Tuning a Hybrid MoE Model on a Single eGPU: Inkling 2 Mini in llama.cpp", DOI [10.5281/zenodo.24693930](https://doi.org/10.5281/zenodo.24693930) (all versions; v2 [10.5281/zenodo.24972001](https://doi.org/10.5281/zenodo.24972001) with code at tag `inkling2-paper-v2`, v1 [10.5281/zenodo.24693931](https://doi.org/10.5281/zenodo.24693931)); v1 code at tag `inkling2-paper-v1` of github.com/ngc-shj/llama.cpp.

The fork is split into layers over upstream 36d818e16 (rules in `FORK.md` of the fork, checked by `scripts/check-common-layer.sh`):

- `common` (9ba81a705, 6 commits): generic kernels, the generated table of arch fusions, background state copies, arch options (`llama_set_arch_option`, `--arch-option`), model hooks and graph opt-ins; no model-named API.
- `arch/inkling2` (4daa09cf8, on `common`): the Inkling 2 and DSpark graphs and `ggml/src/ggml-cuda/arch/inkling2/`.
- `inkling-exp2` stays as the archive of the tuning history, with its original commit trailers; the hashes in this file point there.

The split first failed prefill on `common` alone because the positions-only `self_rel_pos` layout was on for every graph; it is opt-in now.

A review of the split (2026-12-01) found faults that were also in production 0b68a2797; all fixed and tested:

| what | fix | evidence |
|---|---|---|
| a background state copy could write into a buffer after it was freed, reused or cleared (failed save, `llama_memory_clear(data)`, checkpoint dropped by prompt clear, restore, context shift, LoRA change) | copies tracked by the host range they write; freeing, reusing or reading a range waits for them; a failed save discards its copy | `tests/test-state-lifetime.cpp` holds the copies at a test hook: all 3 cases fail on the old code, pass now (CUDA, 167 MB checkpoints); server stress with cancels, checkpoint restores and slot save/restore, no errors |
| FP16 KQ accumulation (d2963064c) and exact OUT_PROD were on for every model | only where the graph asks (`fa_prec_acc`, `ggml_prec_set_acc` on OUT_PROD); Inkling and DSpark ask | Inkling ub4 KLD 0.002375 unchanged |
| arch fusions did not all check that skipped nodes are unused outside (MUL -> L2_NORM) | `ggml_cuda_fusion_range_ok()` before every launch | 0 fusions rejected on Inkling (ub4, ub512); the first version rejected two (a view of q, the depth-mix norm) and moved KLD to 0.002438, which is how it was found |
| the MoE block summed the slots with atomics (bda57da18): prefill not reproducible, ub512 KLD 0.00221-0.00239 run to run | fixed-order sum by default; `--arch-option inkling2.moe_sum_any_order=1` for the atomic one | default ub512 KLD 0.002160 every run; pp2048 11.9k default vs 12.4k with the atomic sum |
| the fused SiLU * mul that also wrote q8_1 blocks (dc9b79e63) changed LFM2-1.2B greedy text against upstream | dropped (Inkling KLD unchanged) | bisected: off -> LFM2 matches upstream; the q8_1 reuse across products stays (matches) |
| checkpoint thresholds tuned for Inkling (396b3b37b, c188c9173, f36c8fa98) applied to every model | `--checkpoint-min-pos 512 --checkpoint-end-gap 1024`, default 0 = upstream policy | |
| static builds dropped the arch fusions (static registration) | table generated at configure time, sorted by name | |

Other models on the final layers: LFM2-1.2B, Llama-3.2-1B, Qwen3-1.7B Q8_0 and Qwen3-0.6B BF16 give upstream's logits (KLD against upstream at the storage noise of the check, 0.00005 max, the same as upstream against itself; ub512 and ub4) and the same greedy text byte for byte (5 prompts x 384 tokens) on `common` and on `arch/inkling2`.

Inkling on `arch/inkling2` with the production options (`--arch-option inkling2.moe_sum_any_order=1 --checkpoint-min-pos 512 --checkpoint-end-gap 1024`), ABBA against 0b68a2797: prefill 2k 9520/9571 vs 9407/9558, 8k 10504/9877 vs 9779/10291, generation 167-171 vs 169-173 (first prompt; acceptance equal), 45k 10147/9371 vs 9835/10146, 120k 8513/8500 vs 8546/8495; VRAM 23894 MiB at start and 24064 MiB peak through 120k on both, no CUDA errors. Without the options: 2k 7867, 8k 9329.

Upstream against the layers, each at its best fitting ubatch (server at 32k context, one prompt, DSpark n_max 3): at ub 2048 upstream's compute buffer is 13.5 GB (31.4 GB in all on the 24.5 GB card), the driver pages, and it runs 2k prefill at 34-47 tok/s and generation at 5 tok/s; the fork's is 0.8 GB.

| build | best ub | llama-bench pp2048 | generation | pp4 at depth 1024 |
|---|---|---|---|---|
| upstream 36d818e16 | 512 | 2227 | 84-87 | 151-161 |
| common only | 512 | 2764 | 105-107 | 157-173 |
| arch/inkling2 | 2048 | 13095 | 162-168 | 286-310 |

(arch/inkling2 here before the review fixes, with the atomic MoE sum; with the fixed-order default pp2048 is 11.9k.)

## Production preset

```ini
[inkling-2-mini]
model = /home/shoji_noguchi/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf
device = CUDA0
c = 131072
np = 1
ub = 2048
threads = 1
threads-batch = 1
jinja = true
backend-sampling = true
spec-type = draft-dspark
model-draft = /home/shoji_noguchi/models/inkling-2-mini/dspark-sub40k.gguf
gpu-layers-draft = 999
spec-draft-n-max = 3
spec-draft-n-ubatch = 2048
load-mode = none
checkpoint-min-pos = 512
checkpoint-end-gap = 1024
cache-ram-min-tokens = 1024
```

The last two need a build of `arch/inkling2` from 4daa09cf8 on (older builds do not know them). `cache-ram-min-tokens` needs e2bd09ff7 (common): selecting the slot by LRU saved its 113 MiB state to the prompt cache before every new conversation, 62-70 ms of a 145 ms time to first token on the LocalMaxxing prompt; below 1024 tokens the slot is no longer saved, and TTFT is 79-90 ms (two alternating rounds of 5 requests; outputs identical; a 2975-token prompt is still saved and restored after a short one).

The first decode step of each request took ~21 ms against ~13 ms for the rest. Two common changes (2026-12-03, production 995690837): the CUDA device type is read once instead of by `cudaGetDeviceProperties` for every node the scheduler places (34d550ccb; TTFT plus first step -1.18 ms over 64 paired requests), and CUDA graphs are keyed by node count and shapes instead of the first node alone (dd74312d7), so the prompt graph no longer evicts the captured verify graph: first step -2.68 ms (lower in 63 of 64 pairs), TTFT median -1.72 ms. Greedy outputs identical on Inkling and on LFM2-1.2B, Llama-3.2-1B, Qwen3-1.7B, Qwen3-0.6B and a Qwen3 speculative pair against upstream. Absolute speeds on ul9c are only trustworthy with `systemd-timesyncd` disabled: it fought WSL's own time sync and the guest clock ran up to ~6% off.

Long context (2026-12-03, CUPTI after a 105k-token prompt; production 1bfe791a4). A step took ~23 ms against ~13.6 ms at short context. Not VRAM: `-c 131072` (23348 MiB, over the 22993 MiB WDDM budget) and `-c 110592` (22626 MiB) gave the same 23.0 ms/step. Between the graphs the GPU idled 4.2 ms per step, 1.4 ms of it uploading the target's dense distance index (I32, 1.69 MB) and the target and draft KQ masks (F16, 0.84 MB each) over the link. Common 877970e0c: inputs marked `ggml_set_input_kept()` (decode-size KQ masks, the dense distance index) get a device copy of their own and upload only the 4 KiB chunks that changed (the distances clamp at the 1024 extent, the mask gains a few columns): 22.32 -> 20.76 ms/step (ABBA x2, one binary, `GGML_SCHED_NO_KEPT_INPUTS`), idle between graphs 4.16 -> 0.65 ms, prompt and short context unchanged, output identical; `GGML_SCHED_INPUT_VERIFY` checked Inkling, LFM2-1.2B, Qwen3-1.7B and a Qwen3 pair at ~37k tokens against upstream. (A first version kept the copy inside the graph allocation and failed the LFM2 check: the allocator reuses a reserved plan in which that memory belongs to later tensors.) Arch bc731bd8b: the first attention layer of each kind ran the unfused rel-bias chain because the shared mask cast sits between its gather and add; the matcher now runs the cast itself: GPU per step 19.78 -> 18.94 ms, output identical (expanding the cast earlier in the graph also fused them but changed the greedy output). Not taken: the bias by position for the 4-token verify (`by_pos`, -1.1 ms/step at 105k, output differs), CUDA graphs keyed by shape (reverted, see above). Arch d98fde760: the rel-bias mask kernel by key (index and mask read once per group of 8 heads, no 64-bit divisions): GPU per step 18.50 -> 18.04 ms at 105k, output identical. Not taken: the dense distances as an indexed bias of FA instead of the materialised per-head mask (Codex's first choice; -0.67 ms at 105k, -0.15 ms short) - the bias values in FA are the same, but dropping the permute/get_rows/cont nodes moves other fusions (qkvr tail, conv pairs, l2 norm) and the greedy output changes; `--spec-draft-n-max 4`: -8% short and -7% at 105k, and a different verify size changes the output too. Left at 105k: FA ~5.5 ms against a ~4.45 ms K/V + mask floor, the draft 1.5 ms (its full-attention layer is at its K/V floor).

Acceptance rule from 2026-12-04: common-layer changes, refactors, data movement and kernels claimed to compute the same values keep greedy output bit-identical (class E). An Inkling-only numerical change (class N) is taken when it is deterministic, KLD/top-1 non-inferior against the 32-chunk CPU reference `~/work/inkling-tune/cpu32.kld` (16384 tokens, CPU, `-fa off`; the 8-chunk `cpu.kld` is too noisy), and worth it. Speculative and target-only greedy output differ even in the old production (a 4-token verify rounds differently), so that is not a gate.

Placement-independent fusions (arch 65b4d079d, production 21ab56fea), class N, the one deliberate change of the production greedy output. `GGML_INKLING_FUSION_OFF=name` showed which fusions are not bit-identical to their chains: depth_mix, depth_mix_normed, gated_control (its taken norm; batching is exact), the conv update with its norm/residual-add options, rel_table; exact: gate_quant, rel_direct, rel_mask, situ, qkvr_tail, mul_l2_norm, conv pairing. Overlap checks between inputs and outputs decided whether the first group fused, so any graph-shape change moved allocations, re-matched them and changed the output (one verify graph had a normed depth mix unfused only because its output overlapped an input; production and dev arguments gave different md5s for the same build). Now the matchers ignore placement and the dispatcher copies overlapped inputs (`GGML_INKLING_FORCE_STAGING` takes the copied paths everywhere: same output; `GGML_INKLING_FUSION_STATS` counts). Checks: deterministic across runs and processes; production and dev arguments now give the same md5; KLD vs cpu32 equal within noise (ub4 0.002908 -> 0.002902, ub2 0.002911 -> 0.002902, ub16 0.002969 -> 0.003065, ub512 0.003007 -> 0.003089, all +-0.0001, top-1 97.65 -> 97.78% at ub4, ub1 identical); the quantized-cache path runs; speed unchanged. On top of it (arch 17927d991, production 9592d94b1), exact: a verify takes the dense distance index as an indexed FA bias instead of the 20 MB per-head mask.

Verify flash attention (2026-12-04, arch a778558d7..aedeb5491, production 108b1eafc..7b396460a). The 4-token verify ran the 8-column kernel with one Q head per block. In order: the padding query columns 4-7 no longer gather a bias (FA 6.22 -> 6.08 ms/step at 105k, exact); a K/V tile list made from the mask once per mask and graph, its visible blocks spread over each stream-k range, so a SWA layer at long context walks its window instead of the whole 3072-cell cache (SWA FA 26.4 -> 17.6 us/call; `GGML_CUDA_FA_NO_MASK_TILES`); the three Q heads of a K/V head packed into the `<4,4>` kernel with a bias row per (query, head) (full-attention FA 548 -> 506 us/call; `GGML_CUDA_FA_NO_GQA_BIAS`); the GQA bias gathered query-major (-> 492 us, exact); the K preload issued before the synchronous gather and stream-k ranges without a visible block skipped (exact); qkvr_tail takes the per-token temperature of full-attention passes (7 of 8 fuse, 35 kernels fewer, exact). (The FA kernel table of this fork also pipelines one Q head per block, which upstream never does; test-backend-ops then failed every unpadded-KV case and crashed on a misaligned address. aedeb5491 / production 7b396460a send those calls to the tile kernel; Inkling never takes it. Open: bf16 K/V of head 64 fail 8-16 of 4432 cases at random with CUDA graphs only, upstream passes every run.) 105k: GPU busy 17.91 -> 17.14 ms/step, step period 19.12 -> ~18.35 ms; short context 12.50 -> 12.39 ms busy. The tile list and the GQA packing are class N: deterministic; KLD against cpu32 (ub 4) 0.002939 vs 0.002902 +-0.00008, and against a ctx-4096 CPU reference (8 chunks, `cpu4k.kld`) at ub 4 with `--swa-full` 0.002813 vs 0.002954 +-0.00015, top-1 97.85 vs 97.75%. Without `--swa-full` a ub-4 perplexity never has masked blocks (its SWA cache is ~1280 cells) and both arms are bit-identical, so that run proves nothing. LocalMaxxing speed-test (reasoning-v1, dry run, manual server): 239-250 tok/s against 240-243 for 9592d94b1, inside the spread of the acceptance rate (0.69-0.74). Then (arch 97c4e366f, production 6290c7cca, exact): the F32 bias table of a verify in one kernel with its sink subtraction (mul_mat_f32_short_k 4.6 us on 27 blocks of work + k_bin_bcast 1.6 us per pass -> 2.6 us on 108 blocks): 48 kernels fewer, short context GPU busy 12.39 -> 12.20 ms, step period 13.00 -> 12.83 ms (3 rounds).

New golden (`~/work/arch/greedy_md5.py`, three prompts x 512 tokens, production and dev arguments alike): `lmx 65f5cf926480 | hash fbae7d2081d2 | prime 9f5956a45742`; 105k summary test (96 tokens) `c0dab22c`. Before (9592d94b1): `lmx 696835167e04 | hash d0eace7de313 | prime dc746c1e94a4`, 105k `322c5d2d`. Before (23c8a84fd): `lmx 1e7e0feafa1b`, hash/prime `29e531941218 / dd6b7c7e4772` with production arguments, `b7b3a846b47e / d5e2dd9de9f7` with dev arguments. `dspark-sub40k.gguf` is the reduced-vocabulary draft (`dspark-vocab/`). Production no longer sets `--arch-option inkling2.moe_sum_any_order=1` (2026-12-03): the atomic MoE sum is ~5% faster prefill, but greedy output then varies from request to request, even within one process and without a draft; with the fixed-order sum it is identical every run.

`load-mode = none` (from 7995b0f2d on; router check on the fork build: VRAM 23896 -> 24054 MiB after 120k as before, pp 120k 8243, 2k 8154, generation 163-169, no CUDA errors) keeps the token embeddings in pinned host memory, where the GPU gathers them (c0db1c5a7); without it the verify cannot read the draft tokens on the device and falls back to the host path.

VRAM (2026-12-02): on WSL the local budget of the 4090 is 22993 MiB (cudaMemGetInfo free at start), but cudaMalloc overcommits far past it (a probe reached 58 GB) and the excess is demoted to system memory: production at ~23.5 GB was slower than a test server and failed to load the draft now and then. Tracked device allocations of the preset after bbcb9db86: 22726 MiB, plus ~200 MiB of lazily loaded modules. Freed memory comes back lazily (minutes) after a process exits; running full-VRAM jobs back to back restarted WSL twice after overcommit probes and once after a memory audit. Before:  On this card a full VRAM shows up as an illegal memory access, not an out-of-memory error; anything that adds more than ~100 MB needs a 120k run before it is kept.

## Where it stands (fork 1ad6e0e89)

| | start of 2026-11-29 | 1ad6e0e89 |
|---|---|---|
| prefill 2k | 5.2k | 9.2k |
| prefill 8k | 7.5k | 10.7k |
| prefill 45k | 8.6k | 11.0k |
| prefill 120k | 7.2k | 8.5k |
| generation (6 prompts, n_max 3) | ~148 | 150-174 |

Prefill numbers are ABBA medians (DSpark, ub 2048, 131072 context); the router-mode final check on the production tree gave 8k 10316, 45k 10850/10774, 120k 8548 tok/s, generation 167-174 tok/s, no CUDA errors.

## Adopted

| commit | change | measured |
|---|---|---|
| 876fec617, 9791bd87a | device copies captured in a CUDA graph run as kernels | the WSL driver segfaulted in `cudaGraphExecUpdate` with moved D2D memcpy nodes |
| 36f417feb | materialized relative bias where FA cannot gather it (CPU, q8_0 KV) | correctness on other backends |
| 7f09b4472 | fit counts derived weights; stacking needs one precision policy | fit was 463 MiB short |
| dc9b79e63 | decode: one q8 quantization per activation, paired k/v convolutions | +0.66% tg |
| b4a21a45e | large host transfers through pinned staging buffers | registered memory ran at ~0.3 GB/s on WSL2, unregister ~150 ms |
| 607c4ba1c | DSpark reserve: lm head sized by the rows a sequence may output | ~1.6 GB less compute buffer |
| 956e1d89d | no dense FA mask when FA takes it from positions | -524 MiB VRAM; let ub 2048 fit (45k 6750 -> 8650) |
| 60ad9697a | checkpoint KV copied while the next ubatch runs | 8k 7493 -> 7639, 45k 8660 -> 8913 |
| 076405ef1 | no user-message checkpoint split before token 512 | two extra 3/9-token ubatches (~27 ms each) per request gone; 8k 7639 -> 8293-8434 |
| 2050cca40 | two staging sets, 4 MiB chunks | a draft read waited 56 ms behind the target copy; 32 MiB chunks queued ahead of the next ubatch's output read (tail ubatch 40 -> 21 ms) |
| 5f7785a36 | free-block cache for state buffers | fresh 160 MiB buffers were zeroed by THP on first write, 15-40 ms per checkpoint; 8k -> 9571-9600 |
| 971634e25 | DSpark context state read only for the last chunks | fewer draft syncs; within noise alone |
| effbf9bb7 | DSpark draft reserved as an injection graph | draft ub 2048 fits (+60 MiB vs ub 256 before); ABBA 8k 9276 -> 9637 |
| a216e28be, 0704ac395 | lazy DSpark state read; device-side wait for target features on CUDA | ABBA 2k 6416 -> 6976, 8k 9489 -> 10017, 45k 9579 -> 9915 |
| d50407974 | checkpoint state staged on the device, no sync | ABBA 2k 6990 -> 7373 |
| d2963064c | FA KQ in FP16 accumulators (NVIDIA) | pp2048 at depth 32k 9195/9529 -> 9899/10086; KLD ub512 0.00248 -> 0.00191 |
| 1ad6e0e89 | deferred input-upload sync in the scheduler; device waits after uploads; Q8_0 token rows gathered raw and dequantized on the device; several in-flight state copies | ABBA 2k 7114 -> 9200, 8k 10507 -> 10690, 45k 10443 -> 10990 |
| b227a7f62 | depth mix normalizes its own result for several tokens (the norm kernel after it is gone) | pp2048 11524 -> 11791; pp4 unchanged although the fusion applies there (rms_norm kernels 140 -> 111 per 1440 launches) |
| 2960bfe65 | server queues a device-side draft injection before waiting for the target outputs | generation 141.2 -> 144.2 (ABBA x2); the verify -> injection gap (0.46 ms of a 17.5 ms step) goes |
| c0db1c5a7 | the GPU gathers token rows from pinned host weights in place (`-lm none`; GET_ROWS of a weights buffer only, reading host input buffers in place raced: PPL 7.8) | llama-bench pp2048 11905 -> 12410 (+4.2%), KLD 0.00214 -> 0.00209; server prefill unchanged (2k 8585 -> 8582, 8k 9693 -> 9640, 45k 9902 -> 9866), as the server already overlaps the CPU gather. Kept as the base of 7995b0f2d |
| 7995b0f2d | the verify reads the DSpark draft tokens on the device: the draft graph writes its greedy ids to a token buffer, the server queues the verify behind the draft and reads the draft back afterwards; the draft reads back only the ids | GPU gap draft -> verify 0.65 -> 0.20 ms; ms per verify step 17.39 -> 16.99 (-2.3%, ABBA x2). Steps on the way: ids copied D2D after the graph 0.43 ms gap, -0.2%; plus id-only readback 0.38 ms |
| f36c8fa98 | server: near the prompt end, checkpoints only at its breaks (every batch within n_ubatch of the end made one: three per chat turn, 172 MB each over the eGPU link) | a real conversation (each turn appends its reply, ~17 new tokens, no checkpoint ever restored): prompt time per turn 225-240 -> 168-169 ms |
| 0b68a2797 | the KV cells a background checkpoint copy reads are pinned (find_slot skips them) instead of the next ubatches and seq_rm waiting for the copy; finished copy jobs are joined at once (else a later checkpoint found no staging slot and copied synchronously, ~300 ms) | prefill ABBA 8k 10221 -> 10934, 45k 10347 -> 10478, 2k unchanged; removes the ~49 ms wait at the first generation step after a checkpoint |
| c188c9173 | server: no user-message checkpoint within 1024 tokens of the prompt end (a checkpoint copy costs about as much as re-processing ~800 tokens) | same conversation: 161-187 -> 72-125 ms per turn |
| f984074a0 | DSpark injections bring back only the last block_size + 1 h_nextn rows (llama_set_embeddings_nextn_tail; all 2048 rows were 19 MB over the eGPU link, ~6 ms the next target ubatch waited for) | GPU gap before each prefill ubatch 6.42 -> 0.39 ms; prefill 8k ~10.0k -> 10.4k, 45k 10.1-10.3k -> 10.5k, 120k within noise; generation acceptance unchanged |
| 396b3b37b | server: no checkpoint break in the first 512 prompt tokens (a 2051-token prompt ran as 3 + 2044 + 4; the 3-token batch's fresh graph cost ~40 ms of host time with the device idle) | prefill ABBA 2k 9077 -> 9773 (+7.7%), 8k 10071 -> 10026, 45k 10154 -> 10208 |
| 20ded7b6a | the DSpark rnn head builds its sampled draws only for probabilistic drafting (greedy drafting, the default, discarded three top-k-of-64 over 200k, sorts and softmaxes per draft); the device-token sampler is greedy alone | ms per verify step 16.08 -> 15.77 (-1.9%, ABBA x2), generation 153.8 -> 159.4. The draft graph: 3 layers (264 MB Q8_0), the target's 201k lm head (492 MB Q8_0) and a 102 MB bf16 Markov projection per block token, ~1.07 GB read, ~1.2 ms at 900 GB/s against 2.15 ms measured before |
| 348602900 | BF16 GEMV of short rows (K <= 1024, one column) with a warp per four rows: the DSpark Markov projection (K 256, 200k rows) ran one block per row at ~640 GB/s | draft GPU 1.84 -> 1.77 ms, step 16.12 -> 16.03 ms (ABAB, env switch); test-backend-ops bf16 MUL_MAT 241/241. Draft after it: lm head 0.53 ms at ~940 GB/s (no headroom), layers and Markov GEMVs 750-880 GB/s, the rest (~0.6 ms) is ~150 small kernels |
| 713e0c301 | decoding (<= 64 tokens): the q, k and v controls of a looped layer next to each other in the graph and run as one launch each for the down projection and the mix (job index in blockIdx.z, h in pool scratch, a clash check on every pair of jobs) | launches per token 1735 -> 1650; tg128 108.9 -> 111.1; pp2048 unchanged (the reorder is limited to <= 64 tokens, ub512 KLD 0.002160 exact) |
| 4921039cd | the rms_norm*w after each gated control done by the control's mix kernel: the last block of a row (a counter per row, reset by that block) sums the blocks' squares in block order and writes the normalized row | rms_norm launches 479 -> 191 (tg2); tg128 111.05 -> 111.62 (6 alternating pairs, 5 won); KLD ub4 0.002364 -> 0.002478 (within +-0.00023) |
| ddfcd518a | one token with the norm of its result goes through the one-pass depth mix kernel too (the older kernel gave each logit one warp walking the row: 18 logits over 8 warps, three rounds of 72 loads) | tg128 111.9 -> 115.1 (per-rep medians, 30 each); KLD ub1 0.002042 -> 0.002027 |
| f500aff24 | the control's down projection in one float4 pass: the norms factor out of the two half dots, one reduction instead of three | tg128 115.73 -> 116.26; KLD within noise |
| 35b4ab187 | the CUDA graph is not cut into a new 512-node chunk while a side-stream fork is open | a fork left unjoined at a chunk boundary broke the capture |
| 9025234aa | at each decode attention (<= 4 tokens) a side stream prefetches the next pass's dense weights (MUL_MAT weights from after this pass's MoE to the next MoE, <= 48 MiB) into L2 with `prefetch.global.L2::evict_last`; joined at the next attention | tg128 119.4 -> 126.7, pp4 328 -> 352.8, KLD identical. Per pass (CUPTI): GEMVs 36.9 -> 33.7 us, gaps between kernels 25.4 -> 4.2 us; flash attention beside it 7.9 -> 14.7 us |
| 4ee3fc1df | MoE GEMV (<= 16 tokens) copies the ids and expert scales to pool memory when dst overlaps them | crash at ub 4 with the prefetch's tensor lifetimes |
| a9dfdb66b | the loop messages of all looped layers as one stacked weight, mixed once per pass instead of per layer (env LLAMA_INKLING_PER_LAYER_MSG restores the old path) | tg128 127.2 -> 129.1, pp4 352.4 -> 357.4 |
| 3129bf1f2 | prefetch width 16 blocks for one token, 64 for the verify | tg 116.1 -> 117.2 (session baseline had drifted to ~116); pp4 unchanged |
| 4c5a80b2f | small async host<->device copies of a stream run as one kernel at its next operation (uploads <= 64 KiB staged in pinned memory, reads <= 256 B into pinned memory); GPU stores to host memory run at ~0.8 GB/s here, so larger reads keep the copy engine | server ms per step (4 rounds) 14.75 -> 14.19, 14.82 -> 14.25, 14.91 -> 14.41; KLD unchanged |
| 850575f26 | DSpark: the injection writes its h_nextn rows to the draft context's device buffer and the draft graph reads the anchor state there (llama_set_embeddings_nextn_dev_self), no 36 KB read back | greedy drafts identical; ms per step within noise (14.49 -> 14.15, 14.08 -> 14.18, 14.30 -> 14.25); the base for queueing the draft without the host |
| 17d736a1b | full-vocabulary sampler rows (temperature without a truncating sampler, the server default) stay on the device until read; common_sampler builds its candidate array only when asked | temperature 0.8: ms per step 16.18 -> 14.15, 16.16 -> 14.10, 16.22 -> 14.16 (a 4-token verify moved 6.4 MB back per step); same seed gives identical text and top logprobs with LLAMA_EAGER_SAMPLING |
| b667dbe1e | argmax of up to 32 rows of >= 32768 columns split over 64 blocks per row (one block per row took 27 us for a 200k logits row; the DSpark draft takes six per step) | draft graph 1840 -> 1698 us; test-backend-ops vocabulary-sized ARGMAX cases |
| c8d8e79f3 | a greedy DSpark block with the state on the device uploads no host state rows (they were all zero) | draft graph 1698 -> 1659 us |
| 0b94ffae7 | a registered fusion that computes node i alone (returns 0) is no longer computed a second time by the generic path | latent: the earlier router-to-mmvf experiment had measured this double work |
| 8423cc53a | the F32 router (128 x 2304) of a 2..8-token batch on one block per row (the matrix kernel ran 4 blocks: 9.8 us per pass, ~120 GB/s) | 4.2 us per pass; verify graph 12001 -> 11727 us; KLD ub4 0.002382 -> 0.002255 (summation order), ub1/ub512 unchanged |
| 92a79d70f | the pass-wide message mix only for batches of <= 64 tokens | a9dfdb66b had grown the 2048-token compute buffer 782 -> 1925 MiB, and the 131072-context production preset no longer fit (the draft model failed to load) |
| 5c8e8f3a1 | a second scheduler and compute buffer for the batches with outputs (llama_set_graph_per_outputs), used by the DSpark draft context: its injection and draft block graphs are both reused instead of rebuilt, reallocated (with a host sync) and recaptured every step | host time on the draft path ~350 us per step (build 40, alloc 205, CUDA graph 104); ms per step 13.06 -> 12.61, 12.93 -> 12.58, 12.92 -> 12.72; +10 MiB |
| 61210251a, 224dd1e02 | the q/rel/gate parts of every layer in host memory, only their stack on the device; the DSpark Markov embedding (markov_w1) with the input layer (host) | production preset at 131072 context: 24112 -> 23023 MiB of tracked device allocations (MALLOCBT); KLD identical |
| d7de31f68 | the SWA k and v parts in host memory too; the layers that take k and v from different inputs read row views of the stacked kv (leaves, not VIEW nodes); the loop model re-shares its physical layers after post_load_tensors | 23023 -> 22919 MiB; KLD identical, decode ABBA neutral. A first version left the looped layers on the host parts: 40 graph splits, +42 MiB compute buffer |
| bbcb9db86 | the prefill bias table in 256-token chunks into one F16 table (a REPEAT the CUDA backend skips; each chunk copies into a view of the previous one so every view is consumed; built from build_attn after q, k, v and r so the qkvr tail fusion still matches) | at the 781.6 MiB peak only 600 MiB was live: the F32 projection (193.5 MiB, never written by the fused kernel), its F16 copy (96.8) and 181 MiB of holes. Compute buffer 781.6 -> 588.1 MiB, preset 22919 -> 22726 MiB; PPL ub 2048 and KLD identical, fused and unfused; decode neutral, pp8192 within noise. Chunk 512: +18 MiB, 1024: +97 MiB |
| 5a56a6baf | the CUDA graph is cut into chunks where the L2 prefetch joins its fork (it never had a node without an open fork, so the ~1730-kernel verify went out as one cudaGraphLaunch of ~1.6 ms on the host, the GPU idle ~480 us after the draft plus a ~270 us stall inside); after a cut the fork moves to the next node (a chunk that starts with a fork starts ~100 us late); default chunk 2048 nodes | ms per verify step 12.96 -> 12.87, 13.13 -> 12.93, 13.03 -> 12.97; tg128 132.5 -> 134.3 |
| ec48d72d5 | server: the end of a yield does not wait for an idle worker thread (two thread wake-ups, ~130 us, after the verify and around the draft; the earlier try was hidden by the draft graph re-reservation that 5c8e8f3a1 removed) | host after the verify sync 131 -> 14 us, draft launch 145 -> 71 us; ms per step 12.92 -> 12.76, 13.00 -> 12.83, 12.92 -> 12.80 |
| cf0a51220 | the attention gate is read as a view of the stacked q/rel/gate product (a CONT per pass) | 4-token graph 1522 -> 1475 kernels, ~60 us less per verify |
| 8d629fc70 | one main CUDA stream per device for all backend contexts: a kernel queued behind an event of another stream starts ~200-230 us late under WSL (11 us in order, `~/work/arch/mb/xs.cu`), and the injection and draft waited on the verify that way; each context synchronizes on a done event recorded where another context starts queueing | GPU idle per step 1.10 -> 0.91 ms; ms per step 12.76 -> 12.67, 12.81 -> 12.73, 12.93 -> 12.80; temperature 0.8 and prefill 8k/30k unchanged |
| a93f0b228 | a few-token tiled MoE keeps its src1, ids and scale allocated until the fused scale MUL (the output was placed over the dead src1, so the kernel copied it first) | 4-token graph 1475 -> 1439 kernels; ub 2048 compute buffer unchanged |
| 73c515938 (was a479fa586, 45815cbab) | the attention gate sigmoid(g)*x and its q8_1 copy for the output projection in one arch kernel, put into the GEMV activation cache | 4-token graph 10442 -> 10386 us (fires 43 times); KLD and greedy tokens identical |
| 17033d039 (production 14faba722) | gated control mix: a warp takes a channel for up to 4 tokens with every load issued before the first FMA; the block that is last for several rows reduces their partials side by side (each in the order of a 256-thread block reducing it alone) and writes them with float4 | bit-identical (memcmp in `~/work/gapbench/gcbench.cu` for 1/3/4/7 tokens, greedy and 105k golden); 3 controls + norm 14.8 -> 10.0 us, 1 control + norm 7.4 -> 6.8 us; untraced step 12.58 -> 12.45 ms |
| f9c877428 (cd01161dd) | ssm conv update for <= 4 tokens: the window, residuals and taps of all tokens loaded first, the head norms of the tokens reduced side by side behind one barrier | bit-identical; 2.22 -> 1.62 us (no norm), 2.5-2.6 -> 1.75 us (norm, k/v pair); step 12.49 -> 12.34 ms |
| 81c990dc2 (c895b874b) | depth mix (one block per token) with the row of each thread in registers (n <= 3072, <= 6 columns): one round of loads instead of one per pass | bit-identical; 3.2-4.2 -> 2.3-3.05 us; step 12.38 -> 12.22 ms |
| 6abae800b (15f931f4e) | rel bias table: the bin's 16 weights read as float4 before the barrier that stages r and the sinks | bit-identical; verify 2.63 -> 2.12 us (48 per step), prefill 22.2 -> 20.0 us; GPU busy -31 us per step, the step itself inside its noise (12.25 -> 12.21 ms) |
| 59af2b3b9 (49b730388) | the decode mask of one sequence that owns every used cell (causal, no SWA) read from the cell position array; the relative distance index written in place into its host buffer (it was a temporary vector copied after) | bit-identical; at 105k the host spent ~275 + ~280 us per verify filling them and a 300 us host delay probe added 0.30 ms per step there (the host is on the critical path at long context, ~20 us ahead at short); mask -> 40-60 us, index -> 170 us (its 1.7 MB of writes); 105k step 17.92 -> 17.78 ms |
| 032ef942f (ef8708a4c) | the visible K/V blocks of a verify split over the CUDA blocks of a tile by block index, not through the padded K/V length; Inkling pads n_kv to multiples of 2048 from 2048 cells on (`hparams.n_kv_pad_coarse`, other models 256) | class N: goldens and the 105k test unchanged, a re-sent 105k prompt differs; KLD c512 ub4 0.002939 -> 0.002939, c4096 swa-full ub4 0.002813 -> 0.002760; 105k step 17.73 -> 17.55 ms (a new n_kv every 2048 tokens instead of 256, ~9 ms of host time each); short unchanged. A uniform 2048 pad was neutral on short chats: n_kv 1280 -> 2048 grew the verify FA grid (64/96 -> 256 blocks) by ~0.3 ms per step |
| draft `dspark-sub40k.gguf` (no code change, `dspark-vocab/`) | the DSpark draft drafts from 40960 rows: its lm head and Markov projection are those rows of the target lm head and of `markov_w2`, with `d2t` (the draft lm head read drops from 492 MB to 100 MB, the Markov projection from 3 x 102 to 3 x 21 MB) | server A/B 6 rounds, median tok/s: hash 152.2 -> 158.0, lmx 233.1 -> 237.0, math 152.3 -> 168.9, prime 209.8 -> 212.6 (mean +3.9%); greedy tokens of three prompts x 512 identical to the full draft. A 16k vocabulary lost on prime (acceptance), 27k gave +1.6% |

The layers were sorted out on 2026-12-03: the 17 generic changes made on arch/inkling2 since its base went to common (e799168a7; commits that touched both layers split), arch/inkling2 rebased on it with the same tree (73c515938). common against upstream 36d818e16: KLD 0 at ub 512 and ub 1 and greedy tokens identical on LFM2-1.2B, Llama-3.2-1B, Qwen3-1.7B Q8_0 and Qwen3-0.6B BF16, a speculative pair on one GPU identical, tasks arriving during a server yield answered with identical outputs, ARGMAX tests 11/11.

Production cf0a51220 (lmx, 8 runs each): ms per verify step 13.41 -> 13.18 against bbcb9db86; tok/s 246-255 on the last four (acceptance 73-80%).

Round of 2026-12-02 (f500aff24, the production build, -> 8423cc53a), test server with production options, 3 alternating rounds, ms per verify step: greedy 15.34-15.40 -> 13.37-13.46 (prime 181 -> 204, hash 131 -> 148, math 132 -> 157 tok/s); temperature 0.8: 17.62-17.86 -> 13.44-13.68 (prime 140 -> 180, hash 116 -> 155, math 106 -> 134 tok/s).

Round of 2026-12-01 (4daa09cf8 -> f500aff24): tg128 at depth 1024 109.7 -> 116.3 (+6.1%, medians of 30 per-rep samples); pp4 at depth 1024, the verify step, 316.5 -> 321.3 (60 samples each, the gain is all from 713e0c301); pp2048 8.6-8.7k -> 9.0k.

## Tried and dropped

### 2026-11-29

| what | measured | why dropped |
|---|---|---|
| inject a whole target batch into the draft in one call (draft ub 256) | aborts: `non-causal attention requires n_ubatch >= n_tokens` | the draft's attention is non-causal; replaced by reserving the draft as an injection graph (effbf9bb7) |
| draft ub 512 with the decoder reserve | 8k 8065, 45k 8323 (from ~9.5k) | over the VRAM limit, the card pages |
| mix weights as one 2D matmul in the inject graph | 1.9 -> 2.9 ms per 256-row chunk | slower kernel choice for K=4 |
| F16 double-buffered layer-input buffers (inject overlaps the next target ubatch) | ABBA 8k 10437 -> 9737, 45k 9844 -> 9355 | the two streams contend on the GPU; single-run mz had shown a gain that ABBA did not confirm. Diff: `~/work/inkling-tune/pingpong_rejected.diff` |
| two executable CUDA graphs alternated per key (update one while the other runs) | ABBA 8k 10613 -> 9543, 45k 10955 -> 10169 | slower; diff: `~/work/inkling-tune/flip_rejected.diff` |
| server-side pool of checkpoint buffers | still faulted fresh buffers | the prompt cache shares checkpoints (use_count > 1), so most were never returned; replaced by the allocator block cache (5f7785a36) |
| state jobs without merging the staged and KV reads into one transfer | ABBA 8k -2..-7% | the staged part (3.8 MB) took the small-transfer path, which waits for the busy compute stream (182 ms); merged in 1ad6e0e89 |
| `llama_get_memory` waiting for background state copies | 76-330 ms GPU idle before the tail ubatch | metadata calls do not touch the cells the copy reads; replaced by a wait on memory-mutating API calls and on shifts |
| draft n_max 1, 2, 4, 5, 6 | 126-129, 141-142, 145-147, 142-144, 138 vs n_max 3: 149-157 | verify cost grows faster than acceptance |
| small-token controller kernels (weights read once for all tokens) | pp4 290 -> 287 | the controller is latency-bound (two ~6 us kernels), not bandwidth-bound |
| PDL (programmatic dependent launch) | n/a | Hopper (sm_90) and later only; the 4090 is sm_89 |
| skip graph nodes with no elements (the recurrent-state fill, empty in a decode step: 48 launches per graph) | pp4 293.4 -> 293.0 | an empty kernel costs nothing measurable inside a CUDA graph; the ~5 us per small kernel is its work and memory latency, not the launch. Patch: `~/work/inkling-tune/zero_rejected_patch.py` |
| CUDA host wait mode (cudaDeviceSchedule spin / yield / blocking sync vs auto) for the step syncs | generation auto 146.4/148.0, spin 143.9/147.4, yield 148.3/143.3, block 142.9/148.4 | no difference beyond noise: the host gaps of a step are not the wake-up of the sync. Patch: `~/work/inkling-tune/sched_rejected_patch.py` (env GGML_CUDA_SCHEDULE) |
| graph reuse for the draft decode across the injection graph | not built | a reused graph still costs 0.19-0.27 ms on the host against 0.31 ms rebuilt; ~0.1 ms of a 17.4 ms step, and two live graphs need a second scheduler and compute buffer |
| depth mix split over 8 channel blocks per token for <= 8 tokens (partial dots exchanged through global memory, one kernel) | pp4 293.8 -> 294.5, pp2048 unchanged; KLD ub4 0.00189 | the kernel ran (80 per graph) but the verify time did not move: the 0.97 ms that leaving the mixes out saves is not their parallelism. Patch: `~/work/inkling-tune/dmwide_rejected_patch.py` |
| readers of the layer input buffer wait for the target graph, not its output copies (in 7995b0f2d) | GPU gap verify -> injection 0.21 -> 0.22 ms | no effect; kept as it is not slower. The remaining 0.2 ms is not the output copies |
| DSpark draft parts left out (GPU timeline, draft 1.84 ms whole) | lm head out 1.31 ms (-0.53), softcap out 1.82 ms (-0.02); leaving the Markov projection out broke the graph build | measurement, not a change |
| CUDA graph settings for the verify: one graph instead of 512-node chunks (GGML_CUDA_GRAPH_CHUNK_SIZE=100000), the multi-stream graph optimizer (GGML_CUDA_GRAPH_OPT=1), both, 128-node chunks | pp4 at depth 1024, 3 rounds: default 305-310, one graph 299-313, optimizer 307-310, both 308-312, 128 nodes 303-306 | within noise: chunk launches are queued back to back, and the branches the optimizer can run side by side are too few |
| rms_norm * weight writes the q8_1 copy for the next matrix-vector product (no separate quantize_q8_1), and fused gate/up products read that copy | quantize kernels 1174 -> 801 per 3000 launches (612 fused), pp4 309.6 -> 310.4, pp2048 12363 -> 12490 (noise), KLD ub4 0.00238 | no gain: the third kernel-count cut (empty nodes, controller kernels, this) that leaves the verify time where it was. Patch: `~/work/inkling-tune/normq8_rejected_patch.py` (env GGML_CUDA_NO_NORM_Q8) |
| draft length per step: n_max 1..6 at production flags (2 passes) | ms/step 12.66, 14.61, 15.47, 17.00, 18.27, 19.57; tok/s 134-138, 148-150, 160-164, 152-160, 152-153, 146-149 | n_max 3 stays: its step costs only 0.86 ms more than n_max 2 |
| adapting n_max from the previous step's acceptance (offline, per-step acceptance at n_max 5 from LLAMA_TRACE) | best up/down rule 160.4 vs static n_max 3 155.8 in the same model (+3%); oracle per step 180.7 | every change of the verify size rebuilds its graph (up to 8 ms), so the +3% does not survive |
| cutting the draft at the first token whose top-10 softmax max is below a threshold (offline; acceptance by confidence quartile 0.21-0.33 / ~0.6 / ~0.9 / ~1.0) | n_max 3, p < 0.5: 161.7 -> 168.9 (+4.5%); n_max 5, p < 0.7: 152.5 -> 173.4, +7.2% over n_max 3 | not built: the cut must be known before the verify is queued (loses part of 7995b0f2d), variable verify sizes need one graph and scheduler per size, and the draft block stays K+1 long; ~+3% net expected |
| verify rows that reuse row 0's experts (MOE_ALIVE, pp at depth 1024) | ms per graph: 3 rows 12.0, 4 rows 13.0, 6 rows 14.9; 6 rows with 3 alive 14.1-14.5, with 1 alive 13.5-14.4 | a verify row costs ~1 ms, and the expert reads are a small part of it: a fixed-size verify with dead rows saves ~0.5 ms, not the 3 ms of the smaller graph. Patch: `~/work/inkling-tune/alive_rejected_patch.py` |
| draft cut by confidence, built: the DSpark rnn head returns each token's softmax probability for --spec-draft-p-min, and the target keeps a scheduler and graph per verify size (2..n_max+1) | server, 6 prompts: n_max 3 no cut 160/229/121/188/128/190 tok/s, n_max 3 p_min 0.5 107/193/105/164/141/176 (ub 1536 to fit); at ub 2048 the per-size compute buffers (~45 MB each) push VRAM to 24.13 GB and the card pages (verify 13 -> 63 ms, 30-40 tok/s) | the offline model was wrong: it charged a cut step c(kept), which includes a shorter draft block, but the block stays n_max + 1. A verify row costs ~1 ms (verify 13.11 -> 12.87 ms median with cuts), an accepted token is worth ~6 ms, and deciding the cut on the host adds 0.39 ms (draft -> verify gap 0.19 -> 0.58). Re-simulated with these costs: n_max 3 161.6 -> 162.2 at best, n_max 5 below. Patch: `~/work/inkling-tune/cut_rejected_patch.py` |
| the injection's read event recorded right after its graph instead of after its output copies | prefill ABBA 2k 9373 -> 9291, 8k 9694 -> 9754, 45k 10299 -> 10096, 120k 8413 -> 8343 | no gain: the target did not wait on that event; the 6.4 ms gap before each ubatch was the 19 MB h_nextn copy itself (fixed by f984074a0) |
| attention at depth (120k prefill, per 2048-token ubatch) | 177 ms at depth 8k to 304 ms at 112k, 1.27 ms per 1k of depth = ~158 TFLOPS on the 8 full-attention layers (24 heads x 128) | measurement: about half the FP16-accumulate tensor peak, with the mask and KV writes in the slope too; FA was tuned before (see 2026-11-27..28) |
| one CUDA stream shared by the draft and target contexts (no cross-stream event waits) and host syncs on an end-of-decode event | generation 146.4 -> 145.9 (ABBA x2); GPU gaps draft->verify 0.43 -> 0.46 ms, verify->inject 0.20 -> 0.38 ms | the gaps are not event-wait latency; same-stream graphs still start ~0.45 ms apart. Again on 7995b0f2d: draft->verify 0.214 -> 0.219 ms, verify->inject 0.232 -> 0.396 ms (the verify's output copies now sit before the injection): ~0.2 ms between two graphs queued back to back is the floor here. Patches: `~/work/inkling-tune/shared_rejected_patch.py`, `shared2_rejected_patch.py` (env GGML_CUDA_SHARED_STREAM, LLAMA_SYNC_EVENT) |
| subsystem left out of a 4-token graph (pp4 at depth 1024, 293.8 tok/s whole) | MoE out 517 (-5.9 ms), controller out 317.6 (-1.05 ms), depth mixes out 314 (-0.97 ms); attention out and convolutions out break the graph | measurement, not a change: where the verify time sits |

### 2026-12-01 (decode kernels)

| what | measured | why dropped |
|---|---|---|
| q8_1 copy of an output written by the kernel that makes it (depth mix and control norms, sigmoid gate), registered in the mmvq q8 copy so the next product skips its quantize launch | quantize_q8_1 launches 544 -> 212 (tg2), KLD equal to the last digit; tg128 113.03 -> 112.11 (medians) | no gain: the work moved into single-block tails of the producers. Found on the way: the mmvq q8 buffer is made only outside a graph capture, so Inkling decode never had it. Patch: `~/work/adraft/q8_epilogue_rejected.diff` |
| control mix with four channels per warp, the fence only on lanes that wrote | +0.86% then -0.2% in two A/Bs of 30 | within noise. Patch: `~/work/adraft/mix4_fence_rejected.diff` |
| the relative-bias mask kernel of decode (46 per token) taken into the FA vector kernel | priced in place: the mask kernels cost within noise (-85 us +-130) | nothing to win; the vector kernel keeps its dense mask |
| FA parallel blocks for <= 4 tokens set by hand (12 / 16 / 24 against the heuristic) | pp4 medians of 60: depth 1024 320.7 -> 323.2-325.4, depth 8192 312.2 -> 312.9-315.7 | +0.3..1.5%, at the A/B noise; would need an arch hook into the common heuristic |
| one-launch decode attention (arch kernel for F16 KV, head 128, <= 4 tokens: KV split per KV head, the last block combines with the sink) instead of the vector kernel and its combine | v1 tg128 120 -> 98, pp4 330 -> 271; v2 (V pass over 4 warps) tg128 120 -> 104-111, pp4 330 -> 293 | the thread-per-key score pass reads q from shared memory for every FMA; the upstream vector kernel is faster here. Patch: `~/work/adraft/attn_decode_rejected.diff` |
| speculative expert prefetch (each MoE pass records its experts; the next loop iteration or token prefetches 4-6 of them into L2) | hit rate 52% (previous loop iteration 59-62%, previous token 41-46%, router on the pre-attention residual 30-35%); tg 123.9 -> 120.8 (6 guessed at the attention) or 110.8 (at the previous MoE) | L2 cannot hold the guessed experts (~27 MB) next to the next pass's dense weights (~30 MB) |
| L2 policy: persisting L2 (48 MiB), evict-first MoE expert loads, demoting the previous prefetch's lines to evict_normal | q/rel/gate 940 -> 1583 GB/s, k+v 866 -> 1128; but flash attention 14.7 -> 28.0 us per pass while the prefetch overlaps it; tg 115.2 -> 111.4, pp4 320.3 -> 310.7. Started later (after the attention) it competes with the MoE: tg 98 | the side-stream prefetch shares memory and SMs with whatever runs beside it; no placement won. Patch: `~/work/arch/l2_policy_experiments.diff` |
| prefetch kernel on the main stream | 24.5 us per pass on the critical path: tg 115.6 -> 103.9 | hint issue is throttled by the memory queues |
| priced in place on 4921039cd (each launch of a family repeated once, tg128 medians): depth mix 584 us of 8.9 ms per token, controls 408 (mix 306, down 140), FA 382-672, convolutions 129-215, MUL_MAT 1837 (L2-warm repeats, an underestimate), rms_norm / cpy / softmax / argsort / set_rows within noise | | measurement: which small kernels cost; removing a launch alone buys ~0.5 us, cost is the serial work inside |

### 2026-12-02 (the step around the kernels)

Per step (prime, greedy, CUPTI with runtime API and memcpy records, `~/work/arch/stepapi.sh`, `stephost.py`): verify 11.5 ms, draft 1.7-1.9 ms, injection 0.07 ms, GPU idle 2.1 ms before 4c5a80b2f and ~1.1 ms after it. Two graphs queued back to back start 8 us apart; a launch into an idle GPU starts 75-190 us after the call; a kernel <-> host round trip through mapped memory takes 7 us (`gl.cu`).

| what | measured | why dropped |
|---|---|---|
| rejection sampling of a probabilistic draft on the device (p of the draft token, residual mass and a residual draw per verify row, `llama_set_spec_verify`) | the production draft is greedy, so the server never ran it; probabilistic drafting at temperature 0.8: 14.5-15.4 vs greedy 13.7-14.2 ms per step | no user. Diff: `~/work/arch/specverify/full.diff` |
| a gate kernel at the end of every graph that spins on a mapped flag until the next work is queued (a launch into an idle GPU starts 75-190 us late, behind a spinning kernel 8-10 us after the release) | ms per step unchanged; the gates were released by the event records right after each graph, and the remaining gaps are host time, not launch latency | Diff: `~/work/arch/gate_nogain.diff` |
| MoE GEMV for 2..8 tokens with one block per expert (each weight tile read once for every token that chose it; ncu: per-pair blocks request 99 MB from L2 for 36 MB of DRAM) | gate_up 68.8 -> 72.2 us, down 35.9 -> 37.7 us per pass, bit-identical | L2 already deduplicated the pairs; fewer, heavier blocks. Diff: `~/work/arch/moe_gemv_shared_slower.diff` |
| an empty fork/join at the start of every captured graph (a 200-kernel single-stream graph launched into an idle GPU stalls ~80 us partway; one that starts with a fork does not, `fork.cu`) | the verify's stall (~110-290 us, ~16 kernels in, on every step) stays, one kernel earlier | a graph of ~1700 kernels queued behind an event stalls ~100 us once wherever it is (`dep.cu`, with or without a host sync, same stream or not). Diff: `~/work/arch/graph_fork_prologue_nogain.diff` |
| draft n_max 2 / 4 on 5c8e8f3a1 (server, greedy, 2 rounds) | n_max 3: 216-220 / 156-161 / 155-165 tok/s (prime / hash / math); 4: 206-211 / 144 / 140-156; 2: 197-201 / 155-159 / 139-170 | n_max 3 stays |
| attention weights prefetched again right after a verify MoE (the MoE, ~100 MB, streams the attention-time prefetch out of L2) | q/rel/gate 17.1 -> 15.2 us, wo 10.2 -> 9.4 us, but the MoE weighted reduction after it 1.8 -> 5.7 us; verify 11727 -> 11726-11731 us | the gain moves to the kernels it competes with. Diff: `~/work/arch/postmoe_prefetch_nogain.diff` |
| uploads up to 2 MiB staged so the scheduler skips its upload wait; the end of a server yield not waiting for an idle worker thread | host lap after the verify 159 -> 16 us; ms per step within noise in both A/Bs | the remaining waits are the draft graph's re-reservation (it alternates with the injection in one scheduler) and launches into an idle GPU. Diff: `~/work/arch/staged_yield_nogain.diff` |

### 2026-12-02 (single-GPU data flow)

| what | measured | why dropped |
|---|---|---|
| attention input split over two streams (q/rel/gate beside k/v) | pp4 354.1 / 354.0, tg 126.3 / 126.6 | no gain; a branch starts 9-13 us late. Patch: `~/work/arch/flow_attn_input_nogain.diff` |
| own decode flash attention, third version | 22.6 us per pass beside the prefetch, upstream vector kernel 14.7 | slower. Patch: `~/work/arch/attn_decode3_rejected.diff` |
| next pass's KV rows in the prefetch | flash attention unchanged | it competes for DRAM bandwidth, not for L2 space. Patch: `~/work/arch/kv_blocks_experiment.diff` |
| one persistent kernel per pass (grid.sync between ops), microbenchmark | per op: elementwise 2.2-2.4 us vs 2.9 in a graph, 128x2304 GEMV 3.7-4.0 vs 4.5 | not built: ~0.6 us per op, ~8% of a token at best. An op's floor is the L2 write, sync and re-read, which stays |
| conv after attention and the depth mix in one kernel | 11.7 -> 12.3 us per pass | the conv ran on 18 blocks, now one; the saved launch is paid back. Patch: `~/work/arch/conv_mix_nogain.diff` |
| control kernel that reads its weights once for 4 tokens | 13.7 -> 16.6 us, output identical | fewer blocks, less parallelism. Patch: `~/work/arch/control_mt_slower.diff` |
| router of the 4-token verify through the vector GEMV | +2.6 us per pass | the vector kernel is slower at 4 columns. Patch: `~/work/arch/router_mmvf_slower.diff` |
| draft n_max 2..6 on 3129bf1f2 (server, 320 tokens, greedy; prime / hash / math) | 2: 167.0 / 134.1 / 131.2; 3: 181.2 / 130.1 / 134.8; 4: 175.9 / 117.1 / 120.7; 5: 163.8 / 114.2 / 110.3; 6: 165.6 / 115.5 / 108.1 | n_max 3 stays |
| `--spec-draft-p-min` > 0 with the production DSpark draft | ~121 tok/s on every prompt (n_max 3, p_min 0: 151 mean) | the draft GGUF has no confidence head: the server logs `DSpark draft has no confidence head` and runs without speculation |

### 2026-12-02 (verify kernels and the step, after the VRAM round)

4-token graph at depth 1024 (CUPTI, `~/work/arch/graphfam.py`): 10.5 ms, MoE 4.0 ms (above the DRAM rate: the four tokens share experts through L2), dense GEMVs 1.6 ms at about the DRAM rate (ncu bytes; earlier estimates in this log were half the real bytes), q8_0 MoE layers 0.57 ms, controls 0.78 ms, flash attention 0.83 ms, ~20 families of small kernels 1.8 ms, gaps 0.4 ms. ncu restarted WSL; in-graph traces only.

| what | measured | why dropped |
|---|---|---|
| first CUDA graph chunk of 128 nodes (the device starts while the rest is launched) | pp4 and tg128 lower at every size tried | the device already starts while a launch is in progress |
| control mix with the forget/gain rows read once for all tokens (8 lanes per channel) | 11.1 -> 12.9 us per call | the last block normalizes the rows one after another; weight reads were not the limit. Diff: `~/work/arch/control_mix_mt2_slower.diff` |
| MoE expert weights loaded evict-first in L2 | MoE 45.6 -> 60.5 us per call, dense GEMVs unchanged | the tokens of a verify share experts through L2; eviction was not what limits the GEMVs |
| 4 or 8 rows per block in the 2..4-column MMVQ | 9.3 -> 9.6 / 10.0 us | slower |
| the L2 prefetch forked after the output projection instead of at the attention | ms per step -0.05 / -0.01 / +0.04 | no gain. Diff: `~/work/arch/prefetch_after_wo_nogain.diff` |
| graph chunks of 4096 / 8192 nodes with the shared stream | ms per step +0.13 / -0.09 / +0.13 (8192); tg128 within noise | 2048 stays |

### 2026-12-04 (verify flash attention)

| what | measured | why dropped |
|---|---|---|
| draft vocabulary from 284 more corpus prompts (202k output tokens; 40k and 43k rows) | the target tokens outside sub40k were 1.6% of lmx, 2.5% of a code prompt; acceptance on lmx / hash / prime / math identical (345/497 on lmx with every vocabulary) | the draft would not have proposed the missing tokens anyway. Files: `~/work/vocab3/` |
| the CUDA graph chunks of a reused graph as one executable of child graphs | the ~35 us gaps at the chunk boundaries go, the first kernel of the merged graph starts ~97 us late instead of ~23; short period within noise, 105k +0.2-0.3 ms | the launch latency grows with the graph. Diff: `~/work/lmxcap/merged_graph_nogain.diff` |
| the whole graph as one CUDA graph (`GGML_CUDA_GRAPH_CHUNK_SIZE=0`) | short period -0.05..-0.15 ms, 105k +0.35..+0.7 ms | the same |
| an empty fork/join (event record and wait on a side stream) every 4 / 8 / 12 nodes of a capture, against the stall below; and only in graphs of <= 2048 nodes (the draft) | short period 12.8 -> 14.3 / 13.5 / 13.1 ms; draft only 12.78-13.04 vs 12.55-12.82 | the edges slow every graph launch (chunk boundary 35 -> 211 us) more than the stalls cost. Diff: `~/work/lmxcap/graph_dep_edges_nogain.diff` |
| candidates for the pass chain reviewed with Codex: the bias table inside the qkvr_tail R warps, splitting top-k, a side stream for the sink projection, no FA fixup, more streams | not built | each either moves work into a few blocks, or the branch starts later than the work it hides; the loop-entry message mix runs only twice per step (~15 us to win) |

On this machine a captured linear chain of kernels stalls ~10-15 us after every 16 kernels (`~/work/gapbench/gap.cu`: 256 one-microsecond kernels in a CUDA graph take 436 us with 79 such gaps, 292 us with an empty fork/join every 8 kernels; one long side kernel over the chain: 410 us). The verify graph does not show it because the L2 prefetch forks a side stream at every attention: without the prefetch a step is ~0.9 ms longer, mostly from these stalls coming back. The draft graph (~220 kernels, no fork) had ~13 of them per step. (cudaGraphLaunch looks like 95-150 us of host time under CUPTI; host timestamps without it give ~20 us for a whole graph_compute.)

Glue between the GPU work (2026-12-04, production ae9c6165a, 4d4d9146a, exact): the L2 prefetch now also forks in a graph without a MoE (the DSpark draft: weights from one attention to the next), which removes most of the draft's 16-kernel stalls (draft 1294 -> 1193 us, its idle 314 -> 207 us); and `mask_embd` of the DSpark draft is an output-layer tensor on the device, so its three constant rows (27 KB) are no longer copied up from host memory at the start of every draft block (~20 us on the critical path). Step period 12.82 -> ~12.74 ms short, ~18.05 -> ~17.9 ms at 105k. LocalMaxxing speed-test, normalized by tokens per step (1 + 3 x acceptance): 78.4-81.0 vs 76.7-77.7 for 9592d94b1. The host path from the verify's sync to the next draft launch is ~94 us median (acceptance 24, server 8, draft batch 17, decode prep 26, launch 19); a host->GPU->host round trip of a tiny kernel is 32 us on this eGPU. Queuing the draft before the acceptance is known (device-side acceptance, the draft KV planned for each of the 4 outcomes) was dropped before any code: the ~150 us gap was a tracer artifact. Under the CUPTI kernel tracer the host path is 241 us (94 without) and a step 13.95 ms (12.60 without, server timings); without the tracer a busy-wait of 50 / 100 us added after the verify sync costs only +25 / +80 us per step, so the host is ~20 us ahead of the GPU there and has no time to give back. Host-side ideas are judged by `~/work/lmxcap/stepms.py` (no tracer) and such a delay probe, not by traces.

Baseline fixed (2026-12-04, arch ef2974009, production 5445a70dc, exact; golden unchanged): CUDA graphs are cut every 8192 nodes instead of 2048 (12.58-12.60 -> 12.55-12.57 ms per verify step without a tracer, 18.68 -> 18.58 ms at 105k). Small-kernel fusion is closed. Where the verify step's time goes, by kernel family, same run (CUPTI, short context, per step), against the card's measured streaming read bandwidth of 938 GB/s (`~/work/gapbench/bw.cu`; bytes are the weights read once, experts counted as the 20.8 distinct ones of 4 tokens per pass):

| kernel | us/step | MB/step | GB/s | floor us | recoverable us |
|---|---|---|---|---|---|
| MoE NVFP4 gate_up (44 passes) | 3040 | 2729 | 898 | 2909 | 131 |
| MoE NVFP4 down | 1592 | 1364 | 857 | 1455 | 138 |
| dense q/rel/gate (stacked) | 818 | 767 | 937 | 818 | 0 |
| MoE Q8_0 (blocks 20-23, 4 passes) | 797 | 703 | 882 | 749 | 48 |
| flash attention (verify + draft, 51 calls) | 654 | - | - | - | latency-bound |
| target lm head | 530 | 492 | 928 | 525 | 6 |
| dense attn_output | 439 | 361 | 823 | 385 | 54 |
| dense k / v separately (loop passes) and draft k, v | 268 | 161 | 602 | 172 | 96 |
| draft ffn gate, up, down, lm head, q, out | ~450 | ~430 | ~830-920 | ~430 | ~70 |
| all other kernels (the per-pass chain) | 3344 | | | | dependency latency |

The weight-streaming kernels run at 82-100% of the achievable bandwidth; all of them together could return ~0.56 ms per step, no single one 1 ms. The NVFP4 MoE GEMV for <= 4 tokens runs one block per (token, slot) pair, so an expert chosen by several tokens is read once per pair; its 96% of DRAM bandwidth on the distinct bytes shows L2 serves the repeats. Sharing the weight loads explicitly (exact: same products and sums) was slower in every form: the first pair's block computing all pairs of its expert (gate_up 67.4 -> 72.0 us, down 35.8 -> 39.7), the same with 32 rows per block (75.0), the pairs of an expert as thread groups of one 1024-thread block (81.1 / 53.7); fewer busy blocks or idle thread groups (1.5 pairs per expert on average) cost more than the L2 traffic saved. Diff: `~/work/lmxcap/moe_weight_share_slower.diff`. A device tail launch between graph chunks costs ~570 us per boundary here (host launches: ~21 us); chunk size 8192 instead of 2048: -20 us short, +100 us at 105k.
| the bias by position for the verify (`by_pos`) at 105k | FA 7.76 against 6.22 ms per step | slower, output differs |
| one stream-k block per 2/4/8 iterations instead of one | short 12.44 -> 12.61-13.05 ms busy | each block pays the whole latency chain either way |
| `nbatch_fa` 128 for 16 columns | 106k microbenchmark 477 -> 591 us/call | slower, test-backend-ops crashed |
| L1 prefetch of the first tile's mask and index rows | FA 5.25 -> 5.28 ms per step | the gather waits on the table, not the rows |
| K/V, mask and index of the next attention into L2 with the dense prefetch | FA per call 13.3 us either way | not cold memory: the short-context call is latency-bound |
| CUDA graph chunk 1536 / 3072 / 4096 nodes | step period within +-60 us of 2048 | noise |

The short-context verify FA call is ~13 us (5-8 us for the draft's, without a bias); a standalone call with warm caches is 6.6 us with the bias and 5.1 without (`test-backend-ops perf`, Inkling-shaped cases). The dense L2 prefetch forks at the attention and slows it by ~1 us/call, but without it a step is ~0.9 ms longer. GPU busy time is not the metric for anything that touches a side stream: judge it by the step period.

### 2026-12-05 (the small kernels: upper bound, then rewrites)

Upper bound first, without a tracer (llama-bench pp4 at depth 1024, median of 60, GGML_ABL_FIXIDS: the experts fixed to 20 distinct ones so every arm does the same MoE work): the captured CUDA graphs edited after capture, every kernel of a category either swapped for an empty kernel (dependencies kept: the body's cost) or removed with its edges bridged (the body and its dispatch boundary). FA, MoE, the large GEMVs, top-k, the tile lists and the uploads stay real. Diff: `~/work/lmxcap/group_ablation_diag.diff`, runs `gablrun.sh`. Skipping ggml nodes before the fusion pass instead broke the fusions around them, so the rest ran unfused and "less work" came out 2.6 ms slower.

| category (of 12.49 ms per pp4) | body free | node gone | of which dispatch |
|---|---|---|---|
| norm / reduction | 0.12 | 0.19 | 0.07 |
| quantize / copy | 0.17 | 0.38 | 0.20 |
| elementwise / control | 1.46 | 1.73 | 0.28 |
| small GEMVs (router, bf16, Q8_0 <= 1024 rows) | 0.61 | 0.73 | 0.12 |
| norm + copy + elementwise | 1.86 | 2.37 | 0.51 |
| all of them | 2.56 | 3.18 | 0.63 |

Per committed token (2.50 tokens per step measured on the short prompts, not the 3.1 assumed before) no category reaches 1 ms; boundaries between small kernels, the most a persistent kernel could remove, are ~0.5-0.6 ms per step. The elementwise / control body (1.46 ms) is mostly four kernel families, rewritten above (Adopted, 17033d039 .. 6abae800b) with their arithmetic unchanged: together the untraced server step 12.58 -> 12.21 ms, 5.08 -> 4.86 ms per committed token, GPU busy at 105k 17.1 -> 16.3 ms per step. What did not pay on the way:

| what | measured | why dropped |
|---|---|---|
| gated control down projection with the 4 tokens of a block sharing the weight row | 3 controls 7.4 -> 9.0 us, 1 control 3.6 -> 3.65 | 192 blocks instead of 768: less latency hidden than L2 traffic saved |
| gated control mix over token groups with the norm rows finished one after another by the last block | 1 control + norm 7.3 -> 11.6 us | one block wrote the 4 rows serially; the side-by-side reduction and float4 writes fixed it |

Long context, same round. At 105k a verify step is ~5.5 ms longer than at 1k: the 9 full-attention calls read 431 MB of F16 K/V each at ~94% of the streaming rate (491 us against a 459 us floor; occupancy 1/3/4 instead of 2: within 4 us standalone, and the stream-k grid follows the occupancy, so not exact), the rest was host time filling the 105k-column inputs (fixed in 59af2b3b9) and graph rebuilds (032ef942f). A rebuild of the 10.4k-node verify graph costs ~9 ms of host time: build 1.1, scheduler split passes 0.6, CUDA graph_optimize 1.1, buffer allocation 1.6, the CUDA property check 0.9, capture 2.3, update and launch 0.8; a request pays it on its first decode step (~20 ms with the draft's graphs) and at every new n_kv. Diagnostic timers: `~/work/lmxcap/host_timing_diag.diff`, `rebuild_timing_diag.diff`. Measured, not built: k and v GEMVs of a loop layer as one launch (~22 pairs, ~70 us per step) and the DSpark Markov step fused (~30 us per step; the rest of it is reading w1/w2).

032ef942f was reverted (arch 5b95d3abe, production 4c66245ae): a re-sent 105k prompt with a partly reused cache gave a different greedy output, which fails the exact rule whatever the KLD. Production stays at 59af2b3b9's tree (49b730388), checked identical to 15f931f4e on the goldens, 105k cold and four re-sends.

Then, judged only by identical outputs (goldens, 105k cold, re-sends with a partly reused cache) and the untraced server (short: 3 alternating pairs, 9 prompts each; 105k: the same prompt re-sent 5 times), each on its own branch:

| what | outputs | measured | result |
|---|---|---|---|
| coarse n_kv padding with the FA split by the unpadded length: a verify of <= 16 tokens pads the full-attention n_kv to 2048, the stream-k length comes from the end of the last visible block (op param 7) (branch exp/kvpad-logical, 27a36e09e) | identical, 105k and 71k, cold and re-sent | 105k 17.71 -> 17.79 ms | not adopted: the n_kv rebuild (one per 256 tokens) goes, but each request still builds its 4-token graph twice (10386 and 10387 nodes) and a 2-token one |
| router GEMV and stream-k fixup with their loads issued up front (exp/small-kernels, 358882554) | identical, launch counts unchanged | per launch 3.78 -> 3.21 / 1.97 -> 1.79 us; server short 11.984 -> 11.976 ms, 105k 17.76 -> 17.81 | not adopted: below the spread (~0.05 ms) |
| the control down projection with the same treatment | identical | 5.76 -> 6.45 us per launch | slower |
| NVFP4 MoE GEMV for <= 16 tokens: 32 rows per block, unroll 8, unroll 2 (arithmetic unchanged; 128 rows per block coincided with a WSL restart and was dropped) | identical | short ms/step, 3 rounds, baseline 12.023 (11.979-12.082 over 9 runs): 32 rows 12.105, unroll 8 12.000 (ms/token 4.834 vs 4.823), unroll 2 12.078 | not adopted: unroll 8 is within the spread, the others slower |

Layers sorted again (2026-12-05, common c20a190b3, arch/inkling2 25ea3ae3f, forced; production fad9d2916, same tree as arch): the decode mask fill (59af2b3b9) is generic code and moved to common (4f29fe466), checked against upstream on LFM2-1.2B, Llama-3.2-1B, Qwen3-1.7B Q8_0 and Qwen3-0.6B BF16 (KLD 0 at ub 512 and 1, greedy bytes identical with and without backend sampling, a speculative pair identical); the DSpark markov_w1 placement (a model-specific line of src/llama-arch.cpp that common carried since 6ef7fe892) moved to arch, next to the mask_embd one; two DSpark switches in the upstream DSpark decoder got `layer-check: allow`, and `scripts/check-common-layer.sh` passes on common again.

Adopted (common ce94446a6, production f1ee40935): no scheduler reserve when a slot gets back a sampler chain the buffers were reserved with. The server removes the backend sampler after each request and sets an equal one for the next, and both reserved: every request rebuilt the scheduler and reserved three graphs before its prompt. A first version (exp/request-start 709d8ac9c) kept the last chain set, so a chain set and removed before any reserve could skip it with buffers never sized for the sampler; the first 105k request of a server then gave a different greedy output twice in ~10 runs. sched_reserve() now records the chains present, and only those skip. Identical outputs in 10 fresh-server runs, 88 streamed chats of a process ABBA, and the four common models with and without backend sampling; per warm request reserves 1 -> 0 (prompt rebuild 1, verify rebuilds 3, target captures 4, unchanged); client TTFT of a ~200-token prompt (40 warm each) p50 98.9 -> 83.2 ms, p95 103.7 -> 85.6 ms; generation unchanged (ms/step 12.0).

The rare different outputs (e24ca80d, 70ba4c54 at 105k; another at 71k) that sank the first sampler change and an incremental input fill came from the test, not the code: each followed another full-VRAM server by seconds, before the driver had given its memory back (once the 4090 showed 23350 MiB against the 22993 MiB budget, and WSL hung). The same alternative outputs recur across builds, so the card takes another path under memory pressure. With each server started only once ~22.9 GB are free again, 24 fresh-server 105k runs (baseline, production, the incremental fill, the fill with GGML_SCHED_INPUT_VERIFY) all gave 0800141e. The incremental fill (exp/incr-fill: columns that cannot change are not rewritten) is exact but did not move the 105k step (17.66 -> 17.69 ms) and is not adopted. Production restarted after a crash in 5 s (RestartSec), too soon for this card; llama-server.service now waits 60 s (PR #36).

Also tried and dropped in this round: launching batch (prompt) graphs directly instead of capturing them (exp/prompt-direct; an illegal memory access in the prompt, the uncaptured path is not exercised on this setup), and rebuilding the first verify graph ahead of time (it needs a second scheduler and compute buffer; 22.73 of 22.99 GB are in use).

TTFT of that prompt (production before this change, median): client 102 ms = server prompt_ms 78 + 24 (the first verify step and its rebuild); HTTP, template and tokenizing ~3 ms.

A WSL hang during this round (the production link at 01:30, then a test server holding 23 GB with the VM idle) needed an OS restart and left a 0-byte `llama-server` and unsynced objects in `build-install`: after any hang delete what the build wrote around it and relink before testing.

### 2026-12-06..07 (write-up v2: re-measured, and two faults of common)

One session, default clocks, every server started with ~22.9 GB free (`~/work/v2/`). llama-bench pp2048 at the best fitting ubatch / pp4 at depth 1024 / section-9 generation (one coding prompt, 200 tokens, full DSpark draft, 32k context, acceptance 120 of ~236 everywhere):

| build | ub | pp2048 | pp4 | generation |
|---|---|---|---|---|
| upstream 36d818e16 | 512 | 1964-2106 | 151-154 | 65-78 |
| upstream 2ed8d0971 (2026-12-06) | 2048 | 4002-4603 (ub 512: 3100-3426) | 247-249 | 113-121 |
| common 4599b8442 | 512 | 2624-2631 | 170-171 | 81-96 |
| v1 arch 4daa09cf8 | 2048 | 11781-11826 | 291-292 | 140-144 |
| v2 arch (production tree) | 2048 | 11759-11798 | 346-347 | 168-173 |

Production configurations, ABBA (v1 with its own options: atomic MoE sum, full-vocabulary draft): ms per verify step 16.1-16.9 vs 11.8-12.2; generation lmx 164-185 vs 223-243, hash 129-133 vs 172-174, prime 164-176 vs 223-225 (v1's acceptance varies between runs of the same request, v2's does not); prefill 2k/8k/45k/120k 8.5k/10.0k/10.0k/8.3k vs 8.5-8.7k/9.2-9.9k/9.5k/8.0k; VRAM 24072 vs 23364 MiB. CUPTI, 4-token graph at depth 1024: 12.89 -> 9.58 ms wall, kernels 11.42 -> 9.36 ms, gaps 1.48 -> 0.23 ms, main-stream kernels 1746 -> 1389.

On common alone the DSpark draft accepted 87/335 against upstream's 120/237: the device context-state rows (baa3be0ac) were turned on by common's speculative code, but read only by the arch DSpark graph, so the draft ran on a zero state. common e53053d65 moves the read into common's dspark.cpp: 119/240, same as `LLAMA_DSPARK_HOST_STATE`. The remaining gap was the greedy text itself (common 908702ae, upstream 6ccab4a3, no draft): bisected to the kernel commit 535fa306d; graph, tensor offsets and fusion decisions identical to upstream (diagnostic logs); switching candidates off found the short-K F32 product (`mul_mat_f32_short_k` instead of cuBLAS) and the biased-sum normalization of the top-k MoE fusion. common 4599b8442: these and the skinny product run only on nodes with `GGML_TENSOR_FLAG_ANY_ORDER`, set on a whole graph by `llama_model::graph_any_order()`; common now gives 6ccab4a3 and, with the draft, 491dfd14 at 120/237, with and without `-lm none`. arch fe51756ff opts Inkling 2 and its DSpark draft in: goldens and the 105k test (cold and three re-sends, 0800141e) unchanged. The four check models are dense and never reached these kernels; Inkling's upstream graph is a check model from now on.

A Codex review of the v2 draft (2026-12-07) found arch/inkling2 changing generic files: the indexed-bias flash attention work (76204b591, b65ab24b9, 4f30e6ad9, 220d50bbd, cf87e67ba), the FA kernel routing fix with its perf cases (931c89ef1) and the CUDA graph chunk size (f3332c4e4). They moved to common unchanged (each is reached only by a graph that passes an indexed bias, or is exact); common fd2bee8da makes `scripts/check-common-layer.sh <upstream> common arch/<name>` fail on an arch change outside `src/models/`, `ggml-cuda/arch/<name>/`, FORK.md and `src/llama-arch.cpp`. arch/inkling2 rebuilt on it with the same tree.

Checking the moved code with test-backend-ops found an older fault of common: 6-14 of 4430 FLASH_ATTN_EXT cases failed (bf16 K/V views, error ~0.73) with CUDA graphs, none with GGML_CUDA_DISABLE_GRAPHS or on upstream, and none when the bf16 cases ran alone. Neither the mask tile list, the GQA bias nor the chunk size mattered, and 4599b8442 (before the move) failed the same way. `ggml_cuda_graph_update_required()` compared each source's address, ne and nb but not its type, so a bf16 case after an f16 case of the same shape at the same addresses replayed the f16 kernels; upstream replays a graph only after a repeated call, common captures every graph (535fa306d). common b33a18f81 compares the source types: FLASH_ATTN_EXT 4430/4430 in three runs, all 21095 backend tests pass; the four dense models (KLD 0, greedy md5) and Inkling's upstream graph (6ccab4a3; 491dfd14 at 120/237) still match upstream; arch e18d8be66 keeps the goldens and the 105k test (0800141e cold and three re-sends). Tag inkling2-paper-v2 now points at e18d8be66.

The 105k test sent cold to a fresh server gave 70ba4c54 instead of 0800141e about one time in ten (2026-12-07..08, `~/work/v2/fp*`; with `-bs` only by timing, not by the flag itself). The first difference is the third row of the second verify after the prompt: same draft, same history, a different correction token. Graph fingerprints, the uploads (checked against host snapshots) and the target's KV and recurrent state after the prompt and after verifies 1-2 were identical across runs; what moved the rate were timing changes: no xfer batching gave 70ba4c54 40/40, synchronous uploads 0/60, a 3 s sleep or a state hash before the first verify 0800141e. The cause is the checkpoint taken 1024 tokens before the end of the prompt: its background copy pins the cells it reads, and `find_slot` skipped a pinned sliding-window cell it would otherwise reuse, so whether the copy had ended decided which cells the next tokens took, and with the cell order the order the attention sums in. common c1ff56177 (rewritten as c2d0e369f, see below): `find_slot` fails on such a cell, `decode` waits for the background copies (also of the context whose cells it shares) and retries, so tokens land where they land without a copy in flight. A new case of `test-state-lifetime` (copy held at the hook, 4000 + 3072 tokens, ubatch 2048 so the ring has free cells) gives different logits without the change and identical ones with it, three runs each. arch/inkling2 rebased on it and production `inkling-v3` given the same change (both rewritten later, final hashes below). Both keep the goldens and the 105k test (cold and three re-sends), and give 0800141e on 20 of 20 cold runs; common still matches upstream (four dense models KLD 0 and greedy md5, Inkling's upstream graph 6ccab4a3 and 491dfd14 at 120/237, FLASH_ATTN_EXT 4430/4430). Server prefill f1ee40935 vs that production build, ABBA: 2k 8368-8704 vs 8375-8433, 8k 9903-9977 vs 9869-9927, 45k 9613-9650 vs 9615-9630, 120k 7984-8013 vs 7997-8001 tok/s.

Prefill against v1 (2026-12-08, server prefill, production preset, a fresh server per arm, ABBA). v1 4daa09cf8 2k/8k/45k/120k 8325-8472/9499-9848/9996-10067/8308-8312 tok/s, the production and arch builds of that day the same as each other (45k 9573-9668, 120k 7958-8024). On that arch build: `--arch-option inkling2.moe_sum_any_order=1` 45k 9919-9957 / 120k 8200 (+3.5% / +2.8%), `GGML_CUDA_GRAPH_CHUNK_SIZE=512` 9700-9705 / 8026-8037, both 10025-10039 / 8261-8267, which is v1. The atomic sum is not reproducible, so that part stays. The chunks: a prefill graph changes every ubatch and is captured and launched once, and in 8192-node chunks the GPU waits while most of it is captured; plain 512-node chunks cost short-context decode ~0.1 ms per step (a decode graph captured again before a replay was then replayed in short chunks). common 23a895aa5 (now fa6ef31fc): a graph captured again before its last capture was ever replayed goes out in 512-node chunks (`GGML_CUDA_GRAPH_CHUNK_SIZE_RECAPTURED`), and is captured again in long ones once it would be replayed. ABBA against it: 8k 9816-9936 -> 10050-10104, 45k 9570-9609 -> 9691-9709, 120k 7961-7993 -> 8030-8039; generation 11.75-12.14 ms per step both; KLD and goldens identical, 105k 0800141e 10 of 10 cold; common still matches upstream. arch rebased, production `inkling-v3` the same change (final hashes below).

Reviews of the fix (Codex, 2026-12-08) and what came of them. (1) Time to first token at 8k had risen ~20 ms: the first verify after an 8k-or-longer prompt waited 35-60 ms for the checkpoint copy (counted in a diag build), as the copy pinned sliding-window cells the verify reused. The sliding-window cells of a save are now copied on the device when it is made (`state_stage`), so they are never pinned; the staging buffer is 164 MiB on Inkling, kept to one such buffer (a save that finds it busy waits for the copy that reads it; a test leaves two on the old slot selection). (2) The wait for another context's copies used a registry of raw context pointers, a use-after-free and data race across threads: the pins are now atomics owned by the KV cache, released by the copy's own thread, and `find_slot` waits on the cache's condition variable; test-kv-cache waits across threads (another cell on the old search) and is clean under ThreadSanitizer. (3) A test hook makes device staging fail: the save reads at once and gives the bytes of a synchronous one. (4) Trailers: `Assisted-by` per AGENTS.md. (5) With every staging slot busy, a small save waited for the copy on the large slot, and any save could wait for a copy that holds no slot; it now takes the slot of the oldest copy on a small one (a test fails on the old selection), and with no slot to free reads at once. Final: common c2d0e369f (cell wait), fa6ef31fc (graph chunks), 99f5346fa (device copy of the window); arch df8a9a6b6; production `inkling-v3` 43d923c02, 57660dc57, 5081c2ba4; goldens, 105k and 3 + 3 cold runs checked again on these. On the final builds: goldens and 105k (cold and three re-sends) unchanged, 105k cold 13 of 13 0800141e (old production 3 of 3 70ba4c54 in the same session), common matches upstream. Against f1ee40935, three pairs: VRAM 23364 -> 23534 MiB; time to first token 2k medians 354-362 -> 346-351 ms, 8k 1108-1114 -> 1092-1099 ms; server prefill 8k 9828-9909 -> 9947-9979, 45k 9551-9610 -> 9668-9674, 120k 7944-7977 -> 8022-8027, 2k 8302-8329 -> 7717-7847 (prefill.py sends each measured prompt right after its warm-up, so it waits for the warm-up's copy; with generation between requests, as in the time-to-first-token runs, it does not).

Dropped: the weighted slot sum in the down GEMM (the block that writes a token's last slot row sums the rows in slot order, the reduction kernel's arithmetic; bit-identical). The first version made every tiled-GEMM instance ~6% slower in server prefill (a runtime mode kept the tail's registers in all of them), so its kernel-time comparisons were against a slowed base; as a template parameter on the down GEMM only, prefill 45k 9522-9533 against 9582-9625 without it. A fixed-point (int64, 2^-32) atomic sum was no faster than that in kernel time and changes the numerics. Patches: `~/work/v2/slotsum-wip-b07d7ee7e.patch`, `~/work/v2/ordtail-chunk-v1.patch`.

ul9c: WSL hung four more times on 2026-12-07 during CUDA builds at -j 4 and -j 2 (three of them with nothing on the GPU), with the firmware CPU-limit events (Kernel-Processor-Power 37) rising from 16-32 a day to 80 and the ACPI zone at 83-92 C under load. With `processors=8` in `.wslconfig` and builds at -j 1 to -j 2 the later builds went through; one -j 2 build still hung after several minutes at 92 C.

### 2026-12-09 (trial rebase onto upstream de96f03cd: the verify attention on upstream's tile kernel)

On the trial port (arch ee9e03e70), the indexed bias of a verify sent to upstream's tile kernel (bias in F32) instead of the fork's mma kernel (mask + bias rounded to F16), switched in one build, same session. Verify step hash 11.76-11.85 -> 11.68-11.71 ms, prime 12.03-12.06 -> 11.82-11.84 ms, 105k step 17.3-17.6 -> 17.0-17.2 ms; KLD at ubatch 4 (cpu32) 0.002939 -> 0.002951 (+-0.00008), top-1 97.733% both; two golden runs alike, 105k cold 20 of 20 the same. - Established: the tile path is faster, but it is dropped because it breaks the goldens and the agreement of cold and re-sent runs. The three short goldens all change (lmx 93944df598d3, hash 5e83739e10a4, prime 306b4a6e7a48; lmx acceptance 336/525 -> 343/498, so the tok/s figures compare different work), and at 105k the cold run (0800141e) and the re-sends (edc14ce2) no longer agree.
- Inferred: the byte differences come from the arithmetic: the mma kernel computes KQ on tensor cores, rounds mask + bias to F16 once and sums the K/V blocks in its own order; the tile kernel uses FMA on the CUDA cores, adds the bias in F32 and sums in another order. Matching all of it would make the tile kernel the mma kernel.
- Not checked: whether the cold / re-send difference comes from the re-send taking another flash attention path (the tail of a restored prompt as a verify-sized batch on the tile kernel, the cold prompt on the positional mma kernel).
- Reopen only if a recoverable gain of the order of 1 ms per token is shown, or there is evidence that the current mma kernel can be made much shorter while keeping its arithmetic order. The optimistic bound here is 0.1-0.2 ms per verify step and ~0.3 ms at 105k.

Patch: `~/work/v2/fa-bias-tile-experiment.patch`.

### 2026-12-03 (the pass chains and the draft)

| what | measured | why dropped |
|---|---|---|
| expert prefetch into L2 for the next pass: router of the next pass on this pass's router input (79% of the 4-token union by raw top-8; not the routing with bias), experts of the previous step, at the attention or after the MoE | MoE 45.7 -> 38-41 us per call, the 4-token graph 10.44 -> 10.5-11.9 ms in every variant | the local gain is taken back by cache capacity, DRAM queue and SM contention with the dense prefetch (not settled which). The first variant also turned the dense prefetch off (its own loss, 0.80 ms ABBA). Diff: `~/work/arch/expert_prefetch_nogain.diff` |
| control down + mix + norm as one kernel with grid barriers | 35 us against 16.3 us for the two kernels | a barrier costs 2-5 us, a phase is latency-bound. Diff: `~/work/arch/control_fused_barrier_slower.diff` |
| conv + depth mix per token in one kernel (no crossing of the MoE -> conv boundary) | 4.8 us against 5.7, the graph 10441 -> 10488 us; PPL ub 2048 changed | a token per block leaves the conv on 4 SMs. Diff: `~/work/arch/conv_depth_mix_fused_slower.diff` |
| flash attention bias by position from 2 tokens (now > 16) | graph 11227 -> 11497 us | an extra kernel and a slower FA |
| prompt-lookup extension of the drafts (replay of 168 steps of the LMX prompt) | +1.8% at best, +2.2% only when the lookup agrees with the three drafted tokens | an extra row costs ~1.25 ms (MoE union); kept for later |
| spin-waiting host sync (cudaDeviceScheduleSpin) | idle per step 0.91 / 0.94 / 1.63 ms for auto / spin / block | auto already spins |

Small kernel fusions on the pass chain stop here: the chains that hold a row reduction need either one block per token
(too few SMs at 4 tokens) or grid-wide barriers (2-5 us each), and a kernel boundary costs ~1 us.

### 2026-12-02 (VRAM)

| what | measured | why dropped |
|---|---|---|
| bias-table sub in place / ops in place around the table | prefill slower (fusions stopped matching); with the matcher fixed the buffer did not shrink | the peak is the F32 projection and fragmentation, not the sub |
| table chunks written into a leaf (or REPEAT) through unchained CPY views | compute buffer 5.2-5.5 GB | a leaf is never freed, and a CPY view without a consumer keeps its source alive; fixed in bbcb9db86 by chaining the views |
| context 98304 | | the context is not to be cut |

### 2026-12-01 (adaptive drafting)

| what | measured | why dropped |
|---|---|---|
| pause drafting while it decodes fewer tokens per second than plain steps (`--spec-adaptive`, per slot; v1: 8-step moving averages, judged every step) | ABBA, ms/token: sampled long-form 11.09 -> 10.02 (+11%), but sampled hash 9.13 -> 9.85 and greedy story 8.15 -> 9.05, prime 5.88 -> 6.39 (-4..-11%) | it paused on short dips and on the graph rebuild at each switch, while drafting was winning. Patch: `~/work/adraft/gate_v1_rejected.diff` |
| v2: judged on totals of 32-step windows, switch steps left out, 5% margin | every prompt within noise (-3.7..+3.3%); it never paused | the upside is small: with the draft model loaded a plain step still injects into the draft (10.0 ms vs 9.36 ms without a draft model), and the greedy draft beats plain decoding even on long-form text (119-132 vs 107 tok/s); only sampled long-form (87-101) loses, by ~5%. Patch: `~/work/adraft/gate_v2_rejected.diff` |

### 2026-11-27..28 (prefill kernels)

| what | measured | why dropped |
|---|---|---|
| low-rank bias inside FA | 255 registers, spills | register pressure |
| register-direct NVFP4 A operand in the MoE GEMM | +58% instructions | slower |
| 16-warp and 8-warp x2 MoE GEMM | barrier stalls / spills at the 128-register cap | the 64x64 warp tile (128 F32 acc + 32 F16 partials) leaves no headroom |
| 64k F16 accumulation chains | spills | |
| 3-stage swizzled ring | 255 registers, 11.7M local loads | |
| weight decode before / between the MMAs | +16% / +1% | slower |
| MMQ q8_0 J=64 or occupancy 2 | +21-25% | slower |
| FA GQA packing ncols1 16 x ncols2 4 | +34%, L2 +26% | Q tiles of 16 read the 1040-key window 4x as often |
| batching FA bias-table gathers | pp8192 9515 -> 9150 | KLD same, likely register pressure |
| two-pass argmax | 0 gain | ncu had overstated it |
| MMQ q8 sharing in prefill | 20 hits, 0.27% | unmeasurable, costs 16 MB |
| controller down + mix merge (prefill) | would re-read 170 MB | not worth it |
| graph reorder variant B | T=1 KLD moved | only variant A kept |

## Generation: where the time goes

LocalMaxxing (2026-12-01, production 4daa09cf8 with its options): the canonical reasoning-v1 prompt runs at 200.8 tok/s (77% of draft tokens accepted; submitted, run cmx3m3ww100b2p701368bce46). Its decode matrix (a long-form "history of mathematics" article, EOS ignored, 8192 tokens, the server's default temperature 0.8) ran at 70 / 63 / 58 tok/s at depth 0 / 8k / 32k, with the server-side rate the same. Not reproduced outside its client: the same request runs at 87-101 tok/s (stream, temperature 0.8) and 114-132 tok/s (temperature 0), with nvidia-smi polled every 0.5 s as the bench does, through the production router with both GPUs visible, and after a 37k-token scout request alike. The client itself (Python TUI, sampling loops) on this 1-thread server is the remaining suspect, unmeasured.

A 4-token verify (n_max 3) is ~13.65 ms of GPU time; a whole step ~17.5 ms (draft 2.25 ms, host gaps ~2.4 ms).

- MoE 5.9 ms (left-out measurement); the expert GEMV alone 4.1 ms at 764-837 GB/s, close to the ~900 GB/s the card sustains.
- controller 1.05 ms: 89 calls of two ~6 us kernels, latency-bound.
- dense q8_0 GEMV ~1.7 ms at ~700 GB/s.
- the rest ~5 ms: about 24 kernels per layer pass of a few us each.

Host side of a step (2026-11-30, timers in the sampler and every context sync): reading the draft tokens and building the batches take a few us. The GPU idles ~0.7 ms after the injection and ~0.63 ms after the draft. A graph starts 0.35-0.46 ms after its launch call returns whenever the queue has run empty (WSL2; hardware-accelerated GPU scheduling is already on, dxdiag), so a gap closes only when the next graph is submitted before the queue drains. Submitting the verify early (7995b0f2d) showed the rest: small copies queued after a graph delay whatever waits for it, ~30 us each; the draft's per-row output copies were most of the remaining draft -> verify gap.

The next step is less serial work per layer pass, not faster large kernels. Fewer launches alone did not pay (2026-12-01): a launch inside the graph costs ~0.5 us, and folding a kernel into a neighbour's single-block tail moves its time there; what paid was spreading single-block work (the depth mix) and fewer passes inside a kernel. Plain decode reads ~4.0 GB per token, ~4 ms at the card's bandwidth against 8.6 ms: experts 1.85 GB (NVFP4 in layers 0-19, 36 MB a pass; Q8_0 in 20-23, 68 MB), the Q8_0 attention projections 1.37 GB (28.5 MB a pass, 48 passes), the Q8_0 lm head 0.49 GB, the F32 controls 0.23 GB.

## Measuring on this machine

- Real kernel durations, also inside CUDA graphs: a CUPTI activity injection (`~/work/arch/ktrace.cpp`, `CUDA_INJECTION64_PATH=libktrace.so`), with `~/work/arch/effreport.py` (GB/s per weight kind) and `passdec.py` (time per layer pass by kernel). nsys records nothing here; CUPTI 13 from the toolkit does.
- Streams and graph branches do run concurrently (globaltimer stamps in both kernels overlap), but on the eGPU a second stream's kernel starts 25-34 us late, a graph branch 9-13 us late (5-9 us on the laptop GPU).
- Lower bound of one decode token: 4.0 GB from DRAM at 930 GB/s, 4.3 ms. A layer pass is ~158 us against ~71 us: MoE 45.5 us (39 at peak), dense GEMVs 22.6, ~28 small kernels 79.5, gaps 11 (traced). With k tokens per weight read the experts of a pass are 8.0 / 12.6 / 19.4 / 29.0 for k = 1 / 2 / 4 / 8 (measured), 4.3 / 5.5 / 7.1 / 9.5 ms per step.

- GPU clocks: idle, the 4090 drops to P8 (SM 210 MHz, memory 405 MHz) and a request that comes 2 s or more after the last one runs before the clocks are back: 2k prefill 4.1-5.9k against 7.7-9.1k back to back. Back-to-back benchmarks never saw it. Locked on the Windows host (admin PowerShell; reset with -rgc / -rmc, lost on reboot): `nvidia-smi -i GPU-848cdd43-17a2-335a-81c4-c2b26738055e -lgc 2235,3105` and `-lmc 10501,10501`; then 2k after 2-10 s idle 7.9-8.8k. Idle draw at P0 56 W.

- Greedy output differs from run to run on this server, so the acceptance and the tok/s of a run move together (±3%). Compare ms per verify step instead: per prompt 320 tokens / tok/s / (draft_n / 3), `~/work/inkling-tune/stepms.py`; its spread is ~0.3%.
- Compare builds with ABBA in one session: run-to-run and session-to-session variance is ~5%, and single mz runs have reversed conclusions twice. The first request after a server start is cold; drop it.
- Check before every test: the build exited 0 with no `error:` line, the binary is the intended one (path, mtime, `--version` commit), and in an A/B the changed library differs between arms (md5). A failed build once left an old binary under test.
- Set `PATH=/usr/local/cuda/bin:/usr/bin:/bin` for every cmake call; the linuxbrew toolchain breaks nvcc and links.
- Copied `bin/` directories need `LD_LIBRARY_PATH`; the RUNPATH points at the build tree.
- GPU idle between graphs: record CUDA events around every graph compute with host timestamps (env-gated). This found the 11-24 ms gaps that host timers did not show.
- nsys does not record kernel activity here (WSL2, driver 13.3 newer than the profiler's CUPTI; graph node tracing fails). ncu works but times each kernel in isolation, with a ~6.5 us floor; read it for large kernels and bandwidth (`dram__bytes_read.sum`), not for small ones. Restrict ncu runs with `--kernel-name`; metric runs over 1400 kernels hit a 50-minute timeout.
- Event-per-node timing without CUDA graphs is unreliable on WSL2: the driver submits in batches and small ops show 70-110 us spikes.
- In-graph cost of one kernel family: launch each of its kernels twice (env-gated, `~/work/adraft/dup_patch.py`) and compare tg128 medians; the repeat finds its weights in L2, so bandwidth-bound kernels come out low.
- Compare small decode changes by the median of per-rep samples (`llama-bench -o jsonl`, `samples_ts`), arms alternating (`~/work/adraft/abmed.sh`): single reps collapse to ~40 tok/s now and then, which wrecks a mean; two A/Bs of 30 still differ by ~0.8%.
- In-graph cost of a subsystem: leave it out of the graph (env-gated in the model) and compare pp4 at depth 1024.
- `pgrep -f` / `pkill -f` from an ssh command line match that command line; kill by PID.
