# Tuning a Hybrid MoE Model on a Single eGPU: Inkling 2 Mini in llama.cpp

2026-12-01 · Shoji NOGUCHI

DOI: [10.5281/zenodo.24693931](https://doi.org/10.5281/zenodo.24693931)

## Abstract

On one RTX 4090 behind an eGPU link, a tuned llama.cpp fork serves Inkling 2 Mini at 12.4k tok/s prefill (llama-bench, pp2048; 11.9k when prefill must be bitwise reproducible) and about 160-170 tok/s generation with a DSpark speculative draft. Upstream llama.cpp supports the model; at its best fitting setting (ubatch 512) it reaches 2.2k tok/s prefill and 85 tok/s generation with the same draft. At the fork's ubatch of 2048, upstream needs 31.4 GB of the 24.5 GB card, the driver pages device memory, and generation drops to 5 tok/s. The model mixes recurrent state, sliding-window and full attention with a relative-position bias, and MoE experts.

Three findings carry the paper. First, generation time is spread over many small, latency-bound kernels: the large GEMVs already reach 78-93% of sustained bandwidth, about 5 ms of a 13.65 ms verify sits in kernels of a few microseconds each, and removing launches alone did not shorten it. A verify row costs about 1 ms, which bounds what any draft-length policy can gain. Second, on this link prefill is held back by host-device traffic and synchronization as much as by kernels: removing waits for checkpoint copies, staging buffers and graph gaps moved server prefill from 5.2-8.6k to 8.5-10.9k tok/s across 2k-120k prompts. Third, memory decides what can run: the fork's graph changes cut the compute buffer at ubatch 2048 from 13.5 GB to 0.8 GB, which is what lets the large ubatch fit at all.

The generic layer alone is 20-25% faster than upstream; the model-specific layer adds 4.7x prefill and 1.5-1.6x generation. The fork is split into a common layer and one branch per architecture, meeting at a few contact points: a generated fusion table, architecture options, model hooks, and graph opt-ins for inputs and numerical shortcuts. An external review of the split found races in the background state copies and model-specific numerics in the common layer; after the fixes, tested deterministically, the common layer reproduces upstream byte for byte on four other models.

Changes were judged by in-session A/B comparisons, mostly ABBA, and by a KL-divergence check against a CPU reference wherever the numerics could change.

## 1 Introduction

This hybrid model is hard to serve fast on one consumer GPU because its cost is spread over many small operations, not a few large ones. Inkling 2 Mini combines a recurrent controller, short convolutions, depth mixes across layers, sliding-window attention, full attention with a learned relative-position bias, and MoE experts. Each token touches all of these, so a decode step is a long chain of kernels of a few microseconds each.

The deployment adds two constraints. The GPU sits behind an eGPU link under WSL2, so every host-device copy and every synchronization is expensive. And the model nearly fills the card: in production nvidia-smi shows 23,896 of 24,564 MiB in use at start, and past about 24,100 MiB the driver pages device memory instead of failing an allocation.

This paper reports what made the model fast in that setting, what did not, and how the resulting changes were split so that the next model can reuse the generic half.

## 2 System and workload

| Item | Setting |
| --- | --- |
| GPU | RTX 4090 24 GB (sm_89) on an eGPU link, driver 610.47 |
| Host | Windows with WSL2; GPU clocks locked from the Windows side from 2026-11-30 on (SM 2235-3105 MHz, memory 10501 MHz), default clocks before |
| Target model | Inkling 2 Mini, UD-Q4_K_XL, 16.4 GiB |
| Draft model | DSpark draft, Q8_0: 3 layers plus the target's 201k-entry LM head |
| Server | llama-server, context 131072, one slot, ubatch 2048, draft n_max 3, token embeddings in pinned host memory |
| Baseline | upstream llama.cpp 36d818e16 |

The workload is a chat server: long prompts (2k to 120k tokens) and multi-turn conversations that append a short reply each turn. Server prefill numbers are measured on 2k, 8k, 45k and 120k prompts. Generation uses six fixed prompts.

## 3 Method

A change was kept only if an in-session comparison showed a gain, or a memory saving that something else needed, and the output stayed correct. Single runs reversed a conclusion twice; run-to-run and session-to-session variance is about 5%.

- **Throughput.** Builds alternate A, B, B, A in one session; the first request after a server start is dropped as cold.
- **Generation.** Greedy output varies between runs, which moves acceptance and tok/s together by about 3%. The comparison metric is milliseconds per verify step, whose spread is about 0.3%.
- **Correctness.** Mean KL divergence against a CPU reference over 8 wikitext chunks. The 4-token ubatch path is deterministic, so its KLD must match to the last digit. The 512-token path varies from run to run (0.00213-0.00228) and is read as a range.
- **Memory.** Any change that adds more than about 100 MB is run with a 120k prompt before it is kept, and VRAM is watched through whole multi-prompt runs.
- **Attribution.** A subsystem's in-graph cost is measured by leaving it out of the graph and comparing a 4-token step at depth 1024. GPU idle time is found with CUDA events around every graph, because nsys cannot record kernels under this WSL2 driver.
- **Build hygiene.** Before each test: the build exited 0, the binary is the intended commit, and the changed library differs between arms.

## 4 Results

Server prefill rose 19-88% across prompt lengths over 2026-11-29 and 2026-11-30, on top of earlier kernel work that had already lifted it well above upstream speed. llama-bench pp2048 went from 2,227 tok/s for upstream at its best ubatch (512; 1,966 at 2048) to 13,095 tok/s on the production tree (12,609-13,282 over the ABBA runs; this tree summed the MoE slots in atomic order, see section 8).

Server prefill rose at every prompt length, most at 2k (tok/s, DSpark draft, ubatch 2048, 131072 context; a chart in the online version):

| Prompt | Start of 2026-11-29 | Production 0b68a2797 | Change |
| --- | --- | --- | --- |
| 2k | 5,200 | 9,773 | +88% |
| 8k | 7,500 | 10,934 | +46% |
| 45k | 8,600 | 10,478 | +22% |
| 120k | 7,200 | 8,548 | +19% |

The gain shrinks with length as attention at depth takes a larger share of each ubatch: each 1k tokens of depth adds 1.27 ms to a 2048-token ubatch (177 ms at depth 8k, 304 ms at 112k), about 158 TFLOPS on the 8 full-attention layers. Short prompts were held back by host-device waits and checkpoint copies, which the changes in section 6 removed.

Generation went from about 148 tok/s (six-prompt mean at the start of 2026-11-29) to 159-174 tok/s in later checks. Because tok/s moves with draft acceptance, the measure that decided changes was milliseconds per verify step: 17.39 before 7995b0f2d, 15.77 after 20ded7b6a.

## 5 Where the time goes

A generation step is about 17.5 ms: a 4-token verify of about 13.65 ms GPU time, a 2.25 ms draft, and about 2.4 ms of gaps. Leave-out runs (for MoE, controller and depth mixes) and kernel profiles (for the rest) split the 13.65 ms as follows; the parts overlap slightly, so they sum to a little more.

| Part of the verify | Time | What bounds it |
| --- | --- | --- |
| MoE experts | 5.9 ms | bandwidth: the expert GEMV runs at 764-837 GB/s of about 900 GB/s sustained |
| Dense q8_0 GEMV | about 1.7 ms | bandwidth, at about 700 GB/s |
| Controller | 1.05 ms | latency: 89 calls of two kernels of about 6 us |
| Depth mixes | 0.97 ms | latency |
| Everything else | about 5 ms | about 24 kernels of a few us per layer pass |

The large kernels are near the card's limit; the small ones are not, and there are many of them. Three separate cuts in kernel count did not move the verify time: skipping empty nodes, batching controller weights, and fusing the q8 quantization into rms_norm (quantize kernels 1174 to 801 per 3000 launches, pp4 309.6 to 310.4). The cost of a small kernel is its own work and memory latency, not its launch.

Two more limits shape every policy decision:

- **Verify rows.** A verify row costs about 1 ms (3 rows 12.0 ms, 4 rows 13.0 ms, 6 rows 14.9 ms at depth 1024), while an accepted draft token is worth about 6 ms. A sweep of n_max 1-6 puts the optimum at 3, and cutting low-confidence drafts gains at most 0.4% even with the measured costs.
- **The VRAM cliff.** Past about 24,100 MiB in use the driver pages device memory and a verify goes from 13 to 63 ms for the rest of the run. One extra scheduler of about 45 MB was enough to cross it.

On the host side, a graph starts 0.35-0.46 ms after its launch call whenever the GPU queue has drained (WSL2). Gaps close only when the next graph is submitted before the queue runs empty.

## 6 Optimizations adopted

The gains came in three groups. Kernel and graph changes took llama-bench pp2048 from 2.2k (upstream at its best ubatch) to 13.1k tok/s. Removing host-device waits took server prefill from 5.2-8.6k to 8.5-10.9k. Draft-side changes (device-side draft tokens, a lighter greedy draft, a faster BF16 GEMV) took generation from about 148 to 159-174 tok/s. The table lists the changes with the largest measured effect; the tuning log holds all of them.

| Change | Layer | Measured |
| --- | --- | --- |
| No dense FA mask when FA takes the mask from positions | common | -524 MiB VRAM; let ubatch 2048 fit (45k 6750 to 8650) |
| Checkpoint KV copied while the next ubatch runs | common | 8k 7493 to 7639, 45k 8660 to 8913 |
| Free-block cache for state buffers (fresh buffers were zeroed by THP, 15-40 ms per checkpoint) | common | 8k to 9571-9600 |
| Deferred input-upload sync, device-side waits, Q8_0 rows gathered raw | common | 2k 7114 to 9200 |
| FA KQ in FP16 accumulators | common | pp2048 at depth 32k 9195 to 9899; KLD 0.00248 to 0.00191 |
| Pinned KV cells for background checkpoint copies | common | 8k 10221 to 10934 |
| DSpark injections return only the last block_size + 1 rows (was 19 MB per ubatch) | common | GPU gap before each prefill ubatch 6.42 to 0.39 ms |
| Depth mix normalizes its own output | arch | pp2048 11524 to 11791 |
| Verify reads draft tokens on the device | common | ms per verify step -2.3% |
| DSpark greedy draft builds no sampled draws | arch | ms per verify step -1.9%; generation 153.8 to 159.4 |
| Fewer server checkpoints near the prompt end | common | prompt time per turn 225-240 to 72-125 ms |

The largest prefill gains are not kernels. They are copies that no longer block the next ubatch, buffers that are no longer zeroed, and graphs that no longer wait for the host.

## 7 Negative results

More changes were dropped than kept, and the dropped ones bound what is left to gain. Each was measured and logged with its numbers; most are kept as patches.

| Attempt | Measured | Why it failed |
| --- | --- | --- |
| Draft cut by confidence (built after an offline model predicted +4.5 to +7.2%) | 5 of 6 prompts slower at ubatch 1536; at 2048 the per-size schedulers pushed VRAM to about 24,130 MiB, verify 13 to 63 ms | the offline model assumed a cut also shortened the draft block, which it does not; a verify row saves only 1 ms |
| Adaptive n_max from last step's acceptance | +3% offline | each verify size rebuilds its graph, up to 8 ms |
| One CUDA stream shared by draft and target | generation 146.4 to 145.9 | the gaps were not event waits; about 0.2 ms between back-to-back graphs is the floor |
| Double-buffered layer inputs (inject overlaps the next ubatch) | 8k 10437 to 9737 | the two streams contend on the GPU; a single run had shown a gain |
| Alternating two executable CUDA graphs | 8k 10613 to 9543 | slower |
| Kernel-count cuts (empty nodes, controller batching, norm-q8 fusion) | within noise | small-kernel cost is work and latency, not launch |
| CUDA graph chunking and the multi-stream optimizer | within noise | too few independent branches |
| PDL (programmatic dependent launch) | not possible | needs sm_90 |
| Prefill kernel variants (register-direct NVFP4, 16-warp MoE GEMM, GQA packing, 3-stage ring) | +16 to +58% time, or register spills | the 64x64 warp tile leaves no register headroom |

Two lessons generalize. An offline model of a speculative policy must use the measured cost per verify row and the host-path cost, not throughput at a different n_max. And any change that allocates must be run long enough to see the VRAM cliff, because paging shows up as a sudden slowdown, not an error.

## 8 Separating common and model-specific code

The fork is split so that a new model needs no edits to another model's code. The common layer must build and run every model on its own; an `arch/<name>` branch adds one model and only that model's files.

The branch layers (a diagram in the online version):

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

## 9 How much transfers to other models

Upstream supports Inkling 2 Mini, so a fair comparison runs each build where it fits in memory. At ubatch 2048, upstream's compute buffer is 13.5 GB and the whole setup needs 31.4 GB of the 24.5 GB card: the driver pages, server prefill of a 2k prompt falls to 34-47 tok/s, and DSpark generation to 5 tok/s. The table therefore compares each build at its best fitting ubatch.

| Build | Best ubatch | llama-bench pp2048 (tok/s) | Generation with DSpark (tok/s) | 4-token batch at depth 1024 (tok/s) |
| --- | --- | --- | --- | --- |
| Upstream 36d818e16 | 512 | 2,227 | 84-87 | 151-161 |
| Common layer only | 512 | 2,764 | 105-107 | 157-173 |
| Common + arch/inkling2 | 2048 | 13,095 | 162-168 | 286-310 |

Generation is one coding prompt, 200 tokens, greedy, server at 32k context, two runs per build. The 4-token batch has the shape of a verify.

The common layer alone is 20-25% faster than upstream in prefill and generation, but not on the 4-token batch. The arch layer adds 4.7x prefill, 1.5-1.6x generation and about 1.9x on the 4-token batch. Part of its prefill gain is memory: its graph changes cut the compute buffer at ubatch 2048 from 13.5 GB to 0.8 GB (32k context), which is what lets the larger, faster ubatch fit.

The common layer's parts apply to other models of the same kind:

- background checkpoint copies, pinned KV cells and the state-buffer cache, for any model that checkpoints recurrent or SWA state;
- tiled MoE kernels and batched copies, for MoE models;
- device-side draft tokens and verify, for any speculative draft;
- flash attention with a positional bias, for models with relative-position attention.

Models differ most in what limits them. Inkling's decode time is spread over many small latency-bound kernels and its prefill is held back by memory and host-device traffic, so model-specific graph rewrites and fused kernels paid off. A large dense model is usually bound by weight bandwidth, where fused kernels matter less and GEMV kernels and quantization formats matter more. The first step with a new model is a profile (kernels and time per token, bandwidth reached by the large kernels) and a check that its graph fits at the intended ubatch.

## 10 Limitations and conclusion

All numbers come from one machine, one model and one quantization. The eGPU link and WSL2 make host-device traffic far more expensive than on a native PCIe host, so the gains from removing transfers may be smaller elsewhere. Generation depends on draft acceptance and was compared as milliseconds per verify step; the upstream comparison uses one prompt and a 32k context, not the production 131072. The 512-token KLD is nondeterministic and was read as a range.

Where the remaining generation headroom lies is open. The large GEMVs already run at 78-93% of sustained bandwidth, and cutting the number of small kernels has not helped so far. The untested candidate is a fusion that removes the memory round-trips of a whole layer pass, not only its launches.

The practical result is a serving setup at 12.4k tok/s prefill (llama-bench) and about 160-170 tok/s generation, and a fork whose model-specific code is confined to one branch. A new model starts from the common layer, adds its own `arch/<name>` branch, and is checked by a script that rejects model names in common code.

## Code

The code is at [github.com/ngc-shj/llama.cpp](https://github.com/ngc-shj/llama.cpp), tag `inkling2-paper-v1`: branch `common` (generic layer, over upstream 36d818e16) and `arch/inkling2` (Inkling 2 Mini on top of it). Branch `inkling-exp2` holds the tuning history whose commit hashes this paper cites.
