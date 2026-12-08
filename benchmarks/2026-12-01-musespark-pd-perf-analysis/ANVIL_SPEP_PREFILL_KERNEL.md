# Instruction: optimize the SP+EP megakernel prefill for Muse Spark on TPU7x

Written 2026-12-08 for an agent working on Anvil. Self-contained: everything needed is in the public repo
`sgl-project/sglang-torchtpu` at PR 2655.

## 1. Goal

Reduce the step time of the **SP+EP megakernel prefill program** (sequence-parallel attention, expert-parallel
MoE, 8 devices = one 4-chip tpu7x host) without changing its outputs. The metric is `ms_per_step` of the prefill
microbench at the shapes in section 3. Priority order:

1. **172K context, 4,096 and 8,192 rows**: the served shape (AgentX requests carry about 136K tokens of context and
   prefill chunks are 4,096 to 8,192 new tokens).
2. **Context 0**: about 30% of the prefill work in AgentX is the first turn of a session, with no cached context.
3. 580K context: do not regress it.

Why it matters: in P/D serving the prefill pod spends about two thirds of its cycle waiting for this forward
(measured), and the decode pod is underfed. Every percent here is prefill capacity.

## 2. Code pointers

Repository: https://github.com/sgl-project/sglang-torchtpu, PR https://github.com/sgl-project/sglang-torchtpu/pull/2655,
head commit `e93584098eeeedca7eec80e824c4b4378bdc2f35`. Browse a file at that commit with
`https://github.com/sgl-project/sglang-torchtpu/blob/e93584098eeeedca7eec80e824c4b4378bdc2f35/<path>`.

| What | Path |
|---|---|
| SP+EP prefill program (the thing to optimize): `build_forward`, `expert_ffn`, `moe`, `_wsum_tiles` | `sglang_tpu/megakernels/muse_megakernel/prefill/spep/program.py` |
| Dense path it reuses (qkvg + all-gather, attention, o gate, o proj, router, pool): `build_attention` | `sglang_tpu/megakernels/muse_megakernel/prefill/sptp/program.py` |
| Attention call setup for the megakernel (`rpa_configs`, `rpa_prepared`, `new_kv`) | `sglang_tpu/megakernels/muse_megakernel/prefill/sptp/rpa.py` |
| **Attention Pallas kernel** (ragged paged attention, all `SGLANG_TPU_RPA_*` switches) | `sglang_tpu/attention/pallas/batched_rpa/kernel.py` |
| Fused qkvg + all-gather, o gate, post-attention | `sglang_tpu/megakernels/muse_megakernel/prefill/sptp/{xag_qkvg,xe_ag,ogate,postattn}.py` |
| EP all-to-all over remote DMA: `plan`, `sort_rows`, `dispatch`, `recv_scales`, `wait_rows`, `combine`, `unpack_rows`, `repack_rows`, `pack_y`, `unpack_y` | `sglang_tpu/megakernels/muse_megakernel/common/a2a.py` |
| Expert FFN kernel (`gmm_v2`, `TileSizes`) | `sglang_tpu/moe/pallas/gmm_v2.py` |
| EP weight layout shared with decode | `sglang_tpu/megakernels/muse_megakernel/common/{ep_layout,ep_weights}.py` |
| Config and constants (`PFConfig`, collective ids) | `sglang_tpu/megakernels/muse_megakernel/common/{config,consts}.py` |
| Microbench and numerics driver | `test/manual/tpu/test_muse_mk_prefill_numerics.py` |
| Program overview | `sglang_tpu/megakernels/muse_megakernel/README.md` |

The SP+TP program (experts tensor-parallel) is the comparison point and lives in
`sglang_tpu/megakernels/muse_megakernel/prefill/sptp/program.py`.

### Compile fix you may need

On our image (`sglang-torchtpu:anvil-jax0112-97afaea9`, jax 0.11.2) the PR head fails to compile with
`spmd_partitioner.cc:7595 hlo->has_sharding() Side-effect HLO must have sharding` on the `sp_moe_wait` Pallas call
inside `shard_map`. Workaround used for every number below: in `common/a2a.py`, do not mark `sp_moe_wait`
(`wait_rows`) and `sp_moe_combine` (`combine`) as side-effecting:

```python
_SIDE_EFFECTS = os.environ.get("SGLANG_TPU_MUSE_SP_SIDE_EFFECTS", "1") != "0"
# wait_rows:   compiler_params=pltpu.CompilerParams(has_side_effects=_SIDE_EFFECTS)
# combine:     ..., allow_collective_id_without_custom_barrier=True, has_side_effects=_SIDE_EFFECTS
```

and run with `SGLANG_TPU_MUSE_SP_SIDE_EFFECTS=0`. Both calls return a buffer the program consumes and their keep
operands stay live as call operands. If your runtime compiles the PR head unchanged, use it unchanged and say so.
**This workaround has no layer-level numerics proof yet** (section 5).

## 3. Current performance (measured 2026-12-08)

Same tree (PR head + the fix), same image, one tpu7x 2x2x1 host, 8 layers of which 2 global
(`--layers 8 --global-layers 1,5`), `SGLANG_TPU_MUSE_MK_QBLOCK=256`. `ms_per_step`, 6 timed iterations.

| Rows | Context | SP+TP8 | SP+EP8 | SP+EP vs SP+TP |
|---|---|---|---|---|
| 4,096 | 0 | 18.87 | 14.33 | -24.1% |
| 4,096 | 128K | 29.56 | 25.20 | -14.8% |
| 4,096 | 172K | 33.59 | **29.02** | -13.6% |
| 4,096 | 580K | 67.53 | 62.88 | -6.9% |
| 8,192 | 0 | 33.29 | 23.83 | -28.4% |
| 8,192 | 128K | 55.26 | 45.26 | -18.1% |
| 8,192 | 172K | 62.85 | **52.96** | -15.7% |
| 8,192 | 580K | 130.09 | 120.15 | -7.6% |

Baselines to beat are the SP+EP8 column. As tokens per second at 172K: 141,100 (4,096 rows) and 154,700 (8,192).

What is known about where the time goes:

- **Context-dependent part = global attention.** For SP+EP at 4,096 rows: 29.02 - 14.33 = 14.7 ms at 172K, 48.6 ms
  at 580K, on 2 global layers. An xprof of the SP+TP serving program at the same shape gave global attention 14.1
  to 14.3 ms of 33.2 (43%); the attention code is shared, so it is about half of the SP+EP step at 172K and about
  77% at 580K (inferred from the context slope, not from an SP+EP xprof).
- **The attention kernel is compute-bound**, not memory-bound: QK about 37% of the call and bound by producing
  scores; the KV DMA wait is hidden under compute; attention costs about 3.5 ms per KV head at this shape.
- **MoE in an older SP+EP program** (not the PR's): expert kernels 5.41 ms per step against 10.80 for expert-TP
  (4,096 rows), plus 3.02 ms of all-to-all glue (wait 1.17, combine 0.89, unpack 0.81, dispatch 0.15). The PR
  restructured this path; its own split has not been profiled here. Ideal expert time without any TP/EP overhead
  is about 4.7 ms per rank.
- Context 0 step (14.33 ms at 4,096 rows) is everything except global attention: qkvg + all-gather, window
  attention, o proj, router, MoE with its all-to-all, pooling.

Serving kernel switches in use (set them so that numbers match serving): `SGLANG_TPU_RPA_TRANSPOSED=1`,
`SGLANG_TPU_RPA_ONES_V=1`, `SGLANG_TPU_RPA_EXP2_SOFTMAX=1`, `SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1`,
`SGLANG_TPU_MUSE_MK_QBLOCK=256`, `SGLANG_TPU_MUSE_MK_EP_ARM=mixed`.

## 4. How to run

```bash
cd <repo> && pip install -q --no-deps --no-build-isolation -e . \
  && SGLANG_BUILD_RUST_EXTS=none pip install -q --no-deps --no-build-isolation -e python
export PYTHONPATH=$PWD:$PWD/python:$PYTHONPATH SGLANG_TPU_MUSE_MK_QBLOCK=256 SGLANG_TPU_MUSE_SP_SIDE_EFFECTS=0
eval $(python3 -m torch.tpu.distributed) && export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE

# SP+EP timing (weights setup takes about 10 minutes; one job per row count)
torchrun --nproc_per_node=$WORLD_SIZE test/manual/tpu/test_muse_mk_prefill_numerics.py \
  --sp --sp-ep-layout --bench-iters 6 --layers 8 --global-layers 1,5 --capture 7 \
  --cases pf_c1q4096_ctx0 pf_c1q4096_ctx128k pf_c1q4096_ctx172k pf_c1q4096_ctx580k
#   8,192 rows: pf_c1q8192_ctx0 pf_c1q8192_ctx128k pf_c1q8192_ctx172k pf_c1q8192_ctx580k
#   SP+TP control: drop "--sp --sp-ep-layout"
#   xprof: add --profile-dir <dir>  (3 extra captured steps per case, rank 0)
```

Output line per case: `MK_PREFILL_BENCH {"case": ..., "rows": ..., "ms_per_step": ..., "ms_per_layer": ...}`.

Constraints of the driver:
- `--sp-ep-layout` (the layout that is served, shared with decode EP) is **timing only**: it requires
  `--bench-iters`, because the reference implementation reads TP-sliced weights.
- `--sp` without `--sp-ep-layout` in numerics mode does not compile at 2,048 or 4,096 rows (vmem 109 MB of 64 MB),
  and the built-in small cases (384, 160, 192 rows) are rejected by the all-to-all, which needs 256 rows per rank.

## 5. Correctness requirement

Because of the two constraints above there is currently **no numerics check for the SP+EP layout**. Before
optimizing, add one and keep it for every change:

- A mode of the bench that dumps the step's hidden output for fixed seeded inputs and weights, and a comparison of
  the candidate kernel against the unmodified one (max abs and max rel difference per case). Bit-exact is the
  default expectation; any nonzero difference needs a reason (for example a reordered floating-point sum) and a
  bound.
- If you can, a real reference for the EP layout (the reference reading the EP weight layout, or the SP+TP program
  on the same logical weights) so that the PR head itself, and the side-effect workaround, are verified once.

A change without this evidence does not count as a result.

## 6. Where to look, in order of expected gain

1. **Global attention** (about half the step at 172K, more beyond). It is compute-bound, so the levers are the
   work per score and the efficiency of the inner loop, not memory traffic: score production (QK), the
   softmax/accumulate pass, PV, per-block fixed overhead, and how the sequence-parallel split shares the context
   KV across the 8 devices. Start from an xprof at 172K and 580K, split the call into phases, and compare each
   phase with its bound (FLOPs over MXU peak, bytes over HBM bandwidth).
2. **EP all-to-all glue** (`common/a2a.py`: sort, dispatch, wait, combine, unpack/pack). Profile the PR's path
   first; the target is the expert kernel time with as little as possible around it, and overlap of the waits
   with useful work.
3. **Context-0 path** (14.33 ms at 4,096 rows): qkvg + all-gather, window attention, o proj and its all-to-all,
   router, pooling. Look for calls that can be fused or overlapped, and for idle gaps between Pallas calls.
4. **Expert kernels** (`gmm_v2` tiles in `spep/program.py`): the tile sizes were swept on tpu7x for 4,096 and 8,192
   rows; re-check only if the profile shows them away from the bound (the weight stream ran at 2.9 to 3.1 of
   3.5 TB/s in earlier measurements, dequant 2% to 3%).

### Already tried and closed: do not repeat, also not in another form

Larger attention query block; rewriting the accumulator; `transposed_tri`; 1024:1024 attention blocks; other window
block sizes (256:512, 1024:1024 moved the step by under 2%); a later push threshold; "a quarter of the global
attention is its empty loop" (refuted: the DMA wait is hidden under compute); "experts are bound by the fp4 dequant"
(refuted: 2% to 3%).

Parameter probes on the global attention, finished on our side 2026-12-08 (4,096 rows, same-round baseline 29.05
ms at 172K and 62.99 at 580K, spread about 0.1 ms; all measured). None wins, so do not repeat them:

| Variant | 172K | 580K | Output vs baseline |
|---|---|---|---|
| Key chunk 1,024 instead of 512 | 29.22 (+0.6%) | 63.00 (0.0%) | identical |
| Key chunk 256 | 29.28 (+0.8%) | 63.61 (+1.0%) | not checked |
| 8 ones rows in V^T instead of 16 | 29.02 (-0.1%) | 63.02 (0.0%) | identical |
| Compute block 64 tokens (512 lanes) | 69.98 (+141%) | 199.61 (+217%) | identical |
| Compute block 16 tokens (128 lanes) | 78.28 (+169%) | 227.58 (+261%) | differs |
| P as the first operand of the PV matmul | 42.03 (+45%) | 106.74 (+69%) | identical |
| fp8 P and V into PV (timing only) | 34.69 (+19%) | 91.60 (+45%) | n/a |
| Standard (non-transposed) tile (timing only) | 66.71 (+130%) | 189.01 (+200%) | n/a |

Consequences for a rewrite: keep P as the second PV operand, keep the transposed tile, keep the 256-lane compute
block and the 512-key chunk. xprof of the SP+EP step at 4,096 rows: global attention 0.26 / 14.35 / 47.53 ms of
13.70 / 28.55 / 62.46 at context 0 / 172K / 580K (1.9% / 50.3% / 76.1%); outside it at 172K: qkvg + x all-gather
2.69 ms, window attention 1.24, o proj 0.79. The attention produces about 1.6e12 scores per second per device.
Phase split of the global attention, re-measured on SP+EP by ablation (ms per 408K extra keys, i.e. the slope
between 172K and 580K; baseline slope 33.8 ms, three same-day baselines 33.83 / 33.85 / 33.94):

| Phase | ms | Share | Bound (modelled) |
|---|---|---|---|
| QK score production (pops) | 13.4 | 40% | fp8 FLOPs at MXU peak: about 2.9 |
| exp | 3.2 to 3.8 | 9% to 11% | none known |
| PV output rows | 0.3 to 2.6 | 1% to 8% | - |
| P feed into PV, accumulator, step overhead | 11.0 to 16.3 | 33% to 48% | bf16 FLOPs at MXU peak: about 3.6 |
| Empty kernel: KV fetch waits, q refetch, loop | 5.2 | 15% | KV bytes at 3.5 TB/s: about 0.1 |

The kernel is about 2.5x above the MXU FLOP bound (7.18 ms per call at 172K against about 2.9). The binding
resource is elements through the vector unit: each score is popped, exponentiated and fed back. Why the variants
above lost (ablation evidence): QK has one fast shape, a 256-lane right operand (off it QK costs 8x to 10x; PV
does not care about the block size); P is cheap only as the second PV operand (+60% on the PV bucket otherwise);
an fp8 PV is about 3x cheaper by itself (3.9 against 11.4 ms) but converting P to fp8 on the vector unit costs
about 30 ms (three conversions tried), so it needs the MXU to emit narrow results. Method notes: timing-only
ablations change the data, and the EP experts' time depends on the data (garbage inputs: 5.37 -> 0.95 ms), so
read attention phases from the context slope, not from absolute step times; with QK ablated the scores are one
broadcast row and exp and casts get hoisted, so that configuration cannot isolate a cast.

The step outside the global attention (context 0, 13.70 ms device, rank 0, measured): expert kernels 5.37 ms
(ideal 4.73; region trace: kernel 4.27 + 0.85 waiting for the first input tiles over 80 calls); qkvg + x
all-gather 2.71 (1.15 without the gather: ICI-bound, 29.4 MB inbound per rank per layer; FLOP bound about 0.5);
EP glue about 1.9 (combine 0.37, wait 0.35, wsum 0.29, dispatch 0.28, recv scales 0.20, sort 0.12, plus XLA
pieces); o proj all-to-all 0.80; window attention 0.70; XLA all-gathers 0.62; XLA copies 0.33; pool, o gate and
rest about 1.3. Idle between ops is 0.04 ms: all waits are inside kernels. At 172K the same parts are unchanged
and the global attention adds 14.35 ms.

Sized but not built (modelled): (a) EP glue fusion, up to 1.9 ms per step; (b) fewer expert cold starts, up to
0.85 ms; (c) a qkvg where each rank computes all heads for its own rows and exchanges per-head slices: inbound
bytes 29.4 -> 9 to 16.5 MB per layer, 0.7 to 1.1 ms per step, but it needs the full qkvg weights on every rank
(about 8 GB more per device, inferred); (d) attention: narrower MXU result pops, or a cast fused into the pop
(compiler). All EP numbers here are with near-uniform routing (seeded random weights); real routing skew will move
them and has not been measured.

## 7. Method

- Profile first; write for each change the hypothesis, the expected gain, at which shapes, and what result would
  falsify it, before running it.
- One change per run against a same-session baseline rerun; run independent ideas in parallel; combine winners and
  check that the gains add up; re-profile the best variant and repeat. Do not stop at the first win.
- Label every number measured, modelled or inferred. Keep the image, shapes and switches of section 3 fixed.
- Do not change the serving interface of the program (inputs, outputs, weight layout), since the EP weight layout
  is shared with decode.

## 8. What to deliver

- A table like section 3: baseline, best, gain, at every row count and context, plus SP+TP for reference.
- The phase split of the step before and after (xprof), with each phase against its bound.
- Per change: hypothesis, result, verdict, including the ones that failed.
- Numerics evidence per kept change (section 5).
- The code as commits on top of PR 2655's head, or a patch, with the exact environment switches needed to
  reproduce, and what remains unverified.

## 9. Update 2026-12-08: routing skew, expert placement, memory, JAX 0.10.2

4,096 rows, 8 layers, ms per step at context 0 / 172K (measured unless labelled).

**Routing skew.** The bench routes near-uniformly. `MUSE_PP_ROUTE_SKEW` adds a per-expert bias (its std) to router
scores whose own std is about 0.17; effective experts of 256: 216 at skew 0, 135 at 0.05, 57 at 0.1, 30 at 0.2, 14
at 0.5 (modelled).

| Skew | SP+EP | SP+TP | SP+EP gain | all-to-all wait per step (mean rank) |
|---|---|---|---|---|
| 0 | 14.24 / 29.16 | 18.73 / 33.71 | -24.0% / -13.5% | 0.49 |
| 0.1 | 15.20 / 30.21 | 20.52 / 34.89 | -25.9% / -13.4% | 1.40 |
| 0.5 | 16.71 / 31.79 | 18.60 / 33.70 | -10.2% / -5.7% | 4.08 |
| 1.0 | 17.05 / 32.19 | 18.86 / 33.81 | -9.6% / -4.8% | 4.02 |

- SP+EP slows with skew because lightly loaded ranks wait for the loaded ones; the expert kernels themselves get
  cheaper. SP+TP is flat (its 20.52 at skew 0.1 is one unexplained sample, so the -25.9% there is not reliable).
- Which skew is realistic has not been measured. A histogram of expert ids from a serving run would settle it.

**Kept change: popularity-aware expert placement.** Experts are dealt to ranks hottest first in snake order and the
weights move with the ids (env-gated, default off). Bit-identical to contiguous placement on all 8 ranks.

| Shape, skew | Contiguous | Placed | Gain |
|---|---|---|---|
| 4,096 rows, 0 | 14.24 / 29.16 | 14.20 / 29.39 | -0.3% / +0.8% |
| 4,096 rows, 0.1 | 15.23 / 30.08 | 14.62 / 29.14 | -4.0% / -3.1% |
| 4,096 rows, 0.2 | 15.87 / 30.89 | 14.44 / 29.17 | -9.0% / -5.6% |
| 8,192 rows, 0.1 | 26.16 / 55.67 | 24.52 / 53.86 | -6.3% / -3.3% |

Microbench only: serving needs the weights re-laid out at load and a per-layer popularity table.

**Memory.** Beyond weights and KV, SP+EP retains 1.04 GB per device at 4,096 rows and 1.84 GB at 8,192, about 0.65
and 1.24 GB more than SP+TP (the SP+TP figure is inferred). Its large buffers are sized for all pairs landing on
one rank (`cap` about rows x top-k, 8x the balanced need): receive buffer, combine source, w13 output, return
buffer. A cap at twice the balanced need would save about 0.53 / 1.06 GB but needs an overflow path (modelled).

**JAX 0.10.2.** With two small shims (a `tpu_info` fallback and a ref memory-space helper in
`sglang_tpu/pallas_export.py` and `batched_rpa/kernel.py`) the PR tree imports and runs on JAX 0.10.2 at the same
speed: 4,096 rows 14.51 / 25.25 / 29.22 / 63.16 against SP+TP 18.74 / 29.72 / 33.73 / 67.42 at context 0 / 128K /
172K / 580K (-22.6% / -15.0% / -13.4% / -6.3%); 8,192 rows -28.9% / -18.4% / -15.4% / -7.4%.

**Where the step waits** (context 0, 13.7 ms, region trace; the Muse scopes need `SGLANG_TPU_MK_TRACE_REGIONS=1`):
about 3 ms is waiting: gather relay stages 1.51, expert input waits 0.86 (plus about 1.0 of per-call overhead over
80 calls), EP return and chunk waits 0.41 to 0.47, o proj arrival 0.25. Sized, not built: a fused w13 -> w2 expert
kernel (removes per-call overhead and one 283 / 552 MB buffer), a smaller `cap` with an overflow path, the qkvg
per-head-slice exchange (+8.19 GB of weights per device for 20 MB less gather per layer).

Suggested split of work: the popularity-aware placement, the fused w13 -> w2 expert kernel and the smaller `cap`
are EP-side work that does not overlap an attention rewrite.

