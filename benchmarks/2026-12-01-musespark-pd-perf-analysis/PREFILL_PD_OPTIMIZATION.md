# Muse Spark P/D on TPU7x: optimizing the PP8 prefill

Status as of 2026-12-03 03:00 UTC. P/D against aggregated at the roofline: `ROOFLINE_PD_VS_AGG.md`. Evidence and commands for every number are in `JOURNAL.md` (entry numbers
in brackets); job list in `JOBS.md`; scripts and patches in `repro/`.

## 1. Goal

Raise the P/D curve (`metrics.token_throughput_per_chip` against `metrics.p90_interactivity_tok_s`, AgentX
trace replay, 3600 s timed) of Muse Spark on TPU7x.

| reference | tok/s/chip | p90 interactivity (tok/s) |
|---|---|---|
| TPU P/D today, best point (`j-50a7f18f-c144-4bde-86be`, concurrency 40) | 25,435 | 126.0 |
| TPU aggregated (`j-efba50e6-8112-4bd1-8628`) | 43,552 | 115.5 |
| GPU VR200 | 165,142 | 120.3 |

The P/D setup is 1 prefill + 1 decode, 4 chips each (8 devices each): prefill PP8 without a megakernel
(write-back tree), decode TP8 with megakernel v2. The gap to aggregated is 1.71x per chip.

**The prefill is the bottleneck.** The decode has headroom, the prefill does not [35]:

| target | prefill speedup needed | what it buys |
|---|---|---|
| fill the decode (16 running) | 1.29x (1.40 to 1.81 requests/s) | about 33.8K tok/s/chip, gap 1.71x to 1.29x |
| parity with aggregated | 1.75x | 43.5K tok/s/chip; also needs more decode capacity than one TP8 engine has today |

So the working goal is: **prefill tick 246 ms to 190 ms (1.29x) first, then toward 140 ms (1.75x).**

## 2. Runs so far

### 2.1 Serving curve (decode megakernel v2, cap 16 running, 3600 s)

| concurrency | job | tok/s/chip | p90 interactivity | mean TTFT |
|---|---|---|---|---|
| 32 | `j-54fbc7c0-2b0c-4c92-905d` | 23,635 | 158.1 | 6.0 s |
| 40 | `j-50a7f18f-c144-4bde-86be` | 25,435 | 126.0 | 7.1 s |
| 48 | `j-4c05d489-6ae1-4509-8618` | 24,864 | 114.7 | 14.9 s |
| 48 | `j-c649ee1a-8f33-4fcc-b91a` | 24,645 | 113.0 | 15.1 s |
| 48 | `j-69503ee3-6cb6-4268-b1c1` | 23,945 | 119.0 | 16.7 s |
| 64 | `j-041e1c17-468c-4726-91db` | 14,366 | 146.9 | 70.6 s |
| 64, host pool 80 GB | `j-c0c11280-f7ff-46e6-97bc` | 19,839 | 105.6 | 43.2 s |
| 48, 8192-token chunks | `j-dfacb535-0e51-4248-bbc6` | 22,406 | 151.3 | 21.0 s |

Against the v1 decode: +9% to +25% throughput, +44% to +81% interactivity. Run-to-run noise at concurrency 48 is
about 4%. The megakernel improved the decode only; the prefill is unchanged.

### 2.2 What each experiment showed

| question | result | entry |
|---|---|---|
| Does ordering prefill batches by context reduce the lockstep loss? | No: 0.0% at concurrency 48 (`j-72a72abb-8795-4352-b853`), -4.9% at 64 (`j-c44f9a88-5195-449d-b274`). Lockstep loss measured at 1.31x. Dropped. | 31 to 33 |
| Why does concurrency 64 collapse? | The prefill recomputes 14,349 tokens per request against 6,116 at 48; cache read rate 94.26% against 96.84%. 260 full-miss requests (mean 147K tokens) are 94% of the prefill work. Hypothesis: the host KV pool (8.06M tokens) overflows. | 34 |
| Is the decode full? | No: 73% used at concurrency 48, +36% headroom. | 35 |
| Does any switch of the global-attention kernel help? | No. Baseline `j-c0f7bd7f-0dcb-4765-91f3`: 12.8 / 60.5 / 197.3 ms at 30K / 172K / 580K context. QK step 38%, exp 8%, PV 8%, 45% not attributed. | 37 |
| Does any switch of the expert `gmm_v2` help? | No: five of six variants slower, serving tiles are the best. Cost is per expert tile, not per row. | 38 |
| Smaller, cost-equalized chunks? | Slower in simulation. Dropped. | 39 |
| Anything outside the two big kernels? | 8 to 10 ms of small ops are avoidable; dense matmuls and window attention are at their best point. | 40 |
| 8192-token prefill chunks? | No: -8.5% throughput, mean TTFT +35% at concurrency 48; prefill tokens/s +7%, inside the noise. Dropped. | 42 |
| Larger host pool at concurrency 64? | +38% throughput (pool overflow confirmed), but the point stays under the concurrency-48 point on both axes. The prefill computes about 10K tokens/s in every run. | 43 |

### 2.3 What the last two runs settle

The prefill computes 33M to 38M tokens in the timed hour (about 10K tok/s) in every run at concurrency 48 and 64,
whatever the chunk size or pool size [42, 43]. No configuration lever is left: the curve moves only when a tick
gets shorter.

## 3. Gap to the roofline

One prefill tick is one 4096-token chunk through one PP stage (7 or 8 of the 62 layers on one device). At the
timed hour's mean context of 172K the tick costs about 246 ms of device time [36, 40, 41]:

| part | measured | share | floor | measured / floor | state |
|---|---|---|---|---|---|
| global attention | 135 ms | 55% | about 23 ms (fp8 MXU) | about 6x (17% of the fp8 peak) | bound by popping scores, not by multiplies |
| experts (`gmm_v2`) | 48.5 ms | 20% | 12.9 ms (HBM) to 19.6 ms (bf16 MXU) | 2.5x to 3.8x | bound by the per-tile weight conversion (fp4 to bf16 and scale), from the code's own comment; not confirmed with a trace |
| small ops (about 1,250) | 26 ms | 10% | most of it is required work | n/a | 8 to 10 ms avoidable |
| dense matmuls | 19 ms | 8% | 13.9 ms (bf16) | 1.4x | at 74% of the bf16 peak; only fp8 activations would help |
| window attention | 5.5 ms | 2% | 0.6 to 1.2 ms | 5x to 9x | serving block shape is the best of those tried |
| **tick** | **246 ms** | | **41 ms (fp8) to 74 ms (bf16)** | **3.3x to 6x** | |

Correction (2026-12-07, journal 73): the 1.31x below is the output of a cost model [33], not a measurement. A first direct reading from the prefill pod's launch log (18 s, 59 ticks, 44 lanes) gives stage waits of 2% to 8% of device time and about 14% with the pipeline empty; a tick is about 308 ms on the wall, about 250 ms of it busy.

On top of the device time the PP lockstep hand-off was modelled at 1.31x on the wall (about 300 ms per tick) [33].

Hardware figures: MXU peak about 2.36 PFLOP/s per device at fp8 (derived from the megakernel README, not read
from a spec), half at bf16; HBM 3.5 TB/s.

There is no kernel written for the PP prefill. It runs the general Pallas kernels (batched RPA attention,
`gmm_v2`) with prefill block shapes. The megakernel prefills that exist are TP8 or SP+EP and are slower than PP8
at every context (357 ms and 143 ms per chunk at zero context) [36].

Correction (2026-12-07, journal 72): the "state" column above is wrong for two rows. Experts: half of the call is the weight stream at 2.9 to 3.1 TB/s of 3.5 (HBM-bound), dequant is 2% to 3%. Global attention: compute-bound; the 25% "grid-step overhead" of 4.2 is DMA wait hidden under the compute, so fewer grid steps save nothing.

## 4. Strategy

### 4.1 Budget

| part | now | realistic target | saves | basis |
|---|---|---|---|---|
| global attention | 135 ms | 79 ms (1.7x) | 56 ms | not implemented |
| experts | 48.5 ms | 48.5 ms until 4.3 finds something | 0 | the 8192-chunk saving did not survive serving [42] |
| small ops | 26 ms | 16 to 18 ms | 8 to 10 ms | estimate |
| dense, window attention | 25 ms | unchanged | 0 | already at their best point |
| **tick** | **246 ms** | **180 to 182 ms** | | **1.35x to 1.37x** |

All three at their realistic targets fill the decode (1.29x). Parity with aggregated (1.75x) needs the attention
at about 2.6x on top.

### 4.2 Global attention

Attribution at 172K context, 60.4 ms per layer call [44]: grid-step overhead with no arithmetic 15.4 ms (25%,
4.3 us per step, 3,584 steps), QK about 23 ms (38%), exp + PV about 17 ms (28%), mask and bookkeeping 5 ms (8%).
The accumulator read costs nothing; that hypothesis is refuted.

1. Fewer grid steps: query block 512 or 1024 with the rolled q-chunk loop (`SGLANG_TPU_RPA_QCHUNK_LOOP`), so
   the larger block does not hit the code-size cliff of entry 37. Bound: 7.7 to 11.5 ms of 60.4 (7% to 10% of a
   tick). Refuted if the empty-kernel time does not fall in proportion to the step count.
2. The QK stage: 16-bit pops are rejected by the compiler (`'tpu.matmul' op Expected matmul acc to be 32-bit`),
   so this needs compiler support or a different formulation.
3. Every variant is compared element by element with the current kernel.

### 4.3 Experts

The cost is per tile, so the lever is fewer tiles per token.

1. 8192-token chunks: 20% less per token in the microbench (`j-10c1ad50-0185-4c14-82d6`), but slower in serving
   [42]. Dropped, together with tile_m 256 / 384 at 8192 tokens.
2. Confirm the bound by feeding pre-converted weights in the microbench.
3. Read how the decode megakernel v2 handles the expert weights; port it if it is cheaper.
4. Not possible: storing the weights as bf16 (about 26 GB per layer).

### 4.4 Small ops

Each change is below the 4% noise of a serving run, so they ride along with the kernel work.

| change | saves | with |
|---|---|---|
| fold the per-slot norm scale into the slot weight | about 3.8 ms | on its own; rounding differs slightly |
| gather into expert order inside the gmm kernel | about 2.5 ms | expert work |
| attention kernel takes the model's q/k/v layout | about 2.0 ms | new attention kernel |

Verifying them needs a one-stage bench (7 real layers, no server), which does not exist yet. fp8 activations for
the dense matmuls (up to 9 ms) change numerics and are the owner's decision.

### 4.5 Fusing attention and experts

Upper bound 1.25x (hide all 48.5 ms of the experts). The device does not overlap two programs and both sides pop
from the MXU, so first a probe: a dummy matmul per key chunk in the attention microbench. If the times add, drop
it.

### 4.6 Not kernel work

- Host KV pool: use 80 GB per rank above concurrency 48 [43]; it does not move the curve.
- The lockstep loss (modelled 1.31x, measured stage waits 2% to 8% in one sample) stays until stages can hand off without a slice-wide collective; ordering does not fix it.

### 4.7 Dropped (not to be retried in another form)

TP8 megakernel prefill; PP8 prefill of the submission tree; prefill in-flight limit; smaller prefill compile
sizes; context-sweep ordering; cost-equalized chunking; 2P1D; larger host pool at concurrency 48; 8192-token chunks.

## 5. Tools

| tool | turnaround | use |
|---|---|---|
| cdk microbench `muse-mk-bench-alisachen` (one 4-chip host) | about 5 min a job, 15 to 30 min with queue | attention (`repro/bench_muse_prefill_rpa.py`) and expert (`repro/bench_muse_prefill_gmm.py`) kernels, one variant per job |
| cdk serving run (gsc) | about 2 h 10 min | final A/B at concurrency 48, with the per-batch trace |
| Anvil | minutes; CPU compile, warm shared TPU7x runner | `device_us` per case, xprof and LLO (unit occupancy, spills, DMA), which is the attribution step 4.2.1 needs |

Anvil is not usable from the analysis VM yet: its controller is reachable only inside its VPC. Its results bucket
is readable; existing sweeps of `muse_spark_prefill_sptp*` are there. Anvil cases must compile on CPU only, so the
two bench scripts have to be ported to its `JaxBenchCase` form.

## 6. Order and time

| step | work | time |
|---|---|---|
| 2 | attention: larger query block with the rolled loop (4.2.1), microbench | about 1 h |
| 4 | attention kernel change (4.2.2), numerics, serving A/B | 1 to 2 days |
| 5 | small ops with a one-stage bench | 1 to 2 days |
| 6 | fusion probe | about 1 h |

About 3 to 4 days; 16-bit pops (compiler support) and a fused kernel are not included. Every step gets a written
prediction and what would refute it before it is submitted.
