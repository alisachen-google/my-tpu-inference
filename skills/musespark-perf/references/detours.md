# Detours: what was tried on the Muse Spark P/D curve, and how each idea ended

Written 2026-12-03. Sources: entries 1 to 61 of
[JOURNAL.md](../../../benchmarks/2026-12-01-musespark-pd-perf-analysis/JOURNAL.md) (numbers in brackets) and
Anvil rounds 1 to 5 (sweep ids in [anvil.md](anvil.md)). Job ids are cdk jobs; all of them are deleted, their
numbers live in the journal and in `JOBS.md`.

How to use this file: before proposing a lever, search for it here. If it is listed, either pick another lever or
show that its "reopen if" condition now holds and ask the owner. Gains are against the baseline named in the item.
Serving noise at concurrency 48 is about 4% for one run [33].

## S. Serving configuration

**S1. Decode running cap (landed).** Caps 16 and 12 at concurrency 32 and 48 gave +12% to +56% interactivity for 0%
to -2.4% throughput [1]. Cap 8 costs 4.1% and 6.9% of throughput for +89% and +112% interactivity; cap 6 costs 22%
(600 s run) [5]. The knee is at 8 to 12. With the v2 decode and the 76 GB pool at concurrency 48, cap 12 trades 3.5%
throughput for 13.7% interactivity [61]. The cap moves a point along the curve; it does not lift the curve.

**S2. Verify width 8 to 4 (landed after being dropped).** Dropped first on a wrong reading: "Acceptance 4.05 is the
reference for 8-token verify; changing one alone changes the benchmark" [7]. Reopened when `agentx.py` showed
that the aggregated reference itself serves a 4-token verify with its own golden acceptance (3.06) from concurrency
16 on [14]. Result over seven paired points: throughput +9.6% to +12.6%, interactivity +14.2% to +24.3% [15, 17].
The prediction was +15% to +40%; it was too high because about half of the long-context attention cost is per
request, not per row [15]. Width 6 is worse than 4 [17]. Lesson: read the reference run's config before calling a
knob "fixed by the benchmark".

**S3. Megakernel v2 decode in P/D (landed).** Throughput +14.5% at concurrency 32, +25.4% at 40, +23.5% at 48;
interactivity +44% to +81% [24, 26]. At 64 it gives +9.2% and the overload cliff stays [28]. It needed two trees in
one job, a layout-fingerprint patch for the draft KV [21], and a 600 s chunk read deadline (with the 60 s default,
56 transfers failed during warm-up) [24 addendum]. Two detours on the way: "v2 attention is a line-for-line
port" was read from a tree 8 commits old [6c, 19], and the submission tree as a whole P/D failed on both roles [20].

**S4. Smaller prefill compile sizes** (`tpu_compile_tokens=[1024,2048,4096]`). Expected: short turns stop paying
for the padded 4,096-token graph. Measured: 19,777 against 19,807 tok/s per chip, -0.2%
(`j-28b224e7-856e-47d7-bdce` against `j-953e47df-16d6-4239-bf34`) [17]. Why: under the lockstep hand-off a cheaper
short batch does not shorten a tick that another batch sets [27]. Reopen if the hand-off stops being lockstep.

**S5. Prefill in-flight limit** (`max_running_requests=8` on the prefill). Expected: concurrency 64 from 13,151 to
19,000 or more. Measured: 3,660 at 64 (-72.2%, `j-7ac7914a-0c58-41b2-a823`) and 15,755 at 48 (-21.8%,
`j-ee24c98a-4ddb-44b9-89f3`) [22]. Why: the prefill needs more than 8 requests in flight to keep its batches full;
the decode ran nearly empty while requests queued. Do not throttle the prefill.

**S6. Context-sweep ordering** (`MUSE_PREFILL_CTX_SWEEP=1`: order the queue so the 8 batches in the pipeline have
similar context). Expected from a request-level simulation: lockstep loss 1.65x, most of it recoverable [31].
Measured: 0.0% at concurrency 48 (`j-72a72abb-8795-4352-b853` on the mean of three fcfs runs) and -4.9% at 64
(`j-c44f9a88-5195-449d-b274`) [33]. The measured lockstep loss is 1.31x, not 1.65x, because a request's chunks run
back to back with similar contexts. Why no gain: 76% of prefill tokens are long runs of 4,096-token chunks of single
cold requests, which no reordering between requests can interleave [34]. The first version crashed the prefill
(`j-f6e132a7-43ce-4bf8-965d`): its aging guard used a per-process clock, the 8 ranks formed different batches, and
the write-back cache asserted [32]. The switch stays in the tree, off.

**S7. Cost-equalized chunking** (smaller chunks at high context so all batches cost the same). Simulated only:
slower under all three cost models, +0.1% to +35% prefill time [39]. The mechanism already exists in the tree
(`StepCostModel`, `SGLANG_TPU_PP_CHUNK_SLACK`) and its authors turned it off for the same reason. Why: a split adds
a tick, every tick pays the per-step part, and high-context batches come in runs, so there is little to equalize.
Do not retry with another slack value.

**S8. 8192-token prefill chunks.** Expected: 10% or more prefill tokens per second, from the expert microbench
(20% cheaper per token at 8192 rows [38]). Measured at concurrency 48 (`j-dfacb535-0e51-4248-bbc6`): throughput
22,406 against 24,485 (-8.5%), mean TTFT +35%, median TTFT +60%, prefill tokens per second +7% (inside the
run-to-run range) [42]. Why: requests with a small uncached tail wait behind ticks twice as long. The planned
expert tiles for 8192 rows were dropped with it.

**S9. Session header to the prefill.** Finding that held: the prefill's session cache was on but never received a
session id [8e]. Delivering the id made it worse: 15,740 against 17,021 (-7.5%), TTFT 16% worse
(`j-82c7b424-645e-4c96-8a30`) [8e]. Why: header sessions are released only by `/close_session`, so finished
conversations stay protected, and with a session id every chunk leaves a window [8g]. The deferral switch
(`SGLANG_SESSION_ID_DEFERS_CHUNKS=1`) recovers the loss and gains nothing over sending no header [14].

**S10. Window share and evict order** (`SGLANG_HICACHE_SWA_HOST_FRACTION`,
`SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST`). Sessions off with evict-superseded-first: -0.5%
(`j-34b0a5ca-fd81-474f-b7df`) [8e]. Window share 0.30 with sessions off: +0.9% (`j-46cb0aff-1867-4899-b29a`) [14].
Both inside the 1% spread of that pair. The first test (`j-136ea185-c86d-4bf9-92d3`) was void: the switch is forced
off while the session cache is on, and a 60% window share shrank the full-KV pool [8b, 8e, 8f].

**S11. Let the prefill decode when idle.** Dropped without a run: ideal gain 20% to 30%, still under aggregated,
and a PP8 prefill cannot hold a second weight layout [11].

**S12. Concurrency above 48.** With the 76 GB pool, 56 is already past the knee: 24,123 at 103.7, TTFT 23.1 s
against 10.4 s at 48 (`j-285b8d6e-d404-47d8-8b7d`) [60]. Concurrency 64: 14,366 at 146.9 with 60 GB
(`j-041e1c17-468c-4726-91db`) [28] and 19,839 at 105.6 with 80 GB (`j-c0c11280-f7ff-46e6-97bc`) [43]. Concurrency
80 collapses: 9,230, mean TTFT 152 s (`j-ddf5b054-6999-4ef6-b578`) [61]. Why: at 64 the prefill computes 14,349
tokens per request against 6,116 at 48, because the live set no longer fits its host pool [34]. A decode cap at 64
only moves the point: cap 12 gives 19,393 at 121.9, cap 8 (76 GB) 16,984 at 167.5 [52]. Caps 16 and 12 sit under
the concurrency-48 points on both axes; cap 8 has the highest interactivity of any P/D point at 16,984.

Concurrency 52 was run after a model said +3.5% to +4.0% for it: 26,860 at 111.0 (`j-66dbfd95-3be7-4203-89ce`),
under the two runs at 48 on both axes. Requests per second did rise 3.7%; tokens per request fell 4.5%, because
more lanes start more trees in the hour and a young tree has a short context (M13). Concurrency 44 is under too:
25,842 at 125.4 (`j-9eb44374-88b3-46aa-b712`). 48 is the peak. Reopen if the benchmark's token accounting or the
timed duration changes.

## C. Cache and offload

**C1. "The prefix cache is too small" at concurrency 48: closed, then reopened by a regime change.** Closed in
entry 14: the bench log prints `Theoretical Prefix Cache Hit (%) 97.36` and the run reads 96.48%, so no cache can
gain more than 0.9 points; a 76 GB host pool gave +1.7% (`j-d6a71b96-588d-4c8c-9cd1`). That was with the v1 decode,
8-token verify and cap 8. With the v2 decode the same change gives 27,219 against 24,864, +9.5%
(`j-39b8b5fc-9b80-4346-875c`), and nothing at concurrency 32 and 40 (-0.4%, -0.1%) [60]. The saved logs show the
mechanism with the v2 decode: computed tokens per request 8.7K with 60 GB and 5.1K with 76 GB, prefill queue wait
6.0 s and 1.8 s ([PLAN.md](../../../musespark-optimization/PLAN.md), section 2). In entry 14 the v1 decode was the
bound, so the same saving could not show (my reading). Above 48 the pool matters more: 80 GB at
concurrency 64 is +38% over 60 GB [43]. Pool sizes: 76 GB is the largest that starts reliably (rule 10 in SKILL.md).

**C2. KV offload of the prefill to decode DRAM, concurrency 64.** Expected: 17K to 18K tok/s per chip, because the
prefill pool overflows there. Measured: 12,922 at 70.1 against 13,151 at 98.7 with the v1 decode
(`j-7c28e375-61e9-4aa2-9cf8` against `j-be801cbb-1d19-4f66-b69e`): -1.7% throughput, -29% interactivity [52]. With
the unified-branch v2 decode: 15,024 at 94.0 against 14,366 at 146.9 (`j-26051d61-9d94-4f52-8e48`): +4.6%, -36%
[55]. Why: the 36 GB stage store holds about three quarters of one copy of the live set and evicts 95% of what
lands before it is recalled; 79% of its offers were for prefixes the prefill still held, because the push threshold
(2,097,152 free tokens) is always true for an 8.06M-token pool [53]. Each recall lands a whole session in a full
pool and evicts another live one, so pool plus store behave like one pool of about 8M distinct tokens [59]. The
interactivity loss is the decode giving 36 GB of host memory to the store. A plain 80 GB prefill pool is better on
both axes. In November at concurrency 32 and 48 the offload cost 5% to 13% [50]. Reopen if the two pools can be
made to hold different sessions, or the decode host has memory to spare for a store several times larger.

**C3. Victim fix for the pipeline push path** (a stored branch becomes the next eviction victim; commit
`0faac4cbfa`, on the PR 2202 branch as `d378beba11`). Correct on TPU, no effect: 12,682 against 12,922, held share
of offers 76% against 79% (`j-c5057fcb-a90d-432b-8e04`) [54, 57]. Why: in a closed loop of 64 sessions the coldest
leaf belongs to a session whose next request is already queued, so it is live again before the pool evicts it.

**C4. Late push threshold** (524,288 tokens, 48 store pages per window page). 12,615 at 67.1 against 12,922 at 70.1
(`j-5be5e57b-583b-4bbc-9834`) [61]. No gain, dropped. The job was restarted by the cluster mid-run, so its prefill
log is partial.

**C5. Partial recall.** Tested on CPU only [58]. TPU run `j-1219b6b8-57f1-455a-845b` was submitted; its result is
not in the journal at entry 61. Expected by entry 59: within noise, because a missing session is missing whole.

**C6. Reading the cache figures.** The client's `Overall Usage Prompt Cache Read %` is the prefill's prefix hit
plus the decode's own reuse beyond it. With the offload on it fell from 94.3% to 87.2% while the prefill recomputed
the same amount (33.5M against 33.8M tokens): the decode's own host pool had been cut from 56 GB to 32 GB [58].
aiperf counts completed requests only, the server log counts all [43]. `Recompute diag` lines in the prefill log
are the direct measure of what the prefill recomputed.

## E. Engines and pipeline

**E1. TP megakernel prefill of the old submission tree** (`MUSE_PD_PREFILL_TP8`, `MUSE_PD_MK_PREFILL`, tree at
`341a163eaf`). Four probes to make it run, one full attempt. It computes 10,000 to 11,400 new tokens per second, no
faster than PP8, and the 600 s run gave 9,089 tok/s per chip (`j-261db35b-f3ff-4bc7-bf8c`) [2]. The branch's own
README already had it 2x to 3x slower than PP8 at every context [12]. This verdict does not cover the later SP + TP
program (E7).

**E2. The submission tree's own PP8 prefill.** Stalled in the first warm-up program every time: three attempts in
entry 13, one in entry 20, one on the unified branch in entry 52, each with different settings. The prefill pod
stays on the write-back branch.
Reopen only with someone who knows that tree's PP8 prefill.

**E3. A second prefill engine (2P1D).** By arithmetic 22.9K tok/s per chip on 12 chips, below the 1P1D point of the
time (24.9K) [35]. Not run. One prefill with two decodes [10] has no case while the decode is 73% used [35].

**E4. Two-host TP16 engine.** Kernel timings from another user's Anvil sweeps: 0.35x to 0.62x the per-chip speed of
a one-host TP8 engine [45]. It is a capacity tool, not a throughput lever.

**E5. Overlapping two programs on one device.** An attention call and a matmul loop launched from a second thread
take 60 and 59 ms alone and 120 ms together (`j-7f0abc1c-64c8-4923-92f5`) [37 addendum]. The device runs them one
after the other. Hiding the experts inside the attention needs one fused kernel.

**E6. Upstream main as the prefill tree.** `j-14edb17d-8812-49dd-9563` failed at start: main at `2cae993ed2` does
not run on the `muse-disagg` image, and main has no pipeline-prefill support for the offload [49, 50].

**E7. SP + TP megakernel prefill as the P/D prefill engine (open, not a detour yet).** Prepared in entry 47
(`repro/submktp.sh`), deleted before it produced a result at the owner's request. Do not submit it without the
owner's word. Asked again on 2026-12-03: not for now.

**E8. A megakernel for the PP stage.** Not the first lever: a PP stage has no cross-device traffic to hide and its
ops are large, so the fusable overhead is the 26 ms of small ops [36].

## A. Attention kernel

Serving kernel `RPAm-p256-b1-q256-k768-tr-spq-nm`, blocks `256:32:768:2` (query block : query compute chunk : key
block : prefetch buffers). Baseline per layer call at 30K / 172K / 580K context: 12.8 / 60.5 / 197.3 ms wall in the
cdk microbench (`j-c0f7bd7f-0dcb-4765-91f3`) [37]; 11.4 / 56.9 / 187.8 ms device time on Anvil
(`sweeps/20261203-040412-ce35`).

**A1. Block shapes.** All slower or not compiling. Times are per layer call at 172K context; the ratio is to the
baseline of the same tool (60.5 ms wall in the cdk microbench, 56.90 ms device on Anvil).

| change | time at 172K | ratio | source |
|---|---|---|---|
| query block 128 | 63.3 ms | 1.05x | `j-b1a13730-7e27-4879-98dc` [37] |
| key block 1536 | 96.7 ms | 1.60x | `j-653c3424-a956-48db-bc18` [37] |
| query compute chunk 64 | 181.0 ms | 2.99x | `j-f79335da-d09c-4813-9ab4` [37] |
| key chunk 128 / 384 inside the key block | 176.1 / 169.3 ms | 2.9x / 2.8x | [37 addendum] |
| key block 512 | 58.86 ms device | 1.03x | `sweeps/20261203-085537-8504` |
| key block 1280 | 93.15 ms device | 1.64x | `sweeps/20261203-085541-9b10` |
| key block 1024 | compiled, then hung a shared runner twice | | `sweeps/20261203-085539-6eda` |
| 3 prefetch buffers | does not compile: VMEM 65.62M of 63.94M | | `sweeps/20261203-085542-70a1` |
| query block 512 or 1024, rolled loop or not | does not compile: VMEM 98.42M and 186.42M of 63.94M | | [46] |

**A2. Fewer grid steps.** The kernel with no arithmetic in it is 25% of the time (15.4 of 60.4 ms) [44], which
looked like 7.7 to 11.5 ms to win with a larger query block. Two facts close it: the larger block does not fit VMEM
(88M more per 512 query rows) [46], and the key-block 512 against 768 comparison shows only 0.7 to 1.0 us of each
step is exposed, so the whole lever is worth 2.5 to 5.4 ms per tick. Reopen if the per-query-row VMEM is halved
first (for example an accumulator per KV head).

**A3. Exponentials on the vector ALU.** Every chunk on the ALU: 5.3x slower (`j-b858bc12-6191-47c0-b75d`) [37
addendum]. `SGLANG_TPU_RPA_VALU_EXP2_EVERY=2` is void at a 768-key block: the tile has one key chunk, so the
condition never fires [37 addendum]. A share of the chunks on the ALU is A7.

**A4. 16-bit score pops** (`SGLANG_TPU_RPA_S_BF16=1`). Does not compile: `'tpu.matmul' op Expected matmul acc to be
32-bit` [37 addendum]. Not available with this toolchain on this chip.

**A5. Accumulator rewrite.** Refuted before it was written: writing the accumulator without reading it changes
nothing (`j-6c5cb71c-43f5-4aa1-b3dc`, 0.2%) [44].

**A6. What binds the tile.** Ablations: no QK matmul -38.5%, no exp -8.2%, PV with 8 output rows -8.4% [37
addendum]. In the schedule dump of the serving kernel, the score pops of one matmul unit and the exp unit both run
at a fixed cadence with no gaps for about 98% of the tile; the other matmul unit (PV) is about 60% busy. So a change
that relieves only one of the two gains nothing. The summary occupancy in the result file reads 28% for the exp
unit and 48% for pops on the same kernel: it averages over the whole compiled program (rule 16 in SKILL.md).

**A7. Reordering the tile (round 4, compile-only, `sweeps/20261203-204747-bc61`).** A stand-alone kernel with the
tile's compute core (QK matmul, exp, PV matmul, accumulate) for 32 chunks, fully unrolled. Its served-order variant
is 2% longer per chunk than the real tile, so relative changes carry over. Prediction: 15% to 20% shorter.
Result, schedule length per chunk with the served order as 1.00:

| variant | length |
|---|---|
| served order, compiler places the matmuls | 1.00 |
| exps of 1 chunk in 8 on the vector ALU, new bf16 polynomial | 1.09 |
| exps of 2 chunks in 8 on the ALU | 1.19 |
| exps of 1 chunk in 8 on the ALU, the tree's f32 cubic | 1.40 |
| QK issued 2 chunks ahead | 1.26 to 1.28 |
| QK issued 4 chunks ahead | 1.23 to 1.27 |
| explicit matmul-unit placement, QK 2 ahead | 1.23 to 1.31 |
| explicit matmul-unit placement, QK 3 ahead | 1.40 to 1.54 |

Why: one chunk's scores need more vector registers than the core has, so any score produced ahead of its use is
stored to memory and loaded back (3x to 11x more spill stores). The served kernel is fast because a score goes
from the matmul unit through the exp into the other matmul unit without ever resting. And a chunk whose exps run
on the ALU needs more ALU slots per cycle than the core has, so it costs about 1.75 chunks. By-products that held:
issuing QK ahead does make the compiler split the QK pops evenly over both matmul units; explicit
`pltpu.matmul_*` placement compiles with e4m3 operands.

**A8. QK on both matmul units alone (round 3, compile-only, `sweeps/20261203-100336-687b`).** With nothing else
competing, the compiler's own placement is the shortest: explicit alternating placement is 6% longer, everything
on one unit 2.0x longer, bf16 operands 1.9x longer than e4m3. It proves both units can pop in parallel. It gains
nothing in the tile, where the exp unit is just as full (A6).

**A9. bf16 exp2 polynomial for the ALU.** `exp2(x) = (c0 + f (c1 + f c2)) * 2^r` with `r` the rounded integer part
and bf16 constants 1.0, 0.703125, 0.2392578125 is within 1 bf16 ulp of the correctly rounded result for every bf16
input in [-64, 63] (max relative error 0.55%, rms 0.07%). It needs fewer than half the vector instructions of the
tree's f32 cubic and is still too slow (A7). Check script: [exp2_bf16_check.py](../anvil/exp2_bf16_check.py).

**A10. The one design left (paper only).** QK and PV interleaved on both matmul units in key blocks of 256, ALU
exps spread per register instead of per chunk. On paper all four tight resources sit between 78% and 100%; the
floor is 22% under the served tile (24 ms per tick). My estimate if it works: 5 to 14 ms per tick; odds about one
in four; then the port into the real kernel still meets the code-size limit. Run a compile-only probe before
anything else, and ask the megakernel author first.

## X. Expert kernel

Serving: stock Pallas `gmm_v2`, W4A16 (fp4 weights unpacked, cast to bf16 and scaled in VMEM for every tile, then a
bf16 matmul), tiles (192, 4096, 2048), all 256 experts on the device. Baseline at uniform / skew 0.5 routing: gmm1
3.78 / 4.38 ms, gmm2 2.03 / 2.34 ms in the cdk microbench (`j-93db358c-973c-4a3b-9539`) [38]; 3.688 / 4.370 and
1.944 / 2.299 ms device time on Anvil (`sweeps/20261203-040421-106e`). Serving sits between skew 0.5 and 1.0 [38].

The table gives the change in time per call, gmm1 / gmm2, against the serving kernel of the same tool (at skew 0.5
unless noted). Plus is slower.

| # | change | time, gmm1 / gmm2 | source |
|---|---|---|---|
| X1 | tile_m 256 | +18% / +17% | `j-d56e33b5-bf31-409a-a4ff` [38] |
| X2 | tile_m 128 | +55% / +47% | `j-c7ccfda2-058f-4301-9513` [38] |
| X3 | tile_n 1024 | +9% / +14% | `j-6fca526b-f92d-407c-940b` [38] |
| X4 | fp4 widened through e4m3 before bf16 | +9% / +4% | `j-18990aed-b99a-472b-9647` [38] |
| X5 | matmul on 96 or 144 rows when the tile holds no more | +8% / +7% | `j-41d56918-caa9-4d3c-aee4` [38] |
| X6 | f32 block scales instead of bf16 pairs | -2% / -1%, inside the spread; +1.6 GB HBM per layer | `j-bd989ae8-c9fe-4974-9eb4` [38] |
| X7 | weights stored as bf16 (bound check) | +56% / +42% at uniform routing | round 1, mode 1 |
| X8 | W4A8 with block-256 scales (open, see below) | uniform +9.5% / +8.5%; skew 0.5 -2.7% / -3.2% | round 1, mode 2 |
| X9 | fp4 requantized to e4m3 in VMEM, row scale, tile_n 2048 | +4% to +5%; rms error 5.2% / 3.6% (serving 0.17%) | round 2, `sweeps/20261203-085544-6166` |
| X10 | the same with 512-wide activation blocks, or tile_n 1024 | +13% to +33% | round 2 |

What the table says:

- The cost is per expert tile, not per row: 2,048 tokens cost the same as 4,096 [38]. Giving the matmul unit fewer
  rows (X2, X5) is slower.
- The matmul unit is not the limit. In the e4m3 variants (read for the tile_n 1024 ones) its occupancy fell to 33%
  to 37% while the vector unit stayed at 82% to 85%: unpacking fp4 and multiplying by the scale remain, and the
  requantization adds a step.
- Weight traffic is the limit once the conversion is removed (X7).
- X8 is not settled. It is slower at uniform routing and faster at skew 0.5 (1.3 ms per tick there), and serving
  sits between skew 0.5 and 1.0, where it was not measured. Its device time includes a copy of 0.14 and 0.08 ms
  that the serving kernel does not have; the kernel alone is 6% faster at skew 0.5. It changes numerics; the
  decode pod already serves block-256 experts [19, 24]. Settled in round 6 (`sweeps/20261204-101423-0e8d`):
  at skew 0.5 / 0.7 / 1.0 it is 2.5% / 2.5% / 0.9% faster for gmm1 and 3.2% / 3.2% / 1.5% for gmm2 (3.7% to
  6.6% without the copy). That is 0.65 to 3.4 ms per tick, under +0.2% on the curve. Not pursued.
- X9 was predicted 16% faster from a borrowed figure (M2).

**X11. 8192-row chunks** are 20% cheaper per token in the microbench (10.70 against 13.44 ms for two 4096 chunks)
and lose in serving (S8) [38, 42].

**X12.** `repro/prefill-tree.gmm-experiments.patch` holds X4 and X5 and moves the default weight load into a
helper that was not re-run. Do not apply it to a serving tree [38].

Reopen the expert kernel only with a design that removes the per-tile unpack and scale from the vector unit (for
example weights that stream past fixed tokens; untested), not with another dtype or tile size.

## D. Dense and small ops

**D1. What serving runs.** In the PP8 prefill the qkv, gate, o, pre_expert and post_expert projections are plain
bf16 x bf16 linears (`quant_config=None` in `sglang_tpu/models/muse_spark.py`). The bf16-activation x fp8-weight
path belongs to the megakernel. `TpuFp8LinearMethod` quantizes weights only and falls back to bf16 above 64 rows.
A full W8A8 path with no row limit exists as `fp8_linear.apply_tpu_fp8_linear`. The megakernel v2 README lists
fp8 x fp8 dense dots (e4m3 activations with a row scale) as its target: its SP prefill follows it, its decode and
TP prefill have not adopted it.

**D2. fp8 activations for the dense projections (the one kernel-side item that measured faster).**

| projection | bf16 x bf16, as served | fp8 x fp8 | speed-up | rms error | worst row |
|---|---|---|---|---|---|
| qkv, 8192 to 10240 | 0.795 ms | 0.442 ms | 1.80x | 3.8% | 5.8% |
| gate and o, 8192 to 8192 | 0.670 ms | 0.365 ms | 1.84x | 3.8% | 5.4% |
| pre_expert, 8192 to 4096 | 0.338 ms | 0.213 ms | 1.59x | 3.8% | 5.6% |
| post_expert, 4096 to 8192 | 0.350 ms | 0.199 ms | 1.76x | 3.8% | 5.5% |

Round 5, torch_tpu path, 4,096 rows, device time, `sweeps/20261204-013421-fb8e`. The bf16 column matches the
serving profile of entry 40 within 3% to 6%. The error is against the bf16 path and includes the weight rounding;
weights are random Gaussian, so real weights still need an accuracy run. Per tick of 7 or 8 layers: 8.7 to 9.9 ms
for all five projections, 6.7 to 7.7 ms for qkv, gate and o. On the curve that is about +0.5% to +0.8% at the best
point by the first estimate and +0.2% to +0.7% by the plan's version 2.3, where the prefill is not saturated
([PLAN.md](../../../musespark-optimization/PLAN.md), section 8.5). The JAX probe
of round 3
(`sweeps/20261203-100338-87a5`) had 1.81x and 1.71x with 2.6% rms from the activations alone.

Mistake on the way: the first report used the mixed path as the baseline and said 2.0x to 2.2x (M3).

**D3. Serving patch.** [prefill-tree.dense-w8a8.patch](../patches/prefill-tree.dense-w8a8.patch): switch
`SGLANG_TPU_MUSE_DENSE_W8A8` (comma list of qkv, gate, o, pre_expert, post_expert, or all; empty keeps bf16) and
`SGLANG_TPU_MUSE_DENSE_W8A8_DROP_BF16`. It installs a W8A8 method on the stage's linears before the KV pool is
sized. Each converted linear keeps an extra fp8 weight copy unless the bf16 one is dropped. Never run on a TPU.
Order of tests: the accuracy gate ([accuracy-gate.md](../../../musespark-optimization/accuracy-gate.md); not run
yet), then a serving A/B read from the dense op time.

**D4. Small ops.** 8 to 10 ms of a tick are avoidable in three changes (fold the per-slot norm scale into the slot
weight, gather into expert order inside the gmm, let the attention kernel take the model's q/k/v layout), each
below the noise of a serving run. A one-stage bench is needed to measure them and does not exist [40].

**D5. Window attention block shapes.** Against the serving shape `128:512` (1.70 ms per 4,096 rows): `128:256` takes
4% more time, `128:1024` 7%, `256:512` 32%; `512:512` does not compile (95.9M of 63.9M VMEM). The serving shape is
the best tried [40].

## K. Decode kernel (short; the decode is not the bound today)

- "A running request costs its KV read": wrong. At 6 requests the experts are 13.0 ms of a 23.2 ms step [6]; inside
  the attention, KV wait is 0.05 of 6.9 ms [6h].
- Stream halving above 96 rows, fp8 queries, fp8 probabilities: all within 1% to 2% [6e, 6f].
- The decode microbench with random weights reads the expert part about 1.8x too high, because random weights
  route uniformly. Use it for relative changes only [6d].
- The 4-token plan on 24 and 48 rows: 1.03x and 1.075x in the microbench, not run end to end [25]. On Anvil
  (62 layers, device time, `sweeps/20261204-101425-4b35`): 5.0% to 6.7% faster at 24 rows, 3.9% to 5.4% at 48.
  About +0.4% on the curve. Outputs on 6 layers (round 7): the served plan against itself 0; the q4 plan
  against the served plan 1.83 at 24 rows and 2.15 at 48 rows on the hidden output (worst row), 0.31 and 0.22
  on the captured features. The plan is not bit-exact by design (fp8 queries and keys). Not to be served
  before the megakernel's author has looked, or before the same check at 16 and 32 rows (round 8) shows the
  same size where the plan is already served.
- The per-layer hoist of the global chunk loops (`SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS=64`; v2 ships it
  off [6c]): no effect on Anvil at 48 and 64 rows, +0.4% and 0.0% against the same-round base (round 7,
  two runs each). Closed.
- Measured per program from the pods' launch log (2026-12-06): at 16 requests the verify program with the
  megakernel is 20.7 ms, the draft model's forward 2.9 ms, the programs of a step 24.0 ms. The mean step at the
  cap is 26.6 to 26.8 ms at 48 lanes, 26.8 to 27.4 at 52, 27.7 to 27.8 at 56: the device is idle or the step's
  first program waits, around batch changes. Anvil measured the megakernel at 16.8 ms (131K context), about 15%
  low, on synthetic weights whose routing was fitted at 48 rows. See
  [DECODE.md](../../../musespark-optimization/DECODE.md); two earlier readings were wrong (M17, M19).
- The decode runs a host KV cache of its own, inherited from the aggregated configuration: 56 GB per rank,
  write-through, so the pages a request brings are copied to the host when it is taken in. It is one of two
  candidates for the wait after an admission (the other: arriving KV and the premapped buffer); neither is
  shown. DECODE.md section 10 has a run for each.
- Not the cause of slow decode steps: the KV free fence's device syncs (under 0.4 s per hour over all ranks),
  retraction (0 in every run), arriving KV slowing the megakernel (its program's median is the same at 48, 52
  and 56 lanes).
- Acceptance is pinned to the golden length of the verify width in these runs (`SGLANG_SIMULATE_ACC_LEN`), so
  the acceptance rule and the draft's quality do not move the curve. The verify width does, and 4 is at the
  optimum at 16 requests.

## M. Wrong predictions, and the step each one missed

| # | prediction | measured | the step that was wrong |
|---|---|---|---|
| M1 | attention reorder 15% to 20% shorter | 9.5% to 54% longer (A7) | Counted what each unit can do per cycle. Never asked where the scores wait. |
| M2 | expert e4m3 requant 16% faster | 4% to 5% slower (X9) | Took "~24% faster per gmm" from the megakernel README, measured on its own path, as valid for PP8's W4A16. |
| M3 | dense fp8 2.0x to 2.2x | 1.7x to 1.8x (D2) | Did not read the serving code for the baseline. |
| M4 | fewer grid steps worth 7 to 11 ms | 2.5 to 5.4 ms (A2) | Took empty-loop time as savings. |
| M5 | QK on both matmul units 1.26x | no gain alone (A6, A8) | Read the exp unit as half idle from an op count. |
| M6 | "configuration levers are exhausted" | 76 GB pool +9.5% (C1) | Carried a "no effect" from the v1-decode regime into the v2-decode regime. |
| M7 | cache restored at concurrency 64 gives 26.6K to 33.8K | 19,839 [43] | Assumed spare prefill capacity that no run had shown. |
| M8 | lockstep loss 1.65x, ordering recovers it | 1.31x, ordering 0.0% (S6) | One batch per request in the model; a request is about 2.5 batches. |
| M9 | "the decode is half used" | 73% used [35] | Used the mean number of running requests instead of output tokens. |
| M10 | dense fp8 worth 3.5% to 4% | +0.2% to +0.7% on the curve (PLAN.md, section 8.5) | Gave its share of the tick as the gain. Never asked where a request waits. |
| M11 | "the prefill is the bottleneck" at the 76 GB point | prefill with gaps 14% of the time, decode at its cap 32% of the time | Carried the 60 GB regime forward without re-reading the logs. |
| M12 | decode step -5% is +3.2%; "8 of the 10.4 s to first token are hand-over" (plan version 2) | +2.5%; 7.7 s to landing, and the release wait comes after it (version 2.1) | Fitted a fixed think time per run and checked the model with that same input. The table already showed it falling with load. |

| M13 | 52 lanes: +3.5% to +4.0% (plan version 2.1, its largest item) | -1.0%: 26,860 at 111.0 (S12) | The model gives requests per second; multiplied by a fixed number of tokens per request. The plan's own table had it falling from 166K at 32 lanes to 149K at 48. |
| M14 | "the batch trace says 2,214 new tokens per request and the first stage launches new work 32% of the time; launching waiting requests in the rest is worth up to +3.5%" (plan version 2.2) | the trace holds no token counts, every line is a real batch, and the lever does not exist (version 2.3) | Read the trace by its header, not by the code that writes it: a line is written when a batch is done and shows the request's newest chunk. Its numbers contradicted the log and the client, which agreed, and those two were thrown out. |
| M15 | "a buffered stage hand-off needs a transport torch_tpu does not have" (journal 27, repeated in this skill) | the tree has it behind a switch since before the first run, and the image meets its stated versions | Took a docstring's word (`pp_wave.py`) and did not search the tree. |
| M16 | "the finished runs are on the VM and cannot be read from here" | they were in the job bucket, readable | Said without trying the read path. |
| M17 | "the megakernel is two thirds of a decode step; 6.6 to 9.6 ms at the cap are unmeasured, perhaps the hand-over of new requests" (plan addenda of 2026-12-04) | the megakernel is about 83%; the unmeasured part was the megakernel itself, slower in serving than on Anvil (DECODE.md) | Used a number measured on synthetic weights for size (step 3). This file already said such a benchmark misreads the experts, and the journal had two traces with the megakernel at 87% of the device step (step 14). |
| M18 | "early close of the transfer: up to +1.7%" (plan 8.2), then "+2.2% to +2.6% if the first token comes at 8 s" (2026-12-06, before the run); "buffered hand-off: about +3%"; "both: +3.5% to +4.4%" | early close +4.8% (28,610 at 113.5, `j-36374c3f-5861-4fb2-8fb8`); buffered hand-off -1.2%; both +1.1% (journal 68) | The transfer was sized from an estimate (1.3 s) that P1 later measured at 2.2 to 2.7 s (step 2), and the decode-queue part of the model, fitted on one run, takes back too much (step 12). The decode state it forecast (12.5 to 13 running, 40% to 50% at the cap) did hold: 12.6 and 46%. |
| M19 | "the decode pod is limited by its chips, idle 3% to 12%"; "taking in handed-over requests does not lengthen a step"; "a 600 s profiling job is needed to split the step" (DECODE.md, first version) | at the cap the device idles or waits 10% to 14% of the time; an admission costs 18 to 30 ms idle and, after 6% to 30% of them, a wait of 100 to 150 ms; the split was readable from the pods' logs in Cloud Logging without a run | Read a flat utilization metric as "busy" without knowing what it counts (step 8), compared medians where the cost sits in the mean and the tail, and asked for a run before trying every read path (step 14). |
| M20 | early close at 52 lanes "28.0K to 29.5K at p90 110 to 113", at 56 lanes "25.3K to 27.7K at 103 to 106", at 40 lanes cap 12 "26.1K to 26.5K" (written before journal 69) | 27,278 at 104.9; 24,859 at 102.0; 25,558 at 138.2. The five other points of the same forecast held | Let the decode absorb the earlier arrivals at the step of 48 lanes. Where it is at the cap more than half the time its mean step is longer and its tail more (steps 5 and 6: where does a request wait, at peak). |

The evidence against M1 and M2 was already in hand when they were made. The kernel's own comment says the tile
streams in key chunks "so a chunk's scores and probabilities never leave vregs" (`transposed.py`). For M2: the
tile table's own comment says W4A16 is bound by the per-tile dequant on the vector unit [38], so a change that only
relieves the matmul unit had no reason to help, and round 1 had W4A8 within a few percent of serving either way.

What held: quantities that follow from one rule (a VMEM overflow, the probe matching the real tile, the dense
speed-up of round 5). What failed: anything that needed the compiler to rearrange a whole tile, and anything built
on a number from another baseline.

The journal keeps its own list under "Mistakes worth keeping" and in entries 18, 30 and 35.

## T. Tooling pitfalls (cdk ones are in the cdk-gsc skill; Anvil ones in [anvil.md](anvil.md))

- A 600 s run has a cold prefix cache; use it for traces and smoke tests, never as a curve point.
- A result published with `exit=1` (a run cut short) looks like a point on the dash. Check the bench log.
- A job still running when a booking window ends is restarted from zero.
- The xprof device tracer keeps the first 3 to 4 s. Use rank PP-0 and few steps [16, 27].
- Saved gsc server logs are samples: 39% to 91% of the timed hour in the runs of entries 24 to 61. Ratios and means
  are usable; totals must be scaled by the coverage (`musespark-optimization/analysis/regime.py`) [18].
- A `Prefill batch` log line and a line of the batch trace are written when the batch's result is processed, not
  when it is launched. A trace entry is the request's state at that moment: its newest chunk, not the chunk this
  batch computed (M14). `musespark-optimization/analysis/stagejoin.py` has the reading.
- A deleted job's results are still in `gs://cloud-devkit/jobs/<job>/`
  (`musespark-optimization/analysis/fetch_results.py`).
- The pods' whole output is in Cloud Logging while it is retained, including the runtime's line for every
  program launch and completion (the recipe sets `TPU_VMODULE`). `musespark-optimization/analysis/podlog.py`
  reads it. It lacks stretches of about 22 s, 60 to 290 per hour: two `Decode batch` lines around one show more
  tokens than the cap allows in 40 forwards.
- A `Decode batch` line is one per 40 forwards. Running x accept length / throughput is the mean step of the
  interval; a median over such lines hides stalls. With the entry timestamps from Cloud Logging, wall time over
  40 is the true mean (`stepmean.py`).
- `autofin.sh` exits on the first failed job: run one per job [26].
- A kill loop built on `pgrep -f <pattern>` matched its own shell. Kill collectors by pid [29].
- The bench downloads its dataset on every run and can fail on a Hugging Face 429 [29 addendum].
- Named megakernel regions and the extra libtpu flag invalidate the compile cache; start-up is longer.
- ADC expires about once a day on every machine involved.
