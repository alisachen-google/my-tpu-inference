# Muse Spark P/D decode: where a step goes and what can move it

Second version, 2026-12-06 13:30 PST. The first version (04:50 PST the same day) derived the split of a step
from medians, two old traces and a utilization metric. This one measures it. Cloud Logging keeps the serving
pods' whole logs, and the recipe has the runtime log every program launch and completion, so each run already
carries a per-program trace of its decode.

Sources: those logs for 18 runs of 2026-12-03 and 2026-12-06 (read-only; nothing was run for this document), the
saved decode logs of 22 runs ([logs](../benchmarks/2026-12-01-musespark-pd-perf-analysis/logs)), two decode
xprofs of 2026-12-01, Anvil rounds 6 and 7, and the decode branch `musespark-pd-decode-mkv2` at `bae77fb4ff`.
Scripts and outputs are in [analysis/](analysis/); section 12 has the commands.

**Requests to whoever submits cdk jobs are in section 10:** three runs that change one setting each, and one
host profile.

## 1. Answer first

1. **At 16 running requests the programs of a step take 24.0 ms:** the verify program with the megakernel 20.7
   ms, the draft model forward 2.9 ms, the draft KV write 0.3 ms, everything else 0.1 ms. Measured per program on
   one device (section 4).
2. **The mean step at the cap is longer: 26.6 to 26.8 ms at 48 lanes, 26.8 to 27.4 at 52, 27.7 to 27.8 at 56.**
   The 2.7 to 3.9 ms on top (10% to 14%) are not program time. The device has nothing queued, or the first
   program of a step waits (section 5).
3. **Nearly all of it happens where the batch changes.** Taking in a request leaves the device idle for 18 to 30
   ms. After 6% to 30% of the admissions (more at higher load) the next step's first program then takes 100 to
   150 ms on average, up to 1 s, instead of 0.04 ms. A request that leaves costs 7 ms, about twice.
4. **p90 interactivity is the accept length over the mean step at the cap.** 3.06 tokens per 26.6 to 26.8 ms is
   114.0 to 114.9 per second; the seven 48-lane runs published 113.5 to 117.1. At 52 and 56 lanes the published
   value is 3% to 7% under it: the slow stretches there are bunched, so the slowest tenth of the requests gets
   more than its share.
5. **What the first version had wrong.** (a) "The decode pod is limited by its chips, idle 3% to 12%": at the
   cap it waits 10% to 14% of the time, and the duty-cycle metric I leaned on does not show it. (b) "Taking in
   handed-over requests does not lengthen a step": I read that off medians; the mean shows the cost. (c) Draft
   forward 2.2 ms: it is 2.9 ms. The megakernel estimate held in its 12%-idle variant (19.5 ms; the verify
   program measures 20.7 ms, of which the megakernel is about 19.6).
6. **Ruled out by the logs:** waits of the KV free fence (under 0.4 s per hour over all ranks), retraction (none
   in any run), and arriving KV slowing the megakernel (the verify program's median is 18.9 to 19.9 ms in all
   four sampled runs).
7. **Not known:** what the first program waits for after an admission, and what the host does in the 18 to 30 ms
   before it. Two candidates for the wait have a setting each: the premapped buffer, and the write-through host
   KV cache that the decode inherits from the aggregated configuration (section 5).
8. Unchanged from the first version: no untried decode switch with a large effect was found; acceptance is
   pinned to the golden lengths, so draft quality and the acceptance rule do not move the curve; Anvil's
   megakernel times are low at 16 requests (section 8).

## 2. Step time by running requests

`stepfit.py` over 19,441 logged steps of 19 runs with megakernel v2 and 4-token verify. A step is running
requests x accept length / generation throughput of a `Decode batch` line. One line covers 40 forwards, so these
are medians of 40-forward means and contain the usual cost of batch changes.

| running requests | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| megakernel rows | 8 | 8 | 16 | 16 | 24 | 24 | 32 | 32 |
| step, median ms | 8.06 | 8.39 | 9.40 | 10.70 | 12.51 | 13.76 | 15.08 | 16.59 |

| running requests | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| megakernel rows | 48 | 48 | 48 | 48 | 64 | 64 | 64 | 64 |
| step, median ms | 18.45 | 19.73 | 20.92 | 22.05 | 23.28 | 24.38 | 25.27 | 26.18 |

- The megakernel is built for 8, 16, 24, 32, 48 and 64 rows (`Muse megakernel built` lines). The launch log
  shows up to 13 verify programs in one run, one per padded batch size; the largest serves 13 to 16 requests.
  How the others map to request counts is not checked.
- The step grows by 1.0 to 1.3 ms per request also inside one row size. Rows are padded, requests are not.
- The median at a given count is the same at every load: at 16 requests 25.5 to 26.9 ms in the runs with 32 to
  64 lanes. The first version concluded from this that taking in requests costs nothing. The median hides the
  cost; the mean at the cap rises with load (section 5).

## 3. What runs in a step

Read in `sglang_tpu/experimental/speculative/base_spec_worker.py` (the worker the Muse configs select). One step
is: pick the verify rows, run the draft model over one block per request, run the target over the block (the
megakernel, then the head), accept, write the target's features into the draft's KV. The scheduler launches the
next step while the last result is still being processed.

In the launch log a step is, in order: `spec_ops_L177_*` (one small program that picks the verify rows and
builds the draft inputs), `unquant_L466_*` (draft forward), `dflash2_L155_*`, `unquant_L466_*` (the verify
program: megakernel, head, KV write), `spec_ops_L702_*` (accept), `dflash_L856_*` (draft KV write). A name is
module, source line and compile split. A batch change adds `tt_jit_*` tensor ops: `tt_jit_zeros` when rows are
added, `tt_jit_index` and `tt_jit_index_copy` when rows are re-indexed.

## 4. The step per program, measured in serving

The recipe sets `TPU_VMODULE` so that the runtime logs a line when a program is queued on a device (with the
number then in flight) and a line when it completes. Cloud Logging keeps them with nanosecond timestamps.
Programs on one device complete in the order they were queued, so each completion pairs with its launch.
`launchlog.py` takes, per program, completion minus the later of launch and previous completion as its time, and
launch minus previous completion, when positive, as device idle.

Limits: the timestamps are the log pipeline's (tens of microseconds of jitter); Cloud Logging lacks stretches
of about 22 s of these pods' lines (12% to 40% of an hour), which the scripts detect and skip; a sample is one
device and about a minute per run. A program that waits for an input counts as that program's time, so waits
show up as single programs far over their own median.

**One window of 10 s with 16 requests running** (`j-d2ea37df-10f2-485f-a9c4`, 48 lanes, early close, 377 steps):

| part | median ms | mean ms |
|---|---|---|
| verify program (megakernel, head, KV write) | 20.68 | 20.73 |
| draft model forward | 2.86 | 3.05 |
| draft KV write | 0.28 | 0.26 |
| pick rows and draft inputs (the step's first program) | 0.03 | 0.72 |
| accept and small ops | 0.05 | 0.11 |
| device idle | 0.00 | 1.58 |
| step | 23.95 | 26.44 |

**Ten windows of 6 s spread over the timed hour**, steps of the largest verify program (13 to 16 requests):

| run | steps | step median | step mean | verify program | draft forward | device idle | waiting programs |
|---|---|---|---|---|---|---|---|
| `j-d46d71ad-aba5-43a0-854a`, 48 lanes | 635 | 22.27 | 25.59 | 18.91 | 2.81 | 2.60 | 0.28 |
| `j-d2ea37df-10f2-485f-a9c4`, 48 lanes, early close | 1,257 | 23.40 | 27.44 | 19.86 | 2.85 | 2.86 | 0.93 |
| `j-52e299fb-78fa-40d8-95fa`, 52 lanes, early close | 1,383 | 23.02 | 28.28 | 19.64 | 2.85 | 2.51 | 2.41 |
| `j-e1a01523-b6ab-4a26-8824`, 56 lanes, early close | 1,296 | 23.08 | 27.16 | 19.52 | 2.87 | 1.89 | 1.90 |

Verify program and draft forward are medians; idle and waiting programs are means per step in ms. "Waiting
programs" is the time of programs over 5 times their own median plus 2 ms, beyond that median.

- The verify program takes the same time at every load. Its median over all sizes runs from 4.6 ms (smallest
  program) to 19.9 ms (largest).
- The step's mean is 15% to 23% over its median in these samples. Rare long events move a one-minute sample;
  the whole-hour figures are in section 5.

## 5. Where the device waits: batch changes

`launchlog.py` sorts steps by the small programs that ran before them. Same four samples, all batch sizes:

| run | admissions per s | device idle before, ms | followed by a wait | mean wait, ms | time lost | re-indexings per s | idle each, ms | time lost |
|---|---|---|---|---|---|---|---|---|
| 48 lanes | 1.42 | 18.2 | 6% | 102 | 3.5% | 3.16 | 7.5 | 2.4% |
| 48 lanes, early close | 1.44 | 22.7 | 12% | 109 | 5.1% | 3.11 | 7.5 | 2.3% |
| 52 lanes, early close | 1.11 | 22.6 | 21% | 152 | 6.0% | 2.93 | 6.8 | 2.0% |
| 56 lanes, early close | 1.05 | 30.0 | 30% | 140 | 7.6% | 2.47 | 7.0 | 1.7% |

An admission is a step with new rows built before it. A re-indexing follows a request that left: about 70% of
these steps fall within 100 ms of the client-side end of a request (the pod's HTTP lines and the client's
records agree on that), and there are about two per request. Steps with no change lose another 1.1% to 1.4% in gaps of
2 to 3 ms, mostly right after a change, while the host has not yet queued the next step ahead of the device.

**The wait after an admission.** "Followed by a wait" means the step's first program took over 20 ms. Over the
four samples that is 44 of 262 admissions (17%, mean 134 ms), none of 612 re-indexings, and 10 of 8,902 other
steps. The device has nothing else queued in front of it at that moment, so the program is waiting for an
input, not computing.

- Two admissions into a full batch with at most 6 requests in transfer (`j-d2ea37df-10f2-485f-a9c4`, 18:29:47
  UTC): all 8 devices wait 41 to 44 ms the first time and 138 to 155 ms the second.
- The batch going from 9 to 16 with 27 to 32 requests in transfer (`j-52e299fb-78fa-40d8-95fa`, 19:11:19 UTC):
  each device finishes the program at its own time, after 0.35, 0.49, 0.50, 0.51, 0.66, 0.75, 1.04 and 1.05 s.
  The draft forward, which has a reduce across ranks, then completes on all devices at once.

**The whole hour agrees** (`stepmean.py`: wall time between two `Decode batch` lines over 40 forwards is the
true mean step of that interval; intervals with the batch at the cap):

| run | lanes | early close | time at the cap | fast quartile, ms | mean, ms | p90, ms | 3.06 / mean, tok/s | published p90 |
|---|---|---|---|---|---|---|---|---|
| `j-9eb44374-88b3-46aa-b712` | 44 | no | 17% | 24.31 | 25.82 | 27.76 | 118.6 | 125.4 |
| `j-a98daa6e-4c25-4726-9f1e` | 44 | yes | 24% | 24.63 | 26.13 | 28.16 | 117.1 | 120.8 |
| `j-f94788f8-c036-492c-b6cb` | 44 | yes (`ec-fsb`) | 24% | 24.43 | 25.86 | 27.56 | 118.4 | 121.7 |
| `j-39b8b5fc-9b80-4346-875c` | 48 | no | 35% | 24.75 | 26.84 | 29.89 | 114.0 | 115.2 |
| `j-8f160f96-a4e0-4de6-933a` | 48 | no | 35% | 24.79 | 26.64 | 29.01 | 114.9 | 117.1 |
| `j-9bb64e84-77e2-4b12-a5bb` | 48 | no | 38% | 24.73 | 26.67 | 29.56 | 114.8 | 114.4 |
| `j-d46d71ad-aba5-43a0-854a` | 48 | no | 35% | 24.78 | 26.75 | 29.71 | 114.4 | 116.5 |
| `j-36374c3f-5861-4fb2-8fb8` | 48 | yes | 45% | 24.68 | 26.77 | 29.92 | 114.4 | 113.5 |
| `j-a03edb7e-31df-481b-b5b5` | 48 | yes | 41% | 24.72 | 26.67 | 29.81 | 114.8 | 114.3 |
| `j-d2ea37df-10f2-485f-a9c4` | 48 | yes | 44% | 24.72 | 26.79 | 30.13 | 114.3 | 113.5 |
| `j-c6b829a4-6e92-4383-ba80` | 48 | yes, and 4 transfer threads | 42% | 24.85 | 27.10 | 30.85 | 113.0 | 112.2 |
| `j-9c730190-fd47-4f69-9539` | 48 | yes (`ec-fsb`) | 52% | 24.74 | 26.91 | 30.17 | 113.7 | 110.8 |
| `j-ed53b189-2e5a-4e83-928e` | 48 | yes (`ec-fsb`) | 51% | 24.92 | 27.24 | 31.09 | 112.4 | 109.6 |
| `j-0936ac9e-3cfe-4aae-a515` | 48 | yes (`dec-stagelog`, 20 min) | 35% | 24.83 | 26.22 | 27.55 | 116.8 | 119.5 |
| `j-d978ff8d-1e3e-417d-9689` | 48 | yes (`dec-iterlog`, 20 min) | 33% | 24.91 | 25.84 | 27.68 | 118.6 | 118.6 |
| `j-b93926af-71fa-4b4c-95d4` | 48 | no (`mksptp-pd` prefill) | 22% | 24.47 | 26.37 | 28.49 | 116.1 | 117.5 |
| `j-66dbfd95-3be7-4203-89ce` | 52 | no | 49% | 24.86 | 26.81 | 30.15 | 114.2 | 111.0 |
| `j-52e299fb-78fa-40d8-95fa` | 52 | yes | 60% | 24.83 | 27.44 | 31.96 | 111.6 | 104.9 |
| `j-b65524d4-bffc-4166-9221` | 52 | yes (`dec-premap8`) | 62% | 24.77 | 27.71 | 33.92 | 110.5 | 102.0 |
| `j-285b8d6e-d404-47d8-8b7d` | 56 | no | 51% | 24.65 | 27.72 | 33.38 | 110.5 | 103.7 |
| `j-e1a01523-b6ab-4a26-8824` | 56 | yes | 54% | 24.72 | 27.80 | 34.16 | 110.2 | 102.0 |

- The fast quartile is the same everywhere; the mean and the tail grow with load.
- Early close did not change the step at the cap at 48 and 56 lanes. At 52 lanes the run with it has a mean
  2.3% longer (27.44 against 26.81 ms, one run each; the seven 48-lane runs span 0.8%). At every load it raised
  the time spent at the cap.
- The published p90 against the computed rate follows the time at the cap: at or above it (one run 0.3% under)
  when the decode is at the cap under 40% of the time, 0.4% to 0.8% under at 41% to 45%, and 3% to 7% under
  from 49% up.
- At the cap 12 runs the same holds at a shorter step: 48 lanes 22.42 ms mean (136.5 computed, 129.7
  published), 40 lanes 21.67 ms (141.2 and 138.2).

**Slow intervals go with KV arriving** (`poolstep.py`, 15,713 lines at 16 requests from 22 runs at 40 lanes and
more):

| state when the line was written | lines | step p50, ms | p90, ms | over 32 ms |
|---|---|---|---|---|
| under 15% of the pool pre-allocated for arriving requests | 6,870 | 25.81 | 28.85 | 4% |
| 35% and over | 2,215 | 26.73 | 38.72 | 22% |
| 0 to 6 requests in transfer | 6,907 | 25.70 | 29.20 | 5% |
| 15 and over | 2,849 | 26.88 | 37.16 | 18% |
| pool usage under 0.60 | 2,446 | 25.14 | 28.07 | 3% |
| pool usage 0.90 and over | 4,076 | 27.16 | 38.36 | 22% |
| decode queue empty | 1,673 | 26.86 | 32.70 | 11% |
| decode queue of 6 and more | 7,253 | 25.83 | 31.95 | 10% |

The three pool figures move together: space is pre-allocated for a request while its KV arrives. The decode
queue makes no difference.

**What it is not.** The KV free fence logs its device syncs: 88 to 528 per hour at 32 to 48 lanes, about 1,500
at 52 and 3,700 to 4,200 at 56, costing 7 to 369 ms per hour summed over the 8 ranks. `#retracted-req` is 0 in
every line of every run.

**What the first program waits for is not known.** Its fresh inputs are small tables uploaded from the host. My
guess is that these uploads sit behind bulk copies between host and device on the same rank. Two sources of
such copies are active at an admission:

- KV arriving for requests in transfer. The transfer README of the serving tree describes a stall of this kind
  for transfer builds that take their host staging from libtpu's premapped buffer.
- **The decode's own host KV cache.** The decode pod starts with `enable_hierarchical_cache=True`,
  `hicache_size=56` (GB per rank by the config's comment), `hicache_write_policy='write_through'` and
  `hicache_io_backend='raiden'` (its `server_args` line in the log). The configuration gives the decode role the
  host cache of the aggregated engine and turns its radix tree on for it (`agentic.py`, `agentx.py`). The
  config's comment on write-through: it "copies KV to the host once cached". A request is published to the tree
  when the decode takes it in (`process_prebuilt` calls `checkpoint_kv_cache`), so by my reading of the tree
  code the pages it brought start their copy to the host at that moment. A comment in the host pool code says host and device staging on TPU
  goes through the premapped buffer (4 GiB per rank here); whether that holds for the installed transfer build
  is the same open point as for arriving KV.

Both fit the data: waits only after admissions, more of them when more KV is arriving, each device ending at
its own time in the heavy case. Neither is shown to be the cause. I could not tie a wait to the size of the
request that was admitted: the logs do not name requests, and the client's first-token times do not line up
with the admission steps. Section 10 has two runs that separate the candidates.

## 6. Inside the programs: two older traces

`xstep.py` on rank 0 of two decode xprofs (`j-9324ce54-9c1c-48e8-8dc5`, `j-01fbc592-e567-4046-b51b`), both from
the write-back tree of 2026-12-01 with megakernel v1 and 8-token verify. They are the only view inside the
programs; the megakernel line is not today's kernel.

| per step, ms | 6 requests, 48 rows | 20 requests, 160 rows |
|---|---|---|
| megakernel op | 20.14 | 49.2 |
| rest of the verify program (head, one all-reduce, KV write) | 0.95 | 2.1 |
| draft model forward | 1.94 | 3.95 |
| draft KV write | 0.20 | 0.46 |
| small ops | 0.15 | 0.3 |

- The draft forward is about 830 small ops per step at 6 requests: 5 attention ops (0.65 ms together), 30 fp8
  linears (0.29 ms), about 70 fusions, about 170 copies, and small all-reduces. The verify program is 51 ops.
- These traces already showed gaps of 15 ms and 25 to 112 ms where the batch changed. The first version could
  not size them from captures of a quarter to one second; section 5 does.

## 7. The duty cycle did not show the waiting

Cloud Monitoring's `kubernetes.io/container/accelerator/duty_cycle` of the decode pod (`dutycycle.py`) reads
43.3 to 44.7 on the megakernel-v2 runs at every load and 44.0 to 45.9 on the runs of 2026-12-01. The first
version took the flat reading as proof that the device is the limit. The launch log shows the device idle or
waiting 7% to 14% of the time, growing with load, where this metric stays flat. It does not resolve the
question and should not be used for it.

## 8. The megakernel in serving against Anvil

| at 16 requests | ms |
|---|---|
| verify program in serving (megakernel, head, KV write), measured | 20.7 |
| megakernel alone, about (verify program minus the 1.1 ms the older traces give the rest) | 19.6 |
| Anvil, megakernel plus KV write, synthetic weights, 149K of context per request (round 6) | 17.2 |

- Serving is about 1.15 times Anvil at 16 requests. The first version's table gave 1.13 to 1.27 depending on
  the idle share it assumed; the 12% variant (19.5 ms) is the one that held.
- The journal found earlier that synthetic weights do not reproduce the experts' share [6d]. Anvil's routing
  bias was fitted at 48 rows. Other candidates: the mix of contexts, and sustained load.
- Round 8 (`sweeps/20261207-021015-757f`, `...021027-c5e5`) tried changing routing amplitude via
  `--env MUSE_ROUTE_AMP=0` and `0.016`, but both produced the exact same 7-digit runner checksum (`1.341028e+02`
  at 16 requests) as round 7 (`0.032`), proving `--env` did not affect runner `load_weights()`. Routing
  amplitude vs uniform routing in Anvil remains unmeasured until baked into the recipe or `init_inputs()`.
- On C1 accuracy: round 8 (`mk_accsrv`, `sweeps/20261207-021029-6640`) compared turning the q4 plan off at 16
  and 32 rows (where the pod already serves it) against the served plan on 6 layers and measured worst-row
  hidden diffs of `2.10` (16 rows) and `1.76` (32 rows), matching round 7's `1.83` (24 rows) and `2.15` (48 rows)
  on plan 1. So 24/48 rows match the baseline non-bit-exact q4 behavior already served at 16/32 rows; C1 itself
  is still only ~+0.4% and remains gated on owner/real-model review.

## 9. What can move the step

Ceilings are for p90 interactivity at the same load, from section 5's rule. In the model of PLAN.md section 7 a
step 10% shorter is also +4.5% throughput. None of the expected values is known before a measurement.

| lever | what is known | ceiling | state |
|---|---|---|---|
| megakernel | verify program 20.7 of 24.0 ms at 16 requests; its inside is not measured on v2 | the bulk | kernel work is its author's |
| draft model forward | 2.9 ms at 16 requests, about 830 small ops | +12% if it cost nothing | needs code; not started |
| device idle at batch changes | 7% to 10% of the time | +8% to +11% | scheduler code; profile first (section 10) |
| waits after admissions | 1% to 3% of the time at 48 lanes, 7% to 8.5% at 52 and 56 | +1% to +4% at 48 lanes, +8% to +9% at 52 and 56 | cause unknown; runs 1 and 2 of section 10 |
| tuned 4-token plan on 24 and 48 rows (C1) | megakernel 5% faster there on Anvil; 6-layer diff matches 16/32-row q4 baseline (round 8) | about +0.4% | low priority; awaits owner/real-model accuracy check |
| per-layer hoist of the global chunk loops | Anvil round 7: +0.4% and 0.0% | none | closed |
| own programs for 13 to 15 requests | they run the 16-request program | under +0.3% | not worth the compile time |
| verify width | 3, 4 and 5 rows within 2% per token on paper; only 4 has the tuned plan | none | closed on paper |
| acceptance rule, draft quality | acceptance is pinned to the golden length | none | closed |
| cap 14 at 48 lanes | model: 26.8K at p90 126 | a curve point | one serving run |

Prefill-side gains bring requests to the decode sooner. The decode is then at its cap more often, and the mean
step at the cap is what its slowest requests see.

### What journal entry 66 adds for the decode (2026-12-06)

Per-request stage durations of `j-716c2628-d912-4270-b6c6` and the transfer counters (the other session's work):

- The decode runs 16 requests and holds 21 to 25 more whose KV is arriving. Its transfer time (median 7.3 s)
  starts at pre-allocation, so the pool space of a request is held while the prefill still computes it.
- Journal 67 read the code: the decode matches its cached prefix and allocates only the suffix; the prefill
  still sends every page and the decode skips the prefix bytes. The transfer's latency does not depend on its
  bytes (2.5 to 2.9 s for 128 MB as for 1,392 MB).
- Decode queue under 1 ms and allocation wait 20 ms in the median.
- The first version left open whether arriving KV lengthens the megakernel. It does not (section 4). What it
  goes with is the wait after an admission (section 5).

### Early close of the pipeline transfer (journal 68 and 69)

`SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` on the prefill (B2 of PLAN.md 8.2), 76 GB. At 48 lanes and cap 16 three
runs give 28,610, 28,283 and 28,321 tok/s per chip, mean 28,405 at p90 113.8, against the baseline mean 27,294
at 115.8: +4.1%. It is the best point and now the recipe default. The decode in the first of them
(`j-36374c3f-5861-4fb2-8fb8`) against four baseline runs:

| | baseline, four runs | early close |
|---|---|---|
| first token, s | 10.0 to 10.9 | 8.43 |
| running requests, mean | 11.1 to 11.9 | 12.64 |
| time at the cap of 16 | 29% to 35% | 46% |
| requests in transfer | 10.4 to 12.0 | 8.1 |
| decode output, tok/s | 1,474 to 1,568 | 1,620 |

The buffered hand-off alone did nothing (`j-a832f7c1-6894-4491-b229`, 26,978) and with both switches the gain
was gone (`j-c10f4625-692a-4bf8-9321`, 27,591); journal 68 has that part.

Across the curve (journal 69), with my forecast written at 18:30 UTC before the results:

| lanes, cap | job | tok/s per chip | p90 | forecast | held |
|---|---|---|---|---|---|
| 48, 16 | `j-d2ea37df-10f2-485f-a9c4` | 28,283 | 113.5 | 28.2K to 28.8K at 112 to 116 | yes |
| 48, 16 | `j-a03edb7e-31df-481b-b5b5` | 28,321 | 114.3 | same | yes |
| 32, 16 | `j-17d2502f-06f8-4bfd-8ca6` | 24,517 | 152.7 | 24.2K to 24.9K at 150 to 160 | yes |
| 44, 16 | `j-a98daa6e-4c25-4726-9f1e` | 27,006 | 120.8 | 26.3K to 27.1K at 121 to 126 | yes; p90 0.2 under |
| 48, 12 | `j-160bfc56-8c2a-4568-a954` | 27,362 | 129.7 | 26.8K to 27.3K at 129 to 132 | 0.2% over |
| 52, 16 | `j-52e299fb-78fa-40d8-95fa` | 27,278 | 104.9 | 28.0K to 29.5K at 110 to 113 | no, too high |
| 56, 16 | `j-e1a01523-b6ab-4a26-8824` | 24,859 | 102.0 | 25.3K to 27.7K at 103 to 106 | no, too high |
| 40, 12 | `j-39941aea-7306-45ce-b477` | 25,558 | 138.2 | 26.1K to 26.5K at 136 to 142 | no, too high |

- The first run's forecast was low (+2.2% to +2.6% forecast, +4.8% measured): the model's decode feedback was
  too strong. Measured: +1.75% requests per second for each second saved before the decode queue.
- The three misses are at the points where the decode is at its cap more than half the time. I let it absorb
  the earlier arrivals at the step of 48 lanes. Section 5 shows why it cannot: the mean step at the cap rises
  from 26.7 to 27.4 and 27.8 ms and its tail more, and at 52 lanes early close itself added 2.3% to it.

### The offload runs: the decode is fuller, not slower (journal 67's open question)

Journal 67 asks why the decode slows when it receives offloaded pages: at 64 lanes p90 interactivity falls from
98.7 to 64 to 72 while throughput rises 6%. The decode logs of those runs (write-back tree on both pods, cap 16)
give the step by running requests:

| run | lanes | pushes | mean running | at 16 | step at 8 | at 12 | at 16, ms |
|---|---|---|---|---|---|---|---|
| `j-be801cbb-1d19-4f66-b69e` | 64 | off | 5.95 | 3% | 21.5 | 31.0 | 37.1 |
| `j-1219b6b8-57f1-455a-845b` | 64 | unbounded | 7.69 | 10% | 22.0 | 31.6 | 42.0 |
| `j-f1b7cb6f-e736-4688-b3c6` | 64 | unbounded | 7.43 | 9% | 21.6 | 31.4 | 40.0 |
| `j-20b1c9e6-b782-44ed-a9ba` | 64 | ahead 1,048,576 | 8.28 | 17% | 20.9 | 32.4 | 40.1 |
| `j-925d410d-5492-4842-8918` | 64 | ahead 524,288 | 8.74 | 19% | 22.7 | 28.0 | 36.8 |
| `j-0a39f4be-c623-484b-91bc` | 48 | off | 11.46 | 42% | | | 37.4 |
| `j-c00857e3-1954-4a2c-982d` | 48 | unbounded | 11.55 | 37% | 22.7 | 33.2 | 38.5 |

- The median step at a given request count is about the same with and without pushes up to 12 requests. At 16
  requests it is 8% to 13% longer in three of the five runs with pushes and within 3% in two.
- What changes is how full the decode is. With pushes at 64 lanes it holds 7.4 to 8.7 requests instead of 6.0
  and is at its cap 9% to 19% of the time instead of 3%, so the slowest tenth runs at the cap's rate.
- This decode (write-back tree) takes 37 ms at 16 requests where the megakernel-v2 decode takes 26 ms. An
  offload gain measured here is not yet a gain on the best curve.
- These are medians of a sampled log (250 to 790 lines per run). Section 5's method would give the means.

### Early close with four transfer-coordination threads on the decode (journal 70)

`j-c6b829a4-6e92-4383-ba80`: early close (now the prefill's default) and `SGLANG_RAIDEN_PIPELINE_COORD_WORKERS=4`
on the decode, 48 lanes, cap 16, 76 GB: 27,658 tok/s per chip at p90 112.2, first token 9.67 s. Against early
close alone (mean of three: 28,405 at 113.8, first token 8.4 to 9.0 s) that is -2.6% and about one second more
to the first token. Journal 70 closes the switch; what follows is the decode's side of the run, read from Cloud
Logging.

- On the decode the mean step at the cap is 27.10 ms against 26.67 to 26.79 ms, +1.4%, and p90 follows it
  (113.0 computed, 112.2 published). Time at the cap 42%, the same.
- The sample of its launch log shows the same admissions as the other 48-lane runs: 12 ms idle before, 13% of
  them followed by a wait of 102 ms on average. So the extra second is not on the decode's step.
- Journal 70 also has: eight threads (`j-297f2286-9de4-42d8-a7b3`) gave no result, and two runs with
  `SGLANG_RAIDEN_PIPELINE_EARLY_PARTS=1` crashed in the prefill a few minutes in.

### The decode's share of the bootstrap (diagnostic run of 2026-12-07, journal entry not out yet)

`j-221f244a-9f24-488b-8e93` (48 lanes, early close, 20 minutes) logs, per request on the prefill, the time from
arrival to local readiness, which is the hand-shake with the decode, and from there to consensus. Read from the
prefill pod's log in Cloud Logging, rank 0, 1,819 requests of the timed 20 minutes:

| | mean | median | p90 | p99 |
|---|---|---|---|---|
| arrival to local readiness (hand-shake with the decode), s | 0.14 | 0.08 | 0.34 | 0.67 |
| readiness to consensus (always 7 iterations), s | 1.63 | 1.50 | 2.93 | 4.71 |
| bootstrap, s | 1.77 | 1.64 | 3.11 | 5.52 |

- The decode answers at once for 44% of the requests and takes over 0.5 s for 2.5%. The hand-shake is 8% of the
  bootstrap. The decode's waits at admissions are not what the bootstrap waits for.
- My forecast, written before the result: hand-shake median under 150 ms, the bulk (1.3 s or more) between
  readiness and consensus. Held.
- The decode in this run: at the cap 35% of the time, mean step there 26.16 ms; 3.06 over it is 117.0, published
  p90 117.8. The rule of section 5 held on a second run it was not fitted on.

### Runs of 2026-12-06 with the decode unchanged

| job | prefill change | tok/s per chip | p90 interactivity | first token, s |
|---|---|---|---|---|
| `j-d46d71ad-aba5-43a0-854a` | none (a debug line) | 27,487 | 116.5 | 10.04 |
| `j-99a80b70-f515-466f-be1a` | chunk sharing from 1,024 tokens | 27,374 | 113.8 | 10.13 |
| `j-716c2628-d912-4270-b6c6` | per-request stage durations logged | 27,440 | 114.4 | 10.12 |

With the two earlier runs (27,219 and 27,031) the same configuration spans 27,031 to 27,487, 1.7%, and p90
113.8 to 117.1. A decode switch worth under about 1% cannot be read on one published point. Read it with
`stepmean.py` on the run's own `Decode batch` lines.

### Decode host cache write-back and premapped buffer runs (section 10 runs 1 and 2, 2026-12-07)

- **Run 2 (`j-9b61fff7-88e8-440f-bb9e`, 52 lanes, `hicache_write_policy=write_back` on decode): worse, and does
  not clear post-admission waits.** Published `24,895` tok/s per chip at p90 `82.0`, first token `14.46 s`
  (against `j-52e299fb-78fa-40d8-95fa` at `27,278`, p90 `104.9`, first token `12.5 s`: `-8.7%` throughput,
  `-21.8%` interactivity). On the decode pod: while pool usage is under 0.75, step p90 at 16 requests matches
  baseline (`29.16` vs `29.07 ms`); once evictions start at usage 0.90 and over, p90 jumps to `53.84 ms` (vs
  `39.91 ms`) and `KV free fence` device syncs jump from `0.13 s` (`1,472` syncs) to `114.5 s` (`9,848` syncs
  across ranks). In the 10-window launch-log sample (`58.3 s`), post-admission `spec_ops_L177` waits remain
  at `8/69` (`11.6%`, mean `280 ms`), and mean device idle before admission jumps to `91.0 ms` (dominated by
  `~286 ms` gaps matching eviction waits). Forecast refuted.
- **Run 1 (`j-01e7a316-5d1c-42b9-8d17`, 16 GiB, and rerun `j-b65524d4-bffc-4166-9221`, 8 GiB, 52 lanes):** `16 GiB`
  was OOMKilled at ~57 minutes (`exit=1`, `543` HTTP 500s, `10.01%` errors, `gcsfuse` killed around `04:07 UTC`).
  While alive (`2,871 s` read in `stepmean`), mean step at cap was `27.12 ms` (`mean/p25 = 1.096`, slow lost
  `3.3%`, vs baseline `27.44 ms` / `1.105` / `3.8%`), and a 10-window sample still saw `14/73` (`19.2%`)
  post-admission waits (mean `98 ms`). The `8 GiB` rerun (`j-b65524d4-bffc-4166-9221`) completed cleanly
  (`exit=0`): published `27,073` tok/s per chip at p90 `102.0`, `1.515` req/s, TTFT `12.35 s` (forecast
  `26.8K-27.8K` held on throughput; `p90` 1 pt below `103-108`). `stepmean` at cap (`62%` occupancy): `mean =
  27.71 ms` (`mean/p25 = 1.119`, `over 32 ms = 12.4%`, `lost 4.8%` vs baseline `j-52e299fb` `27.44 ms` /
  `1.105` / `9.8%` / `3.9%`); `poolstep` at `>=0.90` usage `40.57 ms` vs `39.91 ms`. In its 10-window launch-log
  sample (`54.94 s`, `1,065` steps at the cap, `27.73 ms` mean): `16.87 ms` mean idle before admissions,
  `8/75` (`10.7%`) post-admission first-program waits (mean `117 ms`), plus `14` delayed draft-forward steps
  (`mean 4.35 ms`, max `299 ms`), total waiting programs `2.25 ms` per step (`8.1%`). Changing premapped pool
  size did not remove the cap waits.
- **First-stage PP bootstrap (`ec-fsb`, `SGLANG_PP_PD_FIRST_STAGE_BOOTSTRAP=1`):** eliminates the 7-iteration
  consensus vote (`0.000 s` consensus in `94` logged warmup requests, total bootstrap `0.284 s` mean vs `1.774 s`
  in `j-221f244a`). At 48 lanes, two full runs give `28,706` at `110.8` (`j-9c730190-fd47-4f69-9539`, `1.519`
  req/s, median TTFT `6.36 s`, mean `8.27 s`, `52%` at cap, `26.91 ms`) and `28,664` at `109.6`
  (`j-ed53b189-2e5a-4e83-928e`, `1.519` req/s, mean TTFT `8.19 s`, `51%` at cap, `27.24 ms`). At 44 lanes
  (`j-f94788f8-c036-492c-b6cb`): `27,719` at `121.7` (`1.447` req/s, mean TTFT `5.98 s`, `p50 4.65 s`,
  against `j-a98daa6e-4c25-4726-9f1e` at `27,006` at `120.8`, mean TTFT `7.0 s`). At 32 lanes
  (`j-383c9ec7-e713-4fdf-ae5b`): `24,901` at `148.2`, mean TTFT `4.32 s` (vs `24,517` at `152.7`, `4.82 s`).
- **Decode `TPU_VMODULE` off (`dec-novmod`, 48 lanes):** `j-0f503a26-d1bd-4347-909a` and `j-dcb9b734-e0e1-49fe-859c`
  both failed (`exit=1`, no metrics; `j-0f503a26` failed all 30 initial requests).

### Decode scheduler stage profile (`j-0936ac9e-3cfe-4aae-a515`, 2026-12-07)

`j-0936ac9e-3cfe-4aae-a515` (`dec-stagelog-c48`, 48 lanes, 20-min run: `26,259` at `119.5`, `1.614` req/s,
`35%` at cap, `mean = 26.22 ms`, `mean/p25 = 1.056`) logged `SCHEDSTAGE` cumulative stage timers over 10 s
windows across all 8 TP ranks (`scheduler_stage_metrics` in `scheduler.py` / `decode.py`). Over `113` active
timed 10 s windows on rank 0 (`idle_ms < 2000`, mean running `r = 10.2`, mean transfer `tr = 8.2`):

| stage | mean ms / 10s (share) | cap `r>=14, tr<10` (`n=34`) | cap `r>=14, tr>=10` (`n=6`) | notes |
|---|---|---|---|---|
| `run_batch` | 3,962 (39.6%) | 3,362 | 3,414 | host enqueue + launch |
| `process_batch_result` | 3,207 (32.1%) | 3,856 | 3,240 | waits on async TPU result |
| `get_next_batch_to_run` (excl. queue) | 1,404 (14.0%) | 1,878 | 1,980 | `~5 ms/step` at `r=15-16` |
| `process_queue` (`process_decode_queue`) | 1,351 (13.5%) | 931 | 1,388 | `+49%` when `tr >= 10` (`1,579` when `r<14, tr>=10`) |
| `recv_requests` + `other` | 167 (1.7%) | 119 | 141 | |

Under heavy transfer load (`tr >= 10`), `process_decode_queue` (`check_hicache_events`, `pop_preallocated`,
`pop_transferred`) takes ~50% longer per 10 s window (`~1.4-1.6 s`), shrinking the `process_batch_result`
TPU-overlap slack and exposing host CPU time whenever admissions or transfer polls spike.

**Per-iteration scheduler trace (`j-d978ff8d-1e3e-417d-9689`, `SGLANG_SCHED_ITER_LOG`, 20-min run: `26,382` at
`118.6`, `1.618` req/s, `33%` at cap, `25.84 ms` mean):** one 30 s sample on rank 0 (`1,211` iterations)
splits the `get_next_batch_to_run` and `process_decode_queue` averages into two distinct iteration mechanisms:

- **Steady-state steps (`next < 1 ms`, `n = 972`, `80.3%`):** `next = 0.38 ms`, `queue = 1.60 ms`, `run = 8.09 ms`,
  `result = 12.08 ms` (host enqueue overlaps with the prior TPU forward).
- **`get_next_batch_to_run` overlap breaks (`next >= 15 ms`, `n = 218`, `18.0%`):** `next` jumps to
  `20.74 ms` mean (`n = 184`, `[15, 25) ms`) or `30.92 ms` mean (`n = 34`, `[25, 50) ms`), while `result` on
  the exact same iteration collapses to `0.77-0.85 ms` (`update_running_batch` / `get_new_prebuilt_batch`
  synchronizes the previous forward before `run_batch`, breaking CPU-TPU overlap; the `>= 25 ms` group adds
  ~10 ms of admission/re-indexing host work on top).
- **Admission `process_decode_queue` spikes and post-admission waits (`queue > 5 ms`, `n = 41`, `20.9 ms` mean):**
  every `result > 35 ms` stall observed in the sample (`41.0 ms`, `100.1 ms`, `111.4 ms`) happens on the
  very next iteration immediately after a `27.8-40.7 ms` `process_decode_queue` admission burst (`result = 0.65-0.75 ms`
  during the `queue` burst, exposing device idle before admission, then the admitted step's wait lands in `result`).

### SP + TP megakernel prefill (`j-b93926af-71fa-4b4c-95d4`, 2026-12-07)

`j-b93926af-71fa-4b4c-95d4` (`submktp.sh 48 16 3600 sptp`, plain Raiden chunked transfer, no `EARLY_CLOSE`,
`60 GB` default hicache): published `19,908` tok/s per chip at p90 `117.5`, `1.115` req/s, TTFT mean `21.11 s`
(`p50 4.02 s`, `p90 50.05 s`, `p99 387.78 s`, `3` client errors / `0.07%`). Pre-run forecast (`32K-36.5K` at
`108-114`) refuted (`<= 29.5K` falsifier).

- Prefill itself ran fast: `3,301` pure uncached ~8K chunks averaged `p50 = 436.2 ms` (`p25 = 352.3 ms`),
  giving `p50 TTFT = 0.9-1.0 s` in the first 5 min.
- With `60 GB` hicache + SP+TP weight replication (`43.67M` uncached tokens computed) and plain Raiden
  transfers without `EARLY_CLOSE` or decode backpressure, decode `#transfer-req` saturated at `32`
  (`#prealloc-req` `7-23`, pre-allocated pool `66%-94%`, full usage `0.99`) during `05:35-05:49 UTC`,
  collapsing `#running-req` to `1.1-1.6` (`319-533 tok/s`) for ~15 min and triggering `600 s` `await_pull`
  Raiden send timeouts (`0` retractions). Once transfers drained (`05:55-06:03`), decode ran cleanly at
  `r = 15.2-15.7` (`1,848-1,953 tok/s`).

## 10. Next measurements

The runs are read from Cloud Logging afterwards with the scripts of section 12. Nothing has to be added to the pods.

- **Run 1 (`j-01e7a316` 16 GiB, `j-b65524d4` 8 GiB) and Run 2 (`j-9b61fff7` decode `write_back`) - DONE:** neither
  premapped buffer sizing nor decode `write_back` cleared the post-admission waits, and `write_back` added
  `114.5 s` of eviction fence syncs.
- **Next decode host-cache test:** disable host cache on decode (`--disable-hierarchical-cache` /
  `enable_hierarchical_cache=False`) at 52 lanes to test cleanly whether decode's write-through host cache
  (plus `check_hicache_events()` inside `process_decode_queue`) causes the remaining `spec_ops_L177` waits
  and `process_queue` overhead.
- **Scheduler stage profile (`j-0936ac9e`, `SCHEDSTAGE`) - DONE:** showed `get_next_batch_to_run` (`~5 ms/step`
  at cap) and `process_decode_queue` (`+49%` under `tr >= 10`) together consume ~28% to 34% of the 10 s loop.
  Splitting `process_decode_queue` (`check_hicache_events` vs `pop_preallocated` vs `pop_transferred`) and
  trimming `update_running_batch` admission host work is the next host diagnostic.
- **SP + TP megakernel prefill follow-up (`j-b93926af` - DONE, refuted by transfer/HBM saturation):** next
  SP+TP P/D test needs `EARLY_CLOSE=1` / larger prefill host pool (`76 GB`) / decode-side transfer/prealloc
  admission backpressure so `#transfer-req` cannot pin `66%-94%` of decode HBM.

Not recommended: a higher `--disaggregation-decode-polling-interval` to admit requests in groups. The same poll
starts the hand-off of new requests, so it would delay those too.

**Still open from the first version:** a decode xprof with the megakernel's regions on, now only for the inside
of the megakernel (experts against attention) and the expert runs per layer at 64 rows. The journal has the
command under "Decode xprof at batch B".

**Anvil round 8** (prepared, 3 sweeps, not run): the megakernel with uniform routing and with half the fitted
bias at 12 and 16 requests; and the q4 plan against no q4 plan at 16 and 32 rows as the yardstick for round 7's
1.8 to 2.2. Round 7's results are in the skill's [anvil.md](../skills/musespark-perf/references/anvil.md).

## 11. Verified and not verified

- Measured from logs: sections 2, 4 and 5; the fence and retraction counts; the start-up lines quoted in
  section 10.
- Read in code: section 3; that acceptance is pinned (`agentic.py`, `agentx.py`: `SGLANG_SIMULATE_ACC_LEN`,
  `GOLDEN_AL`); that the first program's input is uploaded once per step (`spec_types.py`).
- Sampled, so approximate: every per-program share (about one minute of one device per run). The whole-hour
  table of section 5 does not depend on the sample.
- Read in the pod's start log: the decode's host-cache arguments.
- Not verified: the cause of the wait after an admission; what the host does before it; the megakernel alone
  (the 1.1 ms for the rest of the verify program is from the old tree); how the 13 verify programs map to
  request counts; whether the installed transfer build takes staging from the premapped buffer.
- Left out of this public repository on purpose: device names, and the memory lines the runtime prints.

## 12. Commands

```
cd musespark-optimization/analysis
# the decode's own lines of whole runs (about two minutes per run of today)
./podlog_decode_lines.sh 2026-12-06T16:00:00Z 2026-12-06T20:30:00Z j-52e299fb-78fa-40d8-95fa
python3 stepmean.py . --runs runs-2026-12-06.json           # mean step per 40 forwards, time lost, the cap
python3 poolstep.py . --runs runs-2026-12-06.json           # step against pool state; fence counts
# the launch log of one device: 10 windows of 6 s over the timed hour, then the per-program table
./podlog_sample.sh j-52e299fb-78fa-40d8-95fa <device> 2026-12-06T19:24:16Z
python3 launchlog.py <device> v_52e299fb_*.txt.gz --programs 1
```

`podlog.py` documents the filters and how to list the device names. Outputs of 2026-12-06:
[stepmean](analysis/stepmean-2026-12-06.txt), [poolstep](analysis/poolstep-2026-12-06.txt),
[launchlog](analysis/launchlog-2026-12-06.txt).
