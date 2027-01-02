---
name: musespark-perf
description: Performance tuning of Muse Spark P/D serving on TPU7x (PP8 prefill, TP8 megakernel decode, AgentX trace replay). Holds where the time goes, every lever already measured with its run id, the rules that prevent a wasted run or a wrong prediction, and how to probe kernels on Anvil. Use when asked to speed up the Muse Spark prefill, decode or P/D curve, before proposing or predicting a config or kernel change for it, or when reading an Anvil result or schedule dump for these kernels. Don't use for submitting cdk jobs on gsc (use cdk-gsc) or for other models.
---

# Muse Spark P/D perf tuning on TPU7x

## AgentX and InferenceX submission workflow

Owner instruction, 2027-01-02. Use the **alisachen-google** GitHub account. Commit and merge evidence, reports, analysis scripts and skill updates for **alisachen-google/my-tpu-inference** directly to its default branch. The owner does not require a draft or review in that repository. Verify the upstream head, preserve concurrent commits, run the applicable checks and verify the pushed result.

For other repositories, put each AgentX or InferenceX serving, routing, recipe, documentation and validation change in a reviewable **draft pull request** against its owning repository. Link matching upstream PRs as dependencies. Keep the change, tests, measured impact and limitations together. For those repositories do not merge or mark ready without an owner request.

Keep Muse Spark-specific deployment and benchmark recipes in `sgl-project/sglang-torchtpu/benchmark/tpu/recipe/configs/muse_spark/`. Use a Muse-specific base branch (currently `musespark_submission_v3`). Do not target `sgl-project/sglang:main` or a generic main branch with these changes. Put generally applicable engine changes in their own drafts. Keep the evidence and per-PR decisions in `my-tpu-inference`. Add measured results to each draft's Conversation, including regressions, accuracy checks, attribution limits and a link to the experiment when available. A missing test or a bundled improvement does not justify a standalone speed claim.

Do not create or distribute standalone patches. Do not inject replacement code, modules, wheels or edits into a benchmark image. CDK may configure and launch a pinned image through documented interfaces. Record the actual image digest, upstream revision, approved exceptions if any, published recipe coverage and evaluation evidence. A passing harness flag alone does not establish submission readiness. Keep diagnostic runs separate from formal results and leave unverified options disabled.

## Choosing the PP8 code to review

Use the owner's 2027-01-02 curve rule for PR selection. Refresh the PP8 P/D sheet, keep scored full runs and group them by unrounded P90 interactivity in 50 token/s intervals, including the lower endpoint and excluding the upper. Within each interval keep the best one or two measured jobs by total tokens per effective chip. Leave empty intervals empty. Preserve job IDs, cluster, P/D roles, exact code trees, launch settings and actual paths. Use the [Jan 2 snapshot and ranking check](https://github.com/alisachen-google/my-tpu-inference/pull/2) as an example. Recompute when the curve changes. Keep PP8 first. Track SP+EP in its own 50-token/s bins and preserve its historical gains separately, including positive configurations outside those bins. Do not transfer a measured gain from one prefill implementation to the other.

Prioritize changes used by the selected jobs with independent serving evidence. List required dependencies and combined effects separately. Exclude unused paths, disabled switches and redundant variants from the performance list. A commit in the build alone does not show that a feature ran. Keep historical measurements with the PR, including counterexamples. Use same-cluster matched runs for attribution.

## Mandatory placement for Muse P/D experiments

Owner instruction, 2027-01-02. Run the complete experiment on **one cluster**. Use the same CDK cluster for every P, every D and the control and candidate jobs being compared. Keep the physical placement local too. On Exos a common CDK cluster name alone can hide a cross-region KV transfer.

1. Before submitting, check the cluster, rendered topology, expected hosts, queue and shared capacity. Request joint placement. On Exos the grouping policy for two linked-runner pod sets requires one singleton. For multiple P and D, use one head plus indexed workers with explicit role assignment. Do not force controller-managed node selectors.
2. Before measuring, read the actual admitted placement and every live server pod. Require the expected number of hosts, a single metro and a single physical cell for the P and D fleet. Record these checks again after requeue or restart. A submitted annotation alone does not prove co-location.
3. If placement is unknown, hold the comparison. If the fleet spans clusters or cells, stop only the affected job that you own after verifying its receipt. Preserve evidence, correct placement through the normal submission path, and verify that no duplicate is active. Never use a split placement to rank ratios, publish a curve or claim a speedup.
4. A controlled comparison also requires matching cell, recipe, workload and overlapping measurement time, with only the declared variable changed. Label historical results from other clusters as context only.

**Check reservations before each capacity query.** Owner instruction, 2027-01-02. Check the accepted booking ledger and any available owner booking feed for **both NAP and GSC** before looking at general capacity in either pool or a fallback cluster. On this VM run `python3 -B ~/muse-setup/reserve_first501.py --chips N --minutes M --before-shared` with actual allocated chips and the complete runtime including startup, warmup, drain and collection. Exit 23 means an active booking is usable or needs verification. Resolve it first. The local ledger is `~/muse-setup/reservations.tsv`. Add new accepted windows in UTC, keep consecutive namespaces distinct and update cancellations. The ledger cannot discover future bookings never supplied to the VM.

Use an eligible reservation first. Check live ownership, queue readiness, remaining quota including pending work, access and remaining time in that individual namespace. Distinguish CDK booking queues from normal namespaces. Plan the next wave for upcoming windows. If no reservation fits, record why before checking shared capacity. Recheck at submission and after requeue. Do not split an experiment across pools or let a booking run past its own end.

**Avoid involuntary displacement on normal booking queues.** A NAP second placement pass on 2027-01-02 reclaimed a borrowed workload even with 367 chips of cohort headroom, no queued work, a very-low priority Pod with preemption disabled, and a successful capacity provisioning check. Kueue reclaim and Pod preemption are independent. Check all eligible reserved and fallback pools before giving up. For a reclaim-enabled queue, verify that enough matching nodes already exist, are ready, schedulable and tolerate the workload, with no conflicting reservations, assignments, TPU pods or taints. Check the full topology, host resources and placement again at admission. A configured autoscaling ceiling cannot prove this. Monitor workload events for reclaim separately. If a job displaces another workload, stop the owned experiment using verified receipts, preserve evidence and re-evaluate the pool. Never manipulate the displaced job.

Written 2026-12-03 from entries 1 to 61 of
[JOURNAL.md](../../benchmarks/2026-12-01-musespark-pd-perf-analysis/JOURNAL.md) (this repo at `27b9eadd`) and five
Anvil rounds run the same day. Numbers in brackets are journal entries. Kernel facts were read on the fork
`alisachen-google/sglang-torchtpu`, prefill branch `musespark-pd-prefill-wb` at `eb2d5df71c`; the Anvil runners had
jax 0.10.2 and libtpu 0.0.50. Sections 2, 3, 6 and 7 were revised twice the same evening for
[PLAN.md](../../musespark-optimization/PLAN.md), the second time (23:10 PST) from the job outputs in the bucket:
the published results of 19 runs and the complete prefill traces of 7. The reading of those traces was corrected
at 00:30 PST on 2026-12-04 (plan version 2.3; rule 30). Section 8 lists what is not verified.

The journal holds the evidence. This skill is the short form: what is closed and why, the rules that came out of
it, and what is still open. The owner's rules in the journal ("Rules the owner has set") apply, and so does the
[cdk-gsc skill](../cdk-gsc/SKILL.md) for anything that submits a job.

| file | read it |
|---|---|
| [../../musespark-optimization/PLAN.md](../../musespark-optimization/PLAN.md) | first: the current plan, with where a request's time goes and a predicted gain per lever |
| [references/detours.md](references/detours.md) | before proposing any lever: each idea tried, its result, why, and when to reopen |
| [references/anvil.md](references/anvil.md) | before a kernel probe: access, recipe rules, hazards, reading results, the five rounds |
| [anvil/](anvil/) | recipes and scripts for Anvil sweeps |
| [patches/prefill-tree.dense-w8a8.patch](patches/prefill-tree.dense-w8a8.patch) | the one kernel-side change that measured faster; not yet run in serving |

## 1. The setup

- One prefill pod and one decode pod, 4 chips (8 devices) each, on one image, from two code trees.
- Prefill: PP8, a pipeline of 8 stages over the 62 layers, general Pallas kernels, no megakernel. Branch
  `musespark-pd-prefill-wb`.
- Decode: TP8 with megakernel v2, 4-token verify, running cap 16. Branch `musespark-pd-decode-mkv2`.
- Workload: AgentX trace replay, 3600 s timed. Metric: `token_throughput_per_chip` against
  `p90_interactivity_tok_s`.
- Commands to submit, collect and delete runs: `HANDOFF.md` section 2 and "Reproducing each experiment" in the
  journal.

## 2. Where things stand (entry 61, 2026-12-03 11:45 UTC)

| point | tok/s per chip | p90 interactivity | run |
|---|---|---|---|
| P/D best | 27,219 | 115.2 | `j-39b8b5fc-9b80-4346-875c`: concurrency 48, cap 16, prefill pool 76 GB |
| its repeat | 27,031 | 117.1 | `j-8f160f96-a4e0-4de6-933a`: same configuration |
| P/D near 130 | 26,276 | 131.0 | `j-ab30f38f-a8e9-4724-a40e`: concurrency 48, cap 12 |
| TPU aggregated | 43,552 | 115.5 | `j-efba50e6-8112-4bd1-8628`; 1.60x above the P/D best |
| GPU VR200 | 165,142 | 120.3 | dashboard sheet named in the journal |

What moved the curve, in order:

1. Decode running cap 8: p90 interactivity 62.6 to 118.6 at concurrency 32 for 4.1% of throughput [5].
2. 4-token verify: +9.6% to +12.6% throughput, +14.2% to +24.3% interactivity [17].
3. Megakernel v2 decode: +14.5% to +25.4% throughput at concurrency 32 to 48 [24, 26].
4. Prefill host pool 60 to 76 GB at concurrency 48: +10.8% throughput, the mean of two runs against the mean of
   three [60, PLAN.md section 2].

Together, at about the same interactivity: 17,928 at 118.6 (concurrency 32, cap 8, 8-token verify, v1 decode
[5]) to 27,219 at 115.2 and 27,031 at 117.1, +51%. The decode-side items 1 to 3 took it to 24,485 at 115.6 (mean
of three runs with the 60 GB pool [60]), +37%; item 4 on the prefill added the +10.8%. No prefill kernel change
has landed: the Anvil rounds found one that measures faster alone (dense fp8, section 6 item 4), not yet served.

Concurrency 48 is the peak of this configuration: 44 gave 25,842 at 125.4 (`j-9eb44374-88b3-46aa-b712`) and 52
gave 26,860 at 111.0 (`j-66dbfd95-3be7-4203-89ce`), under the best point on both axes.

At this point neither pod is saturated: the prefill has gaps of more than 1.5 s between batches 14% of the time
and the decode runs at its cap 32% of the time (PLAN.md, sections 5 and 6). "The prefill is the bottleneck" held with the
60 GB pool. `HANDOFF.md` and
`PREFILL_PD_OPTIMIZATION.md` predate entry 46. Three of their statements are out of date: that one, "every
configuration lever is null", and the dropped item "a larger host pool at concurrency 48" (it is item 4 above).

## 2b. State on 2026-12-09 (read this before sections 2 to 6, which stop at 2026-12-03)

The running record is `benchmarks/2026-12-01-musespark-pd-perf-analysis/LESSONS.md`; its sections H to L are the
week of 2026-12-08. In short:

- **Engines.** Prefill is the TP8 megakernel SP+EP program with a fixed expert placement table; decode is the TP8
  megakernel with 4 verify tokens at 16 running requests. 1P:1D curve (tok/s per chip at p90 interactivity):
  26.8K at 125.8 (32 lanes), 28.4K at 117.6 (40), 29.9K at 106.0 (48), 27.2K at 102.8 (56); with the window fix
  **31.1K at 109.0 (48 lanes, `j-b60c6f3f-8ed8-43b9-ba0c`, the best P/D point)** and 28.1K at 101.6 (56).
  Aggregated: 43.4K at 113.7 (`j-34ab7828-8c77-454d-aa22`, measured on gsc with the device log: 95.3% busy, hit
  rate 0.9728). Per-dollar dash against aggregated and VR200: `d-b463005e-9465-47a7-91b2` (the portal derives
  `million_token_per_dollar` itself: tok/s per chip x 3600 / 10^6 / price, TPU7x $1.21, VR200 $3.61, GB300 $2.31
  per chip-hour; no job stores it).
- **The gap at the best point is the prefill host's idle half**: chip-seconds per request 4.87 against 3.79
  aggregated; prefill idle 1.22 of them (50.3% of that host), decode 0.57 cheaper than aggregated, prefill
  compute 0.41 dearer (LESSONS L.10).
- **No ratio beats 1P:1D per chip** (2P:2D, 2P:4D, 3P:5D, 4P:6D measured): a prefill host delivers 205K to 240K
  tokens per second whatever is behind it, and several prefills lose hit rate (0.92 to 0.954 against 0.965 to
  0.971). At the aggregated interactivity the prefill host is without work 43% to 47% of the hour.
- **Cache management is where the measured gains are now.** Tools and switches, all in branch
  `musesub2-spep-swafix` of the fork (and ported to `muse-main-combined`):

  | Switch (prefill env) | What it does | Evidence |
  |---|---|---|
  | `SGLANG_RECOMPUTE_DIAG_MIN_TOKENS=4096` | one line per admitted request that computes that many tokens: full-KV hit, usable prefix, host load-back | classes of recompute; `full_kv_hit - prefix` is cached KV that could not be used |
  | `SGLANG_SWA_DROP_DIAG=1` | one line per sliding-window slice freed while its node keeps full KV; the tail of every match on the recompute line; a counter of the window walk's synchronous backups | found the loss below |
  | `SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1` | window host pool frees superseded slices first and keeps the ones a resume point needs | with the next, same tree: +4.0% tokens, +2.8% p90 interactivity, mean TTFT -19.9% at 48 lanes; +3.3% tokens at 56 lanes. **Use both.** |
  | `SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1` | the device window walk backs up a needed device-only slice of a backed-up node | 8% of the loss |
  | `SGLANG_HICACHE_SWA_SKIP_SUPERSEDED_BACKUP=1` | no synchronous backup for a superseded slice of a node without a host copy | closed: -1.2% and -1.4% tokens against the two-switch run at 48 and 56 lanes; the backups it skips were 0.6% to 1.4% of the prefill's time |
  | `SGLANG_CACHE_WAIT_DIAG=1` | timers around the cache's entry points (evictions, load-back, waits on device-to-host copies), one line a minute per rank | first run in flight (`j-c795035b-25b9-4ad6-8e5a`) |

- **How to read a cache run**: `bash /dev/shm/tools/cachefix_collect.sh <job>` (kept in `repro/` as
  `cachefix_collect.sh`): result, stage waits, device busy, recompute classes, "cached full KV not used", fence.
  `repro/swadiag.py` attributes each unusable prefix to the drop that broke it.
- **Rules added this week** (LESSONS F.22 to F.25, J.11): a counter that finds no lines is not a zero; read a
  bench's env file for what it does not set; test a predicate over the cache tree on node chains copied from a
  production log; a waiter watches every job in flight; nothing is created in a booked namespace while your own
  cdk runs are past start-up.
- **On main**: branches `muse-main-combined` (keep; has the three decode kernel ports) and `muse-main-pd` (control
  without them); no end-to-end point yet, see `MAIN_PORT.md` "Item 6, serving bring-up". The megakernel prefill had
  never run in P/D mode on main (one start-up crash fixed); the first served run lost the decode engine to a
  device halt after 227 requests. The decode step bench takes requests of different lengths
  (`--cases 3x4@150000,500,70000`); `SGLANG_TPU_MUSE_MK_BOUNDS_CHECKS=1` puts the Pallas checks back.
- **Closed this week**: decode EP as a speed lever; count-balanced routing; forwarding the conversation id to the
  prefill engine; session cache off (with or without kept duplicates); a 262K copy-ahead window; keeping host
  duplicates and `write_through` as end-to-end levers (they trade stall for retention, same result within 3%).

## 3. Where the time goes

A prefill tick is one 4,096-token chunk through one stage (7 or 8 layers on one device). At the timed hour's
mean context of 172K it costs about 246 ms of device time [36, 40]:

| part | ms | share | state |
|---|---|---|---|
| global attention | 135 | 55% | compute-bound: removing every Q and K/V fetch with the compute in place changes nothing; QK 37%, bound by producing scores, not by multiplies; about 23 of 56 ms still unattributed [72]; every variant short of a redesign measured slower |
| experts (`gmm_v2`) | 48.5 | 20% | half is the weight stream at 2.9 to 3.1 TB/s of 3.5 (HBM-bound); dequant is 2% to 3%; about 36% grows with the weight rows fed to the matmul unit [72]. The earlier "bound by dequant on the vector unit" came from a code comment and is refuted |
| small ops (about 1,250) | 26 | 10% | 8 to 10 ms avoidable, in three separate changes |
| dense matmuls | 19 | 8% | bf16 x bf16 today; fp8 x fp8 is 1.6x to 1.8x faster and changes numerics |
| window attention | 5.5 | 2% | serving block shape is the best tried |

On the wall a tick costs more. The PP hand-off is a lockstep wave, so a stage can wait for the slowest batch in
the pipeline. How much was never measured until 2026-12-07: 1.31x [33] and 1.10x [39] are outputs of two cost
models, not measurements. The first direct reading, from the prefill pod's launch log (one 18 s sample, 59 ticks,
44 lanes, `repro/pfdev.py`): devices busy 78% to 86%; gaps of 5 to 200 ms between programs (a stage waiting for
its turn) 2% on the first stage and 4% to 8% on the others; about 14% in three gaps over 200 ms that all 8
devices share (the pipeline has no batch); host launch gaps under 5 ms 0.2% to 0.3% (3 to 4 programs queued ahead
at every launch). Programs that run far past their own median are not yet counted. So the hand-off is the third
item on the prefill, after the tick itself and the time the pipeline stands empty. At the best point the interval between two batches
is 271 ms on average (median 212 ms), and a batch takes 8 intervals, 2.2 s, from its launch to its result. The
pipeline works through about 3.2 batches per second at every load from 32 to 56 lanes.

A request at the best point takes 17.0 s, with its first token at 10.4 s: about 3.6 s before its first batch is
launched (bootstrap wait 1.9 s, prefill queue 1.8 s), 2.7 s in the prefill pipeline, about 1.3 s until its KV is
on the decode, 0.9 s of decode queue, 1.8 s until the client sees a token, then 6.6 s of streaming. About 6.4 of
those seconds run at the pace of the pipeline's iterations: the bootstrap wait, the queue and the pipeline
(PLAN.md, section 5).

A lane's cycle is 20.9 s + 0.733 x response time, so a saved second is worth about 1.3% of throughput once the
decode queue has reacted. Tokens per request fall as lanes are added (166K input at 32, 149K at 48, 142K at 52),
because more lanes start more trees in the hour. Requests per second are not the benchmark's metric. Tables and
model: PLAN.md, sections 4 to 7.

Decode: a step costs 8.5 ms + 1.18 ms per running request [24] (medians). Measured per program from the pods'
launch log on 2026-12-06: at 16 requests the programs of a step take 24.0 ms (the megakernel's program 20.7 ms,
the draft model's forward 2.9 ms), and the mean step at the cap is 26.6 to 26.8 ms at 48 lanes, 27.7 to 27.8 at
56. The
difference is the device idle or waiting around batch changes: 18 to 30 ms idle per admission, and after 6% to
30% of the admissions a wait of 100 to 150 ms. p90 interactivity is the accept length over that mean step. With
early close the decode is at the cap 41% to 45% of the time at the best point. Anvil reads the megakernel about
15% low at 16 requests (synthetic weights), so use it for relative changes
([DECODE.md](../../musespark-optimization/DECODE.md)).

The saved server logs are samples: 39% to 91% of the timed hour. Scale hourly totals by the coverage; the
journal's "about 10K computed tokens per second in every run" [42, 43] is an unscaled sum. The prefill's queue
lengths in them, divided by requests per second, match the complete batch trace within 6% in four runs. A
`Prefill batch` log line and a batch-trace line are both written when a batch's result is processed, not when it
is launched, and the trace shows each request's newest chunk at that moment (rule 30).

## 4. Rules that came out of the detours

The order that wasted the least time: attribute first (ablation or profile), write the prediction and what would
refute it, run the cheapest probe that can refute it (compile-only, then a timed Anvil sweep, then a cdk
microbench), and only then a serving A/B.

### 4.1 Serving runs

| # | rule | the incident behind it |
|---|---|---|
| 1 | Read `Theoretical Prefix Cache Hit (%)` in the bench log before any cache work. | Three runs on a cache 0.9 points under its ceiling [14]. |
| 2 | A "no effect" holds only for its regime. Record decode version, concurrency, cap and pool with it. | 76 GB pool: +1.7% with the v1 decode [14], +9.5% with the v2 decode [60]. |
| 3 | Compare 3600 s with 3600 s at the same concurrency. One run within 4% proves nothing. | Three identical runs at concurrency 48 span 3.8% [33]. |
| 4 | Write the prediction and its falsifier in the journal before submitting. | Entries 22, 33, 42 and 43 each closed in one line against a written falsifier. |
| 5 | Under PP, batch formation must be identical on all 8 ranks: no clocks, no per-process state. | A 60 s aging guard crashed the prefill with a rank-divergence assertion [32]. |
| 6 | A microbench gain counts only after it survives queueing. | 8192-token chunks: experts 20% cheaper per token [38]; serving -8.5%, TTFT +35% [42]. |
| 7 | Read the kernel branch's README before building on it. | Four probes on a TP8 megakernel prefill that its README shows 2x to 3x slower [2, 12]. |
| 8 | Check that a switch reached the program and that its path fires. | `VALU_EXP2_EVERY=2` looked like a null result; its condition never fired [37 addendum]. |
| 9 | One microbench variant per job. | The compile cache silently ignores an override in a second run [6d]. |
| 10 | Prefill `hicache_size` is per rank: 8 x size + about 100 GB must stay under 804 GiB. Use 76 GB. | 80 GB failed two starts in three; 90 GB is over the limit [35, 48, 51]. |
| 11 | Write trace files locally and copy them out. | gcsfuse shows a file only on close; the batch trace was lost twice [30, 32]. |
| 12 | `START_SESSION failed` is infrastructure: delete and resubmit. | Four of twelve jobs on 2026-12-01 [15]. |
| 13 | Set `OWNER_LAUNCHER=true`, or the job serves the nightly configuration. | Five jobs deleted and resubmitted [1]. |

### 4.2 Kernel work and predictions

"Round" is an Anvil round; sweep ids are in [references/anvil.md](references/anvil.md).

| # | rule | the incident behind it |
|---|---|---|
| 14 | Structural kernel change: compile-only probe first. Say "unknown" until it is read. | Attention reorder predicted 15% to 20% shorter; all 21 variants came out 9.5% to 54% longer (round 4). |
| 15 | For every value whose path changes, ask where it waits and whether it fits the vector registers. | Scores issued ahead of use were spilled: 3x to 11x more spill stores (round 4). |
| 16 | An op count or a summary percentage is not occupancy. Read the cadence in the hot loop of the dump. | The exp unit read 28% in the summary and 49% by op count; in the tile it runs with no gap. |
| 17 | Use the peak rate in the busiest chunk, not the tile average. | ALU exps fit on average but not in the chunk that needs them (round 4). |
| 18 | Verify the baseline in the serving code before computing a ratio. | Dense fp8 reported as 2.0x to 2.2x; the served path is bf16 x bf16, so 1.7x to 1.8x (round 3). |
| 19 | A borrowed number keeps its baseline. Different baseline: direction only. | "~24% faster per gmm" belongs to the megakernel's path; on PP8 it measured 4% to 5% slower (round 2). |
| 20 | A measured negative beats a paper estimate, unless you can name what differs. | Entry 38 already pointed at the vector unit as the expert bound; relieving the matmul unit was predicted 16% faster anyway (round 2). |
| 21 | Empty-loop time is not savings. Measure the exposed part with a two-point comparison. | Grid steps: 15.4 ms of empty loop [44], but 0.7 to 1.0 us per step exposed (round 2). |
| 22 | New kernel shape: compile-only first, and a bucket timeout on timed sweeps. | Key block 1024 hung a shared Anvil runner twice (round 2). |
| 23 | Give ceiling and expected value separately, with odds. One change per probe variant. | Round 4 could name the cause because each variant changed one thing. |
| 24 | After every landed change, re-read both pods' state before sizing the next lever. | Prefill items were sized for a saturated prefill; with the 76 GB pool it has gaps 14% of the time and a kernel item is worth under +1%. |
| 25 | A kernel saving is not a throughput gain. Ask where a request waits, then convert. | Dense fp8 was reported as 3.5% to 4% (its share of the tick); on the curve it is +0.2% to +0.7%. |
| 26 | Saved server logs are samples. Scale totals by the coverage, or use ratios, and check them against a complete source when there is one. | "About 10K computed tokens per second in every run" [42, 43] was an unscaled sum. |
| 27 | Check a model on a quantity it was not given. A fitted constant that varies across your own runs means the model is wrong. | The first cycle model took each run's think time as an input: its checks passed while that think time ran from 17 s to below zero. |
| 28 | The benchmark counts tokens; the cycle model counts requests. Tokens per request depend on the lane count. | 52 lanes: requests per second +3.7% as predicted, tokens per request -4.5%, throughput -1.0% against a forecast of +3.5% to +4.0%. |
| 29 | Before saying a result cannot be read, try the documented read path. | "The finished runs are on the VM" was said without trying. Results, per-request records and batch traces are in the job bucket. |
| 30 | Read the code that writes a log or a trace before using its fields: when is the line written, and which state does it show. When a new source contradicts two that agree, doubt the new one first. | Plan version 2.2 took repeated entries of the batch trace for empty iterations and threw out the log's and the client's token counts, which agreed. The line is written when a batch is done and shows the request's newest chunk. |
| 31 | Before calling a lever blocked, search the serving tree for a switch. | The journal lists a buffered stage hand-off as needing a transport that does not exist [27], and this skill repeated it. The tree has it behind `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF`. |

### 4.3 Attribution: what was reported wrong on 2026-12-07, and why

Four statements given to the owner as findings were wrong or unsupported. Each was corrected the same day by a
direct measurement that had been possible all along.

| statement | what it rested on | what the measurement said |
|---|---|---|
| "The lockstep hand-off multiplies wall time by 1.31" (also described as "counted from the serving logs") | The ratio max-of-8 / own cost under a cost model of 143 ms + 0.60 ms per 1K context [33]. A second fit gave 1.10x and the journal said the truth was unknown [39]. | Stage waits 2% to 8% of device time; the larger gap (about 14%) is the pipeline standing empty. |
| "246 ms x 1.31 is about 300 ms per tick on the wall" | Two derived numbers agreeing. The 300 ms interval already contained the empty periods, so the product counted them as hand-off cost. | Same sample: about 250 ms busy and 308 ms per tick; most of the difference is not hand-off. |
| "Experts are bound by the fp4 dequant, not by HBM (1.4 TB/s)" | A comment in the tile table, and bytes divided by the whole call time. | Dequant 2% to 3%. The stream runs at 2.9 to 3.1 TB/s for half of the call [72]. |
| "A quarter of the attention kernel is its empty loop" | An ablation that removed the compute and timed what was left [44]. | What was left is DMA wait that the compute hides; with the compute in place and the fetches removed, the time is unchanged [72]. Rule 21 already said this. |

Why it happened, in the order that mattered:

1. **A model output was repeated until it read as a measurement.** The journal entry says "1.31x by the model";
   two documents later it was "the lockstep hand-off adds 1.31x", and to the owner it became a counted fact.
2. **Answers were given from memory of a summary, not from this skill.** Section 3 already said "1.31x by one
   fit, 1.10x by another" and rule 21 already covered the empty loop. Neither was re-read before answering.
3. **The direct measurement was never made.** The pods have logged every program's launch and completion since
   the first run, and the decode analysis used that log on 2026-12-06. Nobody pointed it at the prefill.
4. **Agreement was taken for confirmation.** Numbers that share an input agree by construction.
5. **A removal ablation was read as a share.** Waits and compute overlap inside a kernel, so parts do not add.

| # | rule | the incident behind it |
|---|---|---|
| 32 | Say with every number whether it is measured, modelled or inferred, and from what. Say it again each time the number is repeated, and keep the word when it moves to another document. | "1.31x by the model" [33] became "counted from the serving logs". |
| 33 | A ratio from a cost model is a hypothesis. Before it ranks work, measure the thing itself. For device idle and waits on either pod: the launch log (`repro/pfdev.py`, DECODE.md's `launchlog.py`). | Lockstep was ranked second on the prefill for four days on a modelled 1.31x; measured, it is 2% to 8%. |
| 34 | Two numbers confirm each other only if they share no input. | 246 ms x 1.31 = 300 ms matched the tick interval, which already held the empty periods. |
| 35 | An ablation that removes work shows what is left, not the share of what was removed. Run the inverse as well (keep the compute, remove the fetch), and check that the parts add up before printing a split. | Empty loop 25% [44]; with compute in place the same fetches cost nothing [72]. |
| 36 | For a bandwidth, divide the bytes by the time of the phase that moves them, not by the call. | 1.4 TB/s "not HBM" [38]; 2.9 to 3.1 TB/s during the stream [72]. |
| 37 | A code comment is a claim. Cite it as one until a measurement backs it. | "VPU-bound on the per-tile dequant" was reported for five days; dequant is 2% to 3%. |
| 38 | Before answering a question about where time goes, re-read section 3 and the rules here. When a statement is corrected, correct it in this skill, the README and the plan in the same commit. | Two of the four statements above were already qualified in this skill when they were given to the owner unqualified. |
| 39 | A sample states its size wherever it is quoted. One window on one run gives an order, not a percentage. | The 2% to 8% above is 18 s of one run; it replaces a model, and still needs a longer window. |

## 5. Closed directions

The owner's rule: an idea that failed is dropped, not retried in another form. Each line below has its evidence
and its "reopen if" condition in [references/detours.md](references/detours.md) under the same letter.

| area | closed |
|---|---|
| S. Serving configuration | prefill in-flight limit; smaller compile sizes; context-sweep ordering; cost-equalized chunking; 8192-token chunks; session header; window share and evict order; concurrency above 48 |
| C. Cache and offload | KV offload to decode DRAM at concurrency 64 in four variants (plain, victim fix, late push threshold, unified-branch decode) |
| E. Engines | old TP megakernel prefill; the submission tree's PP8 prefill; 2P1D; two-host TP16; two programs on one device |
| A. Attention kernel | every block shape tried; larger query block; prefetch depth 3; exps on the vector ALU; bf16 score pops; QK issued ahead; explicit matmul-unit placement |
| X. Expert kernel | tile sizes; row-adaptive matmul; fp4 through fp8; fp4 requantized to e4m3; bf16 weights |
| D. Dense and small ops | window attention block shapes; each small-op change is below serving noise |

## 6. Open directions

The ranked plan, with a predicted gain for each lever and the order of work, is
[PLAN.md](../../musespark-optimization/PLAN.md) (version 2.3, 2026-12-04). It supersedes any order implied here.
First come two switches that exist in the serving tree and were never run in this pairing (items 2 and 11): their
effect is unknown until a 600 s run. The settings with a sized effect are about +1% together, a prefill kernel
item is worth under +1%, and the larger sized items need code: the bootstrap wait and the decode step. More
lanes are closed. This table keeps the evidence for each direction.

| # | direction | ceiling | evidence so far | missing |
|---|---|---|---|---|
| 1 | SP + TP megakernel prefill as the P/D prefill engine | prefill 1.4x or more (journal prediction) | kernel timing only: 17,400 tok/s at 131K context in another user's Anvil sweep, against about 10,000 served by PP8 [47] | never served; needs the owner's word; `repro/submktp.sh` |
| 2 | buffered PP hand-off, no lockstep | iterations 1.10x to 1.31x shorter by two models [33, 39]; the measured stage waits are 2% to 8% (section 3), so take the low end: +0.8% to about +3% on the curve | batch traces and a simulation; the tree has it behind `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1` (`sglang_tpu/pp_buffered.py`) and the image meets its stated versions | never started in this pairing: a 600 s run first |
| 3 | fuller prefill batches | none shown | 3.4K tokens per batch at 60 GB, 2.4K at the best point; chunks shrink by design when little is pending | not a lever as stated; ordering and the in-flight limit did not help [22, 33] |
| 4 | dense projections in fp8 (W8A8) | 8.7 to 9.9 ms per tick at 4,096 rows; +0.2% to +0.7% on the curve | 1.59x to 1.84x per projection on the torch path, rms error 3.8% (round 5) | accuracy run, then a serving A/B |
| 5 | small ops | 8 to 10 ms per tick [40] | attribution only | a one-stage bench |
| 6 | attention redesign: QK and PV interleaved in small key blocks, ALU exp per register | 24 ms per tick on paper; 5 to 14 expected if it works; about one chance in four | paper only | a compile-only probe |
| 7 | experts as W4A8 with block-256 scales | unknown at serving routing; 1.3 ms per tick at skew 0.5 | 3% faster at skew 0.5, 9% slower at uniform (round 1) | one sweep at skew 1.0; numerics |
| 8 | decode step | 5% off the step is +2.4% throughput (model); p90 interactivity moves one for one with the mean step at the cap | 10% to 14% of the time at the cap is idle or waiting around batch changes (DECODE.md, section 5) | profile the scheduler at a batch change; one run with a larger premapped buffer on the decode; tuned 4-token plan for every row count [25]: +0.4% to +0.8% |
| 9 | the bootstrap wait before a request may enter the prefill queue (1.9 s at the best point) | up to +2.3% (model) | it follows the iteration time: 1.0 s at 32 lanes, 4.7 s with 8192-token chunks; the stages agree on the list with the pipeline's iterations | per-request stage timings (`enable_request_time_stats_logging`), then the fork owner's call |
| 10 | more lanes | none | 52 lanes: 26,860 at 111.0, under the 48-lane point on both axes; 44 lanes: 25,842 at 125.4 | closed: detours S12 |
| 11 | KV hand-off overlapped with the prefill | the 1.3 s between prefill completion and landing: up to +1.7% | by default the closing transfer moves after the prefill (the tree's Raiden README); `SGLANG_RAIDEN_PIPELINE_STAGE_PARTS`, `..._EARLY_CLOSE`, `..._EARLY_PARTS` overlap it | never started in this pairing: a 600 s run first |

Item 4 is below the 4% noise of a serving run: read the dense op time in the batch trace or xprof, not the
throughput. It changes numerics, so it is the owner's decision; the gate is
[accuracy-gate.md](../../musespark-optimization/accuracy-gate.md). No accuracy run has been done.

Read from the bucket on 2026-12-03 and not in the journal at entry 61: the repeat of the best point, the 44-lane
and the 52-lane run (section 2), and cap 12 at 56 and 64 lanes (PLAN.md, section 2). Not analysed here: the
partial-recall run `j-1219b6b8-57f1-455a-845b`, which published 13,796 at 70.1.

## 7. Tools

| tool | turnaround | answers | where |
|---|---|---|---|
| cdk serving run on gsc | about 125 min | the only proof of a serving gain | `repro/submix*.sh`, `repro/autofin.sh`, cdk-gsc skill |
| cdk microbench `muse-mk-bench-alisachen` | 5 min plus queue | wall time of one kernel, one variant per job | `repro/rpabench.sh`, `repro/gmmbench.sh`, `repro/opsbench.sh` |
| Anvil sweep | minutes | device time per case, xprof ops, schedule dumps, compile-only | [references/anvil.md](references/anvil.md), [anvil/](anvil/) |
| per-batch prefill trace | rides on a serving run | every batch of every pipeline stage, complete | `MUSE_PREFILL_BATCH_TRACE=<dir>`, `repro/lockstep.py` |
| published result of a run | seconds | the client's numbers of any run, from the job bucket | `musespark-optimization/analysis/fetch_results.py` |
| pod logs in Cloud Logging | minutes, no cluster time | every `Decode batch` line of a run with true timestamps, the fence counts, and a per-program device timeline of the decode | `musespark-optimization/analysis/podlog.py`, `stepmean.py`, `poolstep.py`, `launchlog.py` |
| client records joined to the batch trace | seconds | where a request waits before its first token | `musespark-optimization/analysis/stagejoin.py`, `reqstats.py` |
| attention ablation switches | one microbench each | share of QK, exp, PV and the empty loop | `SGLANG_TPU_RPA_ABLATE` [37 addendum, 44] |
| simulators | seconds | queueing and chunking ideas before a run | `repro/reqsim.py`, `repro/sweeptest.py`, `repro/eqchunk_sim.py` |

`repro/` is `benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/` in this repo.

A job's outputs stay in `gs://cloud-devkit/jobs/<job>/` after the job is deleted: `logs/` has the bench log with
the published result, `outputs/` has the client's per-request records and the prefill batch traces, and
`recipe.yaml` is the configuration that ran. The archived server log there is only the last minutes, and the
collector's samples keep about one `Decode batch` line in eight. Cloud Logging has the pods' whole output while
it retains it (project `cloud-tpu-shared-capacity`, pod `<job>-sglang-server-0-1-*` for the decode), minus
stretches of about 22 s that it drops. Look there before asking for a profiling run.

## 8. Verified and not verified

Verified on 2026-12-03:

- every journal number here was copied from the cited entry while re-reading entries 1 to 61 at `27b9eadd`;
- Anvil rounds 1 to 5 were read from the results bucket (sweep ids in [references/anvil.md](references/anvil.md));
- code facts at `eb2d5df71c`: the Muse dense linears take `quant_config=None`; `fp8_weight_linear.py` has
  `_MAX_ROWS = 64`; `fp8_linear.py` has `apply_tpu_fp8_linear`;
- the five bundled recipes ran in rounds 1, 2, 3 and 5; only their docstrings were edited afterwards;
- both bundled patches pass `git apply --check` on `eb2d5df71c` and on the branch head `c4bc2118e1`;
- `read_round.py` was run against the real bucket after it was generalized for this skill;
- the pod and request figures of sections 2 and 3 are the output of the scripts in
  `musespark-optimization/analysis/` on the saved logs and on the job outputs in the bucket;
- the best P/D point was repeated: 27,219 and 27,031.

Not verified:

- the dense patch has never run on a TPU, and there is no accuracy run for it;
- that the buffered stage hand-off or the overlapped KV hand-off starts in this pairing, and what either gives
  (PLAN.md, section 8.2);
- the SP + TP prefill in serving, and the partial recall on TPU;
- `run_on_vm.sh` and `vm_submit.sh` were generalized for this skill after their last real use (host alias,
  environment variables, one argument per sweep): tested only against stub `ssh`, `curl` and `anvil` commands;
- the branch head `c4bc2118e1` is three commits past `eb2d5df71c` (the ablation switches of entry 44 and two
  offload commits); the recipes pin `eb2d5df71c` and no timing was repeated on the head;
- nobody outside the session that wrote this skill has used it yet.

Update this section when one of them is settled.
