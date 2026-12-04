---
name: musespark-perf
description: Performance tuning of Muse Spark P/D serving on TPU7x (PP8 prefill, TP8 megakernel decode, AgentX trace replay). Holds where the time goes, every lever already measured with its run id, the rules that prevent a wasted run or a wrong prediction, and how to probe kernels on Anvil. Use when asked to speed up the Muse Spark prefill, decode or P/D curve, before proposing or predicting a config or kernel change for it, or when reading an Anvil result or schedule dump for these kernels. Don't use for submitting cdk jobs on gsc (use cdk-gsc) or for other models.
---

# Muse Spark P/D perf tuning on TPU7x

Written 2026-12-03 from entries 1 to 61 of
[JOURNAL.md](../../benchmarks/2026-12-01-musespark-pd-perf-analysis/JOURNAL.md) (this repo at `27b9eadd`) and five
Anvil rounds run the same day. Numbers in brackets are journal entries. Kernel facts were read on the fork
`alisachen-google/sglang-torchtpu`, prefill branch `musespark-pd-prefill-wb` at `eb2d5df71c`; the Anvil runners had
jax 0.10.2 and libtpu 0.0.50. Sections 2, 3 and 6 were revised the same evening, after the saved server logs
were re-read for [PLAN.md](../../musespark-optimization/PLAN.md). Section 8 lists what is not verified.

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
| P/D best | 27,219 | 115.2 | `j-39b8b5fc-9b80-4346-875c`: concurrency 48, cap 16, prefill pool 76 GB; one run |
| P/D near 130 | 26,276 | 131.0 | `j-ab30f38f-a8e9-4724-a40e`: concurrency 48, cap 12 |
| TPU aggregated | 43,552 | 115.5 | `j-efba50e6-8112-4bd1-8628`; 1.60x above the P/D best |
| GPU VR200 | 165,142 | 120.3 | dashboard sheet named in the journal |

What moved the curve, in order:

1. Decode running cap 8: p90 interactivity 62.6 to 118.6 at concurrency 32 for 4.1% of throughput [5].
2. 4-token verify: +9.6% to +12.6% throughput, +14.2% to +24.3% interactivity [17].
3. Megakernel v2 decode: +14.5% to +25.4% throughput at concurrency 32 to 48 [24, 26].
4. Prefill host pool 60 to 76 GB at concurrency 48: +9.5% throughput, one run [60].

At this point neither pod is saturated: the prefill idles 15% of the time and the decode runs at its cap 32% of
the time (PLAN.md, section 2). "The prefill is the bottleneck" held with the 60 GB pool. `HANDOFF.md` and
`PREFILL_PD_OPTIMIZATION.md` predate entry 46. Three of their statements are out of date: that one, "every
configuration lever is null", and the dropped item "a larger host pool at concurrency 48" (it is item 4 above).

## 3. Where the time goes

A prefill tick is one 4,096-token chunk through one stage (7 or 8 layers on one device). At the timed hour's
mean context of 172K it costs about 246 ms of device time [36, 40]:

| part | ms | share | state |
|---|---|---|---|
| global attention | 135 | 55% | at two chip limits at once; every variant short of a redesign measured slower |
| experts (`gmm_v2`) | 48.5 | 20% | bound by unpacking and scaling fp4 weights on the vector unit; no variant faster |
| small ops (about 1,250) | 26 | 10% | 8 to 10 ms avoidable, in three separate changes |
| dense matmuls | 19 | 8% | bf16 x bf16 today; fp8 x fp8 is 1.6x to 1.8x faster and changes numerics |
| window attention | 5.5 | 2% | serving block shape is the best tried |

On the wall a tick costs more. The PP hand-off is a lockstep wave, so every stage waits for the slowest batch in
the pipeline: 1.31x by one fit, 1.10x by another [33, 39]. The mean launch interval while busy is 277 to 285 ms
in the runs at concurrency 48. Batches carry 3.4K tokens on average with the 60 GB pool and 2.4K at the best
point, where chunks shrink by design when little work is pending.

A request at the best point takes 16.4 s: 7.7 s until its KV is on the decode (bootstrap wait 1.9 s, prefill
queue 1.8 s, 4.0 s from the first launch to the landing), 0.9 s of decode queue, 7.8 s of decode. The client's
first token comes about 2 s after the decode could send it: it waits for the prefill's release. A lane's cycle is
20.8 s + 0.775 x response time over 11 runs, so a saved second is worth about 1.3% of throughput once the decode
queue has reacted. Tables and model: PLAN.md, sections 2 and 3.

Decode: a step costs 8.5 ms + 1.18 ms per running request [24]. At the best point the decode gives 84% of its
output at the cap and is at the cap 32% of the time.

The saved server logs are samples: 39% to 91% of the timed hour. Scale hourly totals by the coverage. The
journal's "about 10K computed tokens per second in every run" [42, 43] is an unscaled sum.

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
| 24 | After every landed change, re-read both pods' state before sizing the next lever. | Prefill items were sized for a saturated prefill; with the 76 GB pool it idles 15% and a kernel item is worth under +1%. |
| 25 | A kernel saving is not a throughput gain. Ask where a request waits, then convert. | Dense fp8 was reported as 3.5% to 4% (its share of the tick); on the curve it is +0.5% to +0.8%. |
| 26 | Saved server logs are samples. Scale totals by the coverage, or use ratios. | "About 10K computed tokens per second in every run" [42, 43] was an unscaled sum. |
| 27 | Check a model on a quantity it was not given. A fitted constant that varies across your own runs means the model is wrong. | The first cycle model took each run's think time as an input: its checks passed while that think time ran from 17 s to below zero. |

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
[PLAN.md](../../musespark-optimization/PLAN.md) (version 2.1, 2026-12-03). It supersedes any order implied here:
at the best point a prefill kernel item is worth under +1% of throughput. The larger items that need no new
kernel are more lanes with a host pool that holds them, the bootstrap wait and the decode step. This table keeps
the evidence for each direction.

| # | direction | ceiling | evidence so far | missing |
|---|---|---|---|---|
| 1 | SP + TP megakernel prefill as the P/D prefill engine | prefill 1.4x or more (journal prediction) | kernel timing only: 17,400 tok/s at 131K context in another user's Anvil sweep, against about 10,000 served by PP8 [47] | never served; needs the owner's word; `repro/submktp.sh` |
| 2 | buffered PP hand-off, no lockstep | 1.10x to 1.31x [33, 39] | batch traces and a simulation | a stage-to-stage transport torch_tpu does not have [27] |
| 3 | fuller prefill batches | none shown | 3.4K tokens per batch at 60 GB, 2.4K at the best point; chunks shrink by design when little is pending | not a lever as stated; ordering and the in-flight limit did not help [22, 33] |
| 4 | dense projections in fp8 (W8A8) | 8.7 to 9.9 ms per tick at 4,096 rows; +0.5% to +0.8% on the curve | 1.59x to 1.84x per projection on the torch path, rms error 3.8% (round 5) | accuracy run, then a serving A/B |
| 5 | small ops | 8 to 10 ms per tick [40] | attribution only | a one-stage bench |
| 6 | attention redesign: QK and PV interleaved in small key blocks, ALU exp per register | 24 ms per tick on paper; 5 to 14 expected if it works; about one chance in four | paper only | a compile-only probe |
| 7 | experts as W4A8 with block-256 scales | unknown at serving routing; 1.3 ms per tick at skew 0.5 | 3% faster at skew 0.5, 9% slower at uniform (round 1) | one sweep at skew 1.0; numerics |
| 8 | decode step | 5% off the step is +2.5% throughput (model) | decode at its cap 32% of the time at the best point | tuned 4-token plan for every row count [25]; the per-request slope is the megakernel author's area |
| 9 | time until the KV is on the decode (7.7 s) | landing -1 s is +1.3% (model) | bootstrap wait 1.9 s; 4.0 s from launch to landing for 9 to 10 ticks of compute | per-request stage timings (`enable_request_time_stats_logging`); then the bootstrap consensus |
| 10 | more lanes | 52 lanes: +3.5% to +4.0% (model) | decode at its cap 32% of the time; host pool needs 0.19M tokens per lane | window share 0.30 on the prefill; the decode KV pool is the wall after about 52 |

Item 4 is below the 4% noise of a serving run: read the dense op time in the batch trace or xprof, not the
throughput. It changes numerics, so it is the owner's decision; the gate is
[accuracy-gate.md](../../musespark-optimization/accuracy-gate.md). No accuracy run has been done.

Results to read first, submitted but not in the journal at entry 61: the repeat of the best point
`j-8f160f96-a4e0-4de6-933a` and the partial-recall run `j-1219b6b8-57f1-455a-845b`.

## 7. Tools

| tool | turnaround | answers | where |
|---|---|---|---|
| cdk serving run on gsc | about 125 min | the only proof of a serving gain | `repro/submix*.sh`, `repro/autofin.sh`, cdk-gsc skill |
| cdk microbench `muse-mk-bench-alisachen` | 5 min plus queue | wall time of one kernel, one variant per job | `repro/rpabench.sh`, `repro/gmmbench.sh`, `repro/opsbench.sh` |
| Anvil sweep | minutes | device time per case, xprof ops, schedule dumps, compile-only | [references/anvil.md](references/anvil.md), [anvil/](anvil/) |
| per-batch prefill trace | rides on a serving run | tick time and context of every batch | `MUSE_PREFILL_BATCH_TRACE=<dir>`, `repro/lockstep.py` |
| attention ablation switches | one microbench each | share of QK, exp, PV and the empty loop | `SGLANG_TPU_RPA_ABLATE` [37 addendum, 44] |
| simulators | seconds | queueing and chunking ideas before a run | `repro/reqsim.py`, `repro/sweeptest.py`, `repro/eqchunk_sim.py` |

`repro/` is `benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/` in this repo.

## 8. Verified and not verified

Verified on 2026-12-03:

- every journal number here was copied from the cited entry while re-reading entries 1 to 61 at `27b9eadd`;
- Anvil rounds 1 to 5 were read from the results bucket (sweep ids in [references/anvil.md](references/anvil.md));
- code facts at `eb2d5df71c`: the Muse dense linears take `quant_config=None`; `fp8_weight_linear.py` has
  `_MAX_ROWS = 64`; `fp8_linear.py` has `apply_tpu_fp8_linear`;
- the five bundled recipes ran in rounds 1, 2, 3 and 5; only their docstrings were edited afterwards;
- both bundled patches pass `git apply --check` on `eb2d5df71c` and on the branch head `c4bc2118e1`;
- `read_round.py` was run against the real bucket after it was generalized for this skill;
- the pod and request figures of sections 2 and 3 are the output of `musespark-optimization/analysis/regime.py` on
  the saved logs.

Not verified:

- the dense patch has never run on a TPU, and there is no accuracy run for it;
- the best P/D point is one run;
- the SP + TP prefill in serving, and the partial recall on TPU;
- `run_on_vm.sh` and `vm_submit.sh` were generalized for this skill after their last real use (host alias,
  environment variables, one argument per sweep): tested only against stub `ssh`, `curl` and `anvil` commands;
- the branch head `c4bc2118e1` is three commits past `eb2d5df71c` (the ablation switches of entry 44 and two
  offload commits); the recipes pin `eb2d5df71c` and no timing was repeated on the head;
- nobody outside the session that wrote this skill has used it yet.

Update this section when one of them is settled.
