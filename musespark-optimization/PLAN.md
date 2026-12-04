# Muse Spark P/D on TPU7x: optimization plan, version 2

Written 2026-12-03 20:30 PST from the saved server logs of 13 serving runs (journal entries 24 to 61, this repo at
`b7dc44c`) and the five Anvil rounds of the same day. It replaces the lever ranking of
[PREFILL_PD_OPTIMIZATION.md](../benchmarks/2026-12-01-musespark-pd-perf-analysis/PREFILL_PD_OPTIMIZATION.md), which
was written for the 60 GB host pool. Code facts were read on the fork `alisachen-google/sglang-torchtpu`, branch
`musespark-pd-prefill-wb` at `c4bc2118e1`. Numbers in brackets are journal entries. Section 9 lists what is not
verified. What was already tried is in the [detours](../skills/musespark-perf/references/detours.md).

## 1. Answer first

1. At the best point (27,219 tok/s per chip at p90 interactivity 115.2, `j-39b8b5fc-9b80-4346-875c`: 48 lanes,
   decode cap 16, prefill pool 76 GB) neither pod is saturated. The prefill is idle 15% of the time. The decode
   runs at its cap 32% of the time and puts out 84% of what it gives at the cap. "The prefill is the bottleneck"
   was true with the 60 GB pool. It is not true at this point.
2. A lane spends 32.8 s per request: 14.6 s of think time that is in the trace, 10.4 s to the first token, 7.8 s
   decoding. About 8 of the 10.4 s are neither compute nor queueing. They are the P/D hand-over of a pipeline
   prefill: 1.9 s waiting for the bootstrap, 2.6 s for the chunk to cross the 8 stages, 3.6 s until the request
   is released.
3. With today's decode, all prefill-side work together is worth at most +6% to +7% at this point, because the
   decode queue takes over. A prefill kernel item is worth about +1%.
4. Decode step time has about three times the leverage of prefill time. 5% off the step gives +3.2% throughput
   and 5% more interactivity; 10% off gives +6.2%.
5. The two large prefill-side items are structural and not measured: taking the bootstrap and release consensus
   off the pipeline ring (+2% to +4%), or a TP8 megakernel prefill, which has no ring and no 8-stage crossing
   (+4% to +6%). With a 10% faster decode step and cap 18 on top, the model gives +16%: 31.6K at about 117.
6. The aggregated reference (43,552 at 115.5) is not reachable with one 4-chip decode pod of today's speed: at
   cap 16 that pod gives 1,853 tok/s of output, which is 32.5K tok/s per chip if it never idles.

## 2. What the saved logs say

Method: [analysis/regime.py](analysis/regime.py) over `benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/`;
full output in [analysis/regime-2026-12-03.txt](analysis/regime-2026-12-03.txt). Three things to know about it:

- The saved logs are samples. The prefill lines kept by the collector cover 39% to 91% of the timed hour (the
  sum of the launch intervals they report). Hourly totals below are divided by that coverage.
- Queue lengths are means over the logged batches, weighted by the launch interval. Seconds per request are a
  queue length divided by requests per second (Little's law).
- Requests per second of the 76 GB runs are not in the journal. They are derived from tok/s per chip with the
  tokens per request of the 60 GB run at the same concurrency (143K assumed at 56 lanes).

### 2.1 A lane's cycle

Cycle = lanes / requests per second. Think = cycle - TTFT - decode.

| run | req/s | cycle s | think | TTFT | decode |
|---|---|---|---|---|---|
| 32 lanes, 76 GB `j-678ab24b-0c38-4654-a820` | 1.134 | 28.2 | 17.2 | 6.1 | 4.9 |
| 40 lanes, 76 GB `j-ac1ad226-ea02-41ad-808a` | 1.313 | 30.5 | 16.5 | 7.2 | 6.7 |
| 48 lanes, 76 GB `j-39b8b5fc-9b80-4346-875c` (best) | 1.463 | 32.8 | 14.6 | 10.4 | 7.8 |
| 48 lanes, 60 GB, mean of three [33] | 1.317 | 36.5 | 14.1 | 15.6 | 6.8 |
| 56 lanes, 76 GB `j-285b8d6e-d404-47d8-8b7d` | 1.350 | 41.5 | 9.9 | 23.1 | 8.5 |
| 64 lanes, 80 GB `j-c0c11280-f7ff-46e6-97bc` | 1.166 | 54.9 | 3.5 | 43.2 | 8.3 |

Think is what a lane spends outside the request: the client replays the trace's idle gap before the lane's next
request (the scenario caps a gap at 300 s). It is 45% of the cycle at the best point and no server change
touches it.

### 2.2 TTFT by stage, rebuilt from queue lengths

| run | bootstrap | prefill queue | pipeline | hand-over | decode queue | sum | measured |
|---|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 0.97 | 0.53 | 2.44 | 2.14 | 0.02 | 6.1 | 6.1 |
| 40 lanes, 76 GB | 1.28 | 0.54 | 2.44 | 2.85 | 0.30 | 7.4 | 7.2 |
| 48 lanes, 76 GB (best) | 1.87 | 1.82 | 2.56 | 3.59 | 0.97 | 10.8 | 10.4 |
| 48 lanes, 60 GB, mean of three | 2.14 | 5.97 | 2.68 | 3.98 | 1.11 | 15.9 | 15.6 |
| 48 lanes, 60 GB, 8192 chunks | 4.66 | 7.33 | 4.19 | 4.99 | 0.54 | 21.7 | 21.0 |
| 56 lanes, 76 GB | 5.58 | 7.31 | 2.72 | 4.35 | 6.46 | 26.4 | 23.1 |

The sum is within 4% of the measured mean TTFT in all nine runs at 32 to 48 lanes. It is 14% high at 56 lanes
and 37% to 47% high at 64, where the prefill's bootstrap queue and the decode's pre-allocation queue hold the
same waiting request.

What each column is:

- **bootstrap**: the prefill's bootstrap queue. A request waits there until every stage agrees that the decode
  has answered the handshake.
- **prefill queue**: the scheduler's waiting queue.
- **pipeline**: computed, not logged: the launches of the request's chunks plus 8 stage ticks.
- **hand-over**: the in-flight queue of rank 0, from rank 0's result of the last chunk to the release.
- **decode queue**: waiting for one of the decode's running slots, plus waiting for decode KV pages.

Even at 32 lanes, with almost no queueing, TTFT is 6.1 s, of which bootstrap, pipeline and hand-over are 5.6 s.
From the first launch to the release a request takes 18 to 24 ticks in every run; its own compute needs 9 to
10 (its chunks plus the 8 stages). My reading of the pipeline event loop (`scheduler_pp_mixin.py`, "Prefill
Server Schedule") is that the rest is consensus: the bootstrap and release lists travel around the ring of
stages, one stage per tick. That reading is not confirmed with timestamps (section 9).

### 2.3 Prefill pod

| run | idle | tick ms, mean (median) | tokens per batch | computed per request | computed share | queue |
|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 27% | 253 (163) | 1,628 | 4,287 | 2.79% | 0.6 |
| 40 lanes, 76 GB | 21% | 261 (190) | 2,005 | 4,735 | 3.11% | 0.7 |
| 48 lanes, 76 GB (best) | 15% | 281 (222) | 2,380 | 5,052 | 3.38% | 2.7 |
| 48 lanes, 60 GB, three runs | 4% to 10% | 277 to 285 (240 to 249) | 3,370 to 3,469 | 8,632 to 8,773 | 5.9% to 6.0% | 7.4 to 8.6 |
| 56 lanes, 76 GB | 11% | 293 (257) | 3,317 | 7,514 | 5.49% | 9.9 |
| 64 lanes, 80 GB | 12% | 298 (265) | 3,857 | 9,877 | 7.40% | 16.6 |

Idle is the share of time in launch intervals above 1.5 s. Requests that compute a whole prompt from zero (over
8K tokens, no cached prefix) per hour: 104, 132 and 158 at 32, 40 and 48 lanes with 76 GB (7.6M to 8.5M tokens);
242 to 250 at 48 lanes with 60 GB (25M tokens); 206 at 56 lanes (20M tokens).

### 2.4 Decode pod

Time averages over the logged steps, each weighted by its step time.

| run | running | at the cap | output tok/s | output at the cap | queue | in transfer | KV pool, mean / p90 |
|---|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 5.6 | 3% | 1,175 | 1,908 | 0.0 | 4.7 | 0.30 / 0.49 |
| 40 lanes, 76 GB | 8.9 | 14% | 1,420 | 1,890 | 0.4 | 7.0 | 0.45 / 0.66 |
| 48 lanes, 76 GB (best) | 11.5 | 32% | 1,550 | 1,853 | 1.3 | 11.1 | 0.60 / 0.84 |
| 48 lanes, 76 GB, cap 12 `j-ab30f38f-a8e9-4724-a40e` | 9.7 | 53% | 1,474 | 1,675 | 4.1 | 9.8 | 0.60 / 0.83 |
| 56 lanes, 76 GB | 11.5 | 46% | 1,512 | 1,888 | 4.4 | 16.7 | 0.75 / 0.98 |
| 64 lanes, 80 GB | 9.6 | 33% | 1,322 | 1,832 | 3.3 | 24.2 | 0.76 / 0.98 |

### 2.5 What follows from the tables

- **Why 76 GB helped.** At 48 lanes the pool cut the prefill's work per request from 8.7K to 5.1K computed tokens
  and its queue wait from 6.0 s to 1.8 s. Whole-prompt recomputes fell from about 246 to 158 per hour. At 48
  lanes they are now at the level of 32 and 40 lanes, so little cache gain is left at this concurrency.
- **Why 56 lanes is past the knee.** Three limits arrive together: the prefill recomputes again (7.5K tokens per
  request), the decode is at its cap 46% of the time, and the decode's KV pool is full (p90 usage 0.98, 4.3
  requests waiting for pages).
- **The decode reserves KV early.** A request holds decode KV pages from its arrival, through the whole prefill.
  At the best point 11.1 requests are "in transfer" on average and hold a quarter of the decode pool. The policy
  that allocates when the prefill completes needs the optimistic prefill, which the server turns off for a
  pipeline prefill ("Optimistic prefill does not support pp_size > 1", `serving_hook.py`).
- **p90 interactivity is the rate at the cap.** It is 115.2 where the output at the cap is 1,853 / 16 = 115.8
  tok/s per request. It was 10% lower (103.7, 105.6) only in the two runs where the decode pool was full.

## 3. How the predictions are made

A small closed-loop model, [analysis/cycle_model.py](analysis/cycle_model.py):

    requests per second = lanes / (think + prefill-side TTFT + decode queue + decode time)
    decode time  = K_D x step(running),  step = 8.5 + 1.18 x running  ms  [24],  running = requests per second x decode time
    decode queue = KAPPA x the Erlang C wait for `cap` slots

K_D and KAPPA are fitted on the best run. Think time and prefill-side TTFT are inputs. Checks on eight other
runs, with each run's own think time and prefill-side TTFT ([output](analysis/cycle_model-2026-12-03.txt)):

| run | req/s measured | model | error |
|---|---|---|---|
| 32 lanes, 76 GB | 1.134 | 1.106 | -2.4% |
| 40 lanes, 76 GB | 1.313 | 1.321 | +0.6% |
| 40 lanes, 60 GB | 1.314 | 1.323 | +0.7% |
| 48 lanes, 60 GB (three runs) | 1.344, 1.327, 1.279 | 1.369, 1.362, 1.308 | +1.9%, +2.6%, +2.3% |
| 48 lanes, 60 GB, 8192 chunks | 1.198 | 1.211 | +1.1% |
| 48 lanes, 76 GB, cap 12 | 1.413 | 1.367 | -3.3% |

So the model places throughput within about 3%. Its weak part is the decode queue: it gives 0.1 to 0.2 s where
the 60 GB runs measured 1.0 to 1.2 s, and 4.4 s for cap 12 where 3.1 s was measured. Ranges below vary that
factor from 0.6 to 1.5. A prediction under 2% is below both the model error and the 4% spread of one serving run
[33]: it can only be confirmed on the stage it changes (an op time, a queue length), not on the curve.

What a change is worth at the best point, by the model:

| change | throughput | range | tok/s per chip |
|---|---|---|---|
| prefill-side TTFT -0.5 s | +0.7% | 0.0 to +1.4 | 27.4K |
| -1 s | +1.3% | +0.6 to +2.1 | 27.6K |
| -2 s | +2.5% | +1.7 to +3.4 | 27.9K |
| -4 s | +4.3% | +3.3 to +5.4 | 28.4K |
| -6 s | +5.6% | +4.6 to +6.8 | 28.8K |
| -8 s (all of bootstrap, pipeline and hand-over) | +6.6% | +5.5 to +7.8 | 29.0K |
| decode step x 0.97 | +1.9% | +1.4 to +2.5 | 27.7K |
| decode step x 0.95 | +3.2% | +2.7 to +3.7 | 28.1K |
| decode step x 0.90 | +6.2% | +5.9 to +6.5 | 28.9K |
| cap 18, step unchanged | +1.4% | | 27.6K, interactivity x 0.92 |
| TTFT -4 s and decode step x 0.95 | +8.9% | +7.9 to +10.0 | 29.6K |
| TTFT -4 s, decode step x 0.90, cap 18 | +16.0% | +15.4 to +16.6 | 31.6K, interactivity x 1.02 |
| TTFT -6 s, decode step x 0.80, cap 20 | +31% | | 35.7K, interactivity x 1.07 |

Prefill-side seconds lose value as they are removed, because the decode queue grows (1.0 s today, 3.0 s at
-4 s). A faster decode step shortens both the decode time and its queue. A shorter prefill tick shortens every
stage that is counted in ticks (8.0 s at the best point) and the prefill queue: about 0.2 s of TTFT per 1% of
tick, which is +0.25% throughput.

## 4. Levers, with predictions at the best point

"Odds" is my estimate that the direct effect appears at the stated size. Throughput is against 27,219.

### 4.1 Hand-over and engine (the largest prefill-side items)

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| H1 | bootstrap and release consensus by one direct exchange instead of the ring | TTFT -1.5 to -3.7 s | +2% to +4% | code reading and logged queues | 35% |
| H2 | TP8 megakernel prefill (SP + TP) as the prefill pod | TTFT -3.7 to -6.5 s | +4% to +6% | another user's kernel timings [47]; never served | unknown until served |
| H3 | buffered hand-off between stages, no lockstep | tick -10% to -20% | +2% to +3.5% | simulation [39] | needs a transport |

- H1 and H2 remove the same seconds: do not add them. Both are structural, so the numbers are what the model
  gives if the seconds go, not a forecast that they will.
- H2 also allows the optimistic prefill and the allocation of decode KV when the prefill completes, which is
  what 52 lanes and more need. It keeps 8192-token chunks, which hurt TTFT under PP8 [42]. The run is prepared
  (`repro/submktp.sh`, entry 47) and needs the owner's word.

### 4.2 Decode

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| D1 | tuned 4-token plan for every row count, not only 16, 32 and 64 rows | mean step -2% to -4% | +1% to +2% | microbench at 24 and 48 rows: 1.03x, 1.075x [25] | 60% |
| D2 | megakernel step at long context (the per-request slope) | step -10% | +6.2%, interactivity +11% | none of ours; the megakernel author's area | unknown |
| D3 | decode KV: larger pool, or pages reserved when the prefill completes | lifts the limit at 52 lanes and more | none at 48 lanes | pool p90 0.84 at 48, 0.98 at 56 | unknown |

- D1: at the best point the decode runs 5 to 15 requests about half of the time, where the tuned defaults are
  off except at 8. Outputs were not compared when the plan was timed [25].
- D2 converts into throughput twice: directly, and through a higher cap at the same interactivity.

### 4.3 Configuration

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| C1 | window share of the host pool 0.45 to 0.30 (full-KV pool 10.2M to 13.0M tokens) | none at 48 lanes; at 56, prefill work back to about 5K per request | 0 to +0.5% at 48 lanes | recompute by concurrency (2.3); share 0.30 ran once at 60 GB [14] | 60% at 56 lanes |
| C2 | 52 lanes with C1 | prefill-side TTFT +0 to +1 s | +1% to +3% | model | 50% |
| C3 | cap 14 or 18 | moves along the curve | -2.7% / +1.4% | model; cap 12 measured -3.5% [61] | |

- C1 was closed in entry 14 as "+0.9%, inside the spread". That was with the v1 decode at cap 8, where the cache
  was not the limit. `agentic.py` sets 0.45 for the prefill role.
- 44 and 52 lanes at share 0.45 were submitted in entry 60 (`j-9eb44374-88b3-46aa-b712`,
  `j-66dbfd95-3be7-4203-89ce`); their results are the baseline for C2.

### 4.4 Prefill kernels (small at this point)

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| P1 | dense projections in fp8 (W8A8) | tick -6 to -9 ms (2.2% to 3.3%) | +0.5% to +1.0% | Anvil round 5: 1.59x to 1.84x per projection | 80%; accuracy open |
| P2 | small ops, three changes | tick -5 to -10 ms | +0.4% to +1.1% | attribution only [40] | 50% |
| P3 | experts as W4A8 with block-256 scales | tick -1.4 to -3 ms | +0.1% to +0.3% | Anvil round 1 at skew 0.5 | 50% |
| P4 | attention redesign | tick -3 to -14 ms | +0.3% to +1.4% | paper only | 25% |

- The saving of P1 to P3 goes with the rows of a batch. At the best point 35% of the batches carry 1,024 tokens
  or fewer and 49% more than 2,048, so the mean saving is 68% to 100% of the 4096-row figure.
- All of P1 to P3 together: TTFT -0.75 to -1.8 s, +1% to +2.3%.
- These were sized for a saturated prefill. They regain their value where the prefill is the bound: at 56 lanes
  and more, or with a second decode pod.
- P1 changes numerics: [accuracy-gate.md](accuracy-gate.md).

## 5. Order of work

| step | what | cost | expected |
|---|---|---|---|
| 0 | read the runs already finished: repeat of the best point `j-8f160f96-a4e0-4de6-933a`, 44 and 52 lanes | none | is 27.2K one run or two; where the peak is |
| 1 | stage timestamps of one run: bootstrap, queue, compute, transfer, release, decode admission | an hour, no TPU | settles H1 against H2, and the pipeline / hand-over split |
| 2 | C1 at 48 and 52 lanes | 2 serving runs | 27.2K to 28.0K |
| 3 | D1: microbench at the row counts that occur, then one serving run read on the step table | half a day | +1% to +2% |
| 4 | H2 or H1, the owner's choice | H2: one run; H1: scheduler work on the pipeline loop | H1: 27.8K to 28.3K; H2: 28.3K to 28.9K |
| 5 | D2 with the megakernel author; then cap 18 | not ours | 31K to 32K at about 115 with step -10% |
| parked | P1 to P4, H3 | | until the prefill is the bound again |

What would refute the plan's premise, to check at step 1: if bootstrap plus hand-over turn out under 2 s per
request in the stage timestamps, H1 is void and section 2.2 mislabels a wait that sits elsewhere.

## 6. Ceilings

| bound | value | meaning |
|---|---|---|
| decode at cap 16, never idle | 1,853 tok/s of output, 32.5K tok/s per chip (+19.5%) | no prefill-side change passes it |
| all hand-over latency gone, decode as today | +6.6% (29.0K) | H1, H2, H3 and P1 to P4 together stay under it |
| think time | 14.6 s of 32.8 s | lanes are the free variable; above 48 they need C1 and D3 |
| aggregated reference | 43,552 at 115.5 on 4 chips | 1.60x; needs a faster decode kernel or another chip split |

## 7. Corrections to earlier statements

| statement | where | what the logs say |
|---|---|---|
| "The prefill is the bottleneck"; filling the decode needs the prefill 1.29x to 1.36x faster | journal 35, plan of 2026-12-03, the musespark-perf skill | true at 60 GB; at 76 GB the prefill idles 15% and the decode is at its cap 32% of the time |
| "The prefill computes about 10K tokens per second in every run" | journal 42, 43; the skill | unscaled sums over sampled logs; scaled: 11.0K to 11.7K at 48 lanes with 60 GB, 7.4K with 76 GB |
| dense fp8 is worth 3.5% to 4% | my report of round 5 | that is its share of the tick; on the curve it is +0.5% to +1.0% |
| "Batches carry 3,382 of 4,096 tokens" | the skill | 3.4K at 60 GB; 2.4K at the best point, because chunks shrink when little work is pending (by design) |

The dense figure failed two steps of the prediction checklist: the regime had changed (the 76 GB runs were not
re-read), and prefill time was taken as throughput without asking where a request waits.

## 8. Reproduce

    python3 musespark-optimization/analysis/regime.py        # tables of section 2
    python3 musespark-optimization/analysis/cycle_model.py   # checks and predictions of section 3
    python3 musespark-optimization/analysis/pfstats.py benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/<job>.p.txt.gz
    python3 musespark-optimization/analysis/dstats.py  benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/<job>.d.txt.gz

Standard library only. `regime.py` holds the headline numbers of each run, copied from the journal.

## 9. Verified and not verified

Verified on 2026-12-03: the tables of section 2 and 3 are the output of the scripts on the logs at `27b9eadd`;
the launch interval of a batch is its new tokens over the logged input throughput (`metrics_reporter.py`,
`report_prefill_stats`); the window share 0.45 and the 60 GB default are in `agentic.py`; the optimistic prefill
is turned off for `pp_size > 1` in `serving_hook.py`; the bootstrap and release lists are passed from stage to
stage in `scheduler_pp_mixin.py`.

Not verified:

- that the ring consensus is what the bootstrap and hand-over seconds are spent on. No timestamps were read.
  The pipeline and hand-over columns may overlap by up to 7 ticks, or about 2 s are unlogged.
- requests per second of the 76 GB runs (derived, see section 2), and so their think time, within about 2%;
- the model beyond the range it was checked in: 32 to 48 lanes, caps 12 and 16, decode at 60% to 84% of its
  at-cap output;
- every "direct effect" of H1, H2, H3, D2, D3 and P4: none has a probe yet;
- the best point itself is one run.
