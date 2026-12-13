# KV offload to decode DRAM: why the fixes made serving worse (post-mortem, 2026-12-13)

Read-only analysis of eleven nap-queue runs of 2026-12-12/13 (1P:2D 60 lanes, 1P:1D 64 lanes, 2,700 s timed
phase) and of the code on `muse-main-offload-fixes`. Sources: each run's `diag-prefill.txt.gz`,
`diag-decode.txt.gz`, aiperf `profile_export.jsonl` and summary JSON under
`gs://ubench-logs/alisachen-tpu7x/muse-pd/<run>/outputs/`. Extracts and the scripts that produced every table
are in `/mnt/disks/scratch/alisachen/tmp/lad/offpm/` (`scripts/budget.py`, `tables.py`, `uncached.py`,
`events.py`, `midnight.py`, `lostdiag.py`, `series.py`). All prefill counters are rank 0. "Timed phase" is the
client's profiling phase; "first 1,500 s" is the first 1,500 s of it. Statements marked *(inference)* are not
measured directly.

## 1. Summary

1. **The logged runs are not comparable as whole runs: all six crossed 00:00:00 UTC, and at that instant every
   session lost its cached prefix** (51 of 51 to 67 of 73 sessions that crossed midnight came back with fewer than
   4,096 cached tokens; 3 to 6 of 70 to 83 at a control instant ten minutes earlier). The "14% to 20% cost of the
   verification log", its errors and the hit rates of 0.89 to 0.93 are this event. Before midnight the logged
   old-behaviour run is the fastest of all (`ub-of-a-old60`: 28,766 tok/s per chip over the first 1,500 s against
   25,594 to 27,450 for the three unlogged old-behaviour runs). The log has no measurable cost.
2. The prefill is compute-bound: it credits a constant 30.2M to 31.1M uncached tokens per timed phase in all four
   unlogged runs. Requests per second are that constant divided by the uncached tokens per request, so **the
   only lever the offload has on throughput here is lost-prefix tokens per request**. Fix variant c raised them
   from 3.6M to 5.0M per phase (three old-behaviour runs) to 6.2M (`ub-of2-c60`); that alone is the measured
   -9% in requests.
3. Mechanism of the regression: in the old code declined pushes held the four push slots for 120 s each and
   blocked 87% of the steps at which a push could start (`ub-of-a-old60`). That stall was the only thing that
   made pushes select cold sessions. With it gone the pusher pushes every host-backed leaf about 13 s after its
   turn (183 s before), marks its whole path as the prefill's next host victim, and runs out of candidates.
   Sessions idle 120 to 300 s then lose their prefix on the prefill in 21% of returns instead of 2% to 5%.
4. Release-at-once alone (b) is the worst of the working variants (-11% before midnight): 80% of its tail pushes
   are declined once each and every decline turns into a whole re-send (106.5M tokens pushed in 1,500 s against
   30.7M). Variant d (recall-missing-only + host-only mark) is -27% before midnight: the host-only mark evicts
   the pushed tail after 41 s on average instead of 183 s.
5. Whether the offload is net positive at 1P:2D is not established: the two no-offload runs
   (`ub-of3-nooff60a`, `ub-of3-nooff60b`) had no result file at 02:50 UTC. The number to read from them is
   lost-prefix tokens per phase against the 3.6M to 5.0M of the offload runs.

## 2. The fixes we tried

Branch `muse-main-offload-fixes` on `muse-main-best-offload`; code in
`sglang_tpu/disaggregation/decode_dram_offload/`.

| Commit | What it changes | Switch (value used in the runs) | Intent | Expectation before running |
|---|---|---|---|---|
| `0d524a4c2b` | Verification log: watchers on five tree-core eviction methods, one line per push and per recall, gauges, copy-lifetime histogram; rank 0 only | `SGLANG_DRAM_OFFLOAD_VERIFY_LOG=1` (the six `ub-of-*` runs) | Measure what the cumulative lines cannot | No behaviour change, negligible cost |
| `8f2b40ddc9` | A tail push the decode declined before reading is retired in the step every rank holds the decline, instead of at the transfer deadline | `SGLANG_DRAM_OFFLOAD_DECLINED_PUSH_RELEASE=immediate` (b, c, d); `deadline` = old | Remove the pusher stall | Stall 22% to 38% of the time gone, push throughput x1.3 to x1.6 |
| `53cafda96f` | After a `prefix_missing` decline, push the same session whole in the same step | `SGLANG_DRAM_OFFLOAD_WHOLE_PUSH_ON_PREFIX_MISSING=1` (c, d) | No lost push after a decline | Declines stop costing a push |
| `b65bf084d6` | Decode accepts a tail push below a prefix it holds on its device (its host duplicate was reclaimed) | `SGLANG_DRAM_OFFLOAD_TAIL_PUSH_ON_RESIDENT_PREFIX=1` on the decodes (c, d) | Remove the cause of most `prefix_missing` declines | Declines down |
| `2e9518d9da` | A recall starts after the prefix the prefill holds on either tier, not only after its host-backed prefix | `SGLANG_DRAM_OFFLOAD_RECALL_MISSING_ONLY=1` (d) | Stop re-fetching device-resident KV | About a third fewer recalled tokens |
| `2baea506f3` | Victim mark ages only nodes that are in host RAM alone; counter of recalls of a path pushed within `SGLANG_DRAM_OFFLOAD_RECENT_PUSH_WINDOW_S` (default 300 s; the value the runs used was not checked) | `SGLANG_DRAM_OFFLOAD_VICTIM_MARK_HOST_ONLY=1` (d) | Stop a push from ageing device KV | Fewer self-inflicted recalls |

Overall prediction: hit rate up by at most 0.3 points at 60 lanes, a modest throughput gain. Falsifier written
down beforehand: "most evicted host tokens were already stored on a decode". It fired.

## 3. Benchmark results

### 3.1 Whole timed phase, verification log off (the only whole-run comparison that is valid)

| Run | Variant | tok/s per chip | vs `ub-of2-base60` | vs `ub-ax2-base60` | req/s | vs `ub-of2-base60` | p90 intvty | TTFT mean / p90 (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|
| `ub-of2-base60` | main + offload | 25,775 | | +6.7% | 2.284 | | 186.0 | 8.9 / 23.3 | 0 |
| `ub-ax2-base60` | same, a day earlier | 24,159 | -6.3% | | 2.118 | -7.3% | 190.1 | 10.8 / 29.5 | 0 |
| `ub-of2-old60` | fix branch, old release mode | 25,624 | -0.6% | +6.1% | 2.236 | -2.1% | 195.2 | 9.2 / 26.7 | 0 |
| `ub-of2-c60` | release at once + whole push + tail on resident prefix | 23,558 | -8.6% | -2.5% | 2.064 | -9.6% | 179.3 | 11.0 / 35.3 | 0 |

Noise: the two identical base runs differ by 6.7%. `ub-of2-c60` is 8.6% below one base and 2.5% below the
other. On tok/s alone the regression is not established; section 4.2 shows it on a more specific measure.

Three definitions of "hit rate" give different numbers for the same run; the table in the brief used the first:

| Run | Whole log incl. warm-up (prefill batch lines) | Timed phase (prefill batch lines) | Timed phase (client `cache_read` / prompt) |
|---|---|---|---|
| `ub-of2-base60` | 0.9438 | 0.9579 | 0.9628 |
| `ub-ax2-base60` | 0.9423 (brief) | 0.9572 | 0.9612 |
| `ub-of2-old60` | 0.9446 (brief) | 0.9589 | 0.9636 |
| `ub-of2-c60` | 0.9380 | 0.9523 | 0.9595 |

### 3.2 The runs with the verification log: an invalidation of every cached prefix at 00:00:00 UTC

| Run | Midnight at (s into the timed phase) | Sessions crossing midnight / of which came back with < 4,096 cached tokens | Same test 10 min earlier | req/s before / after | tok/s per chip before / after | Client hit rate before / after | Errors in timed phase (all after midnight) + in warm-up |
|---|---|---|---|---|---|---|---|
| `ub-of-a-old60` | 1,592 | 73 / 67 | 70 / 6 | 2.559 / 0.757 | 28,742 / 9,440 | 0.9629 / 0.8567 | 10 + 4 |
| `ub-of-b-rel60` | 2,055 | 59 / 56 | 70 / 3 | 2.126 / 0.184 | 24,076 / 2,746 | 0.9587 / 0.4577 | 15 + 0 |
| `ub-of-c-push60` | 2,045 | 51 / 51 | 74 / 6 | 2.325 / 0.293 | 26,953 / 3,069 | 0.9616 / 0.5133 | 20 + 5 |
| `ub-of-d-all60` | 1,613 | 70 / 65 | 79 / 5 | 1.817 / 0.390 | 20,614 / 5,257 | 0.9587 / 0.7478 | 9 + 0 |
| `ub-of-a-old64` | 1,947 | 68 / 63 | 75 / 3 | 1.928 / 0.215 | 31,560 / 4,572 | 0.9602 / 0.5124 | 33 + 7 |
| `ub-of-d-all64` | 1,838 | 72 / 67 | 83 / 6 | 1.429 / 0.317 | 23,460 / 6,353 | 0.9623 / 0.6627 | 26 + 6 |

- In the two minutes after midnight 18 to 38 sessions whose previous turn had hit 50K to 630K cached tokens seconds
  earlier return with `prefix=0 full_kv_hit=0` (for example `ub-of-a-old60`, conversation `...0538496c7e2a05`:
  turn 58 at 1,592 s cached 265,984 of 266,201; turn 59 at 1,631 s, 3.3 s later, cached 0 of 267,875, TTFT
  311 s). The unlogged runs have 1 to 3 such turns in a whole run, the same conversations every time (trace
  artefacts).
- Nothing was evicted: the prefill host pool stays full (`gauge host_used_tokens` 12.30M of 12.30M before and
  after), the eviction watchers count 0.6M host tokens lost and no `device_deleted` in that minute, and all eight
  ranks report identical eviction counters. The cached KV is intact and no longer matches the prompts.
- *(inference)* The rendered prompt changes with the date (for example a date in the chat template or system
  prompt), so every prompt diverges from its cached prefix near the start. Not verified: the template was not
  read. The few survivors keep 20,736 to 33,536 cached tokens (one keeps 258,816 in `ub-of-d-all60`).
- The errors (`InvalidInferenceResultError`: "No responses with actual content") are all within 8 minutes after
  midnight, behind a queue of whole-prompt recomputes; none occurs before midnight in any logged run. The "6
  errors" of `ub-ax-base64` are six warm-up requests, none in its timed phase.
- The three unlogged runs ran 00:40 to 02:15 UTC and `ub-ax2-base60` / `ub-ax-base64` the day before: none
  crossed midnight.

Consequence: every whole-run number of the logged set (tok/s, hit rate, errors, and the cumulative
verification counters quoted in OFFLOAD_TRACE.md) mixes 1,592 to 2,055 s of normal serving with 650 to 1,120 s
of rebuilding the cache. Below, the logged runs are read over their first 1,500 s only.

### 3.3 First 1,500 s of the timed phase, all runs (before midnight for every logged run)

Control = mean of the four old-behaviour runs (27,165 tok/s per chip, 2.378 req/s); they span -5.8% to +5.9%
around it.

| Run | Variant | Log | tok/s per chip | vs control | req/s | vs control | Client hit rate | Uncached tokens per request | TTFT mean / p90 (s) |
|---|---|---|---|---|---|---|---|---|---|
| `ub-of2-base60` | main + offload | off | 26,850 | -1.2% | 2.321 | -2.4% | 0.9637 | 4,998 | 5.7 / 14.4 |
| `ub-ax2-base60` | main + offload | off | 25,594 | -5.8% | 2.251 | -5.3% | 0.9625 | 5,080 | 7.3 / 18.8 |
| `ub-of2-old60` | old release mode | off | 27,450 | +1.0% | 2.405 | +1.2% | 0.9627 | 5,069 | 5.1 / 12.2 |
| `ub-of-a-old60` | old release mode | ON | 28,766 | +5.9% | 2.533 | +6.5% | 0.9636 | 4,923 | 3.6 / 7.9 |
| `ub-of-b-rel60` | release at once only | ON | 24,182 | -11.0% | 2.123 | -10.7% | 0.9611 | 5,270 | 9.2 / 25.7 |
| `ub-of2-c60` | b + whole push + tail on resident | off | 25,703 | -5.4% | 2.249 | -5.4% | 0.9628 | 5,065 | 7.0 / 19.1 |
| `ub-of-c-push60` | same as `ub-of2-c60` | ON | 26,894 | -1.0% | 2.331 | -2.0% | 0.9621 | 5,209 | 5.8 / 15.9 |
| `ub-of-d-all60` | c + recall missing only + host-only mark | ON | 19,750 | -27.3% | 1.769 | -25.6% | 0.9571 | 5,700 | 16.2 / 47.5 |

1P:1D 64 lanes, first 1,500 s: `ub-ax-base64` (log off) 28,381 tok/s per chip, 1.749 req/s; `ub-of-a-old64`
(log ON, old) 30,277, 1.846 (+6.7% tok/s against the base); `ub-of-d-all64` (log ON, all) 23,379, 1.460
(-20.3% tok/s, -18.8% req/s against the mean of the other two).

What this table supports, single runs each: the log does not cost throughput (the logged old run is above all
three unlogged ones at 60 lanes and above the base at 64); b and d are below the whole control range; both c
runs are inside it (their damage shows later in the run and in the 120 to 300 s bucket, section 4.2).

## 4. KV movement: base against fix

### 4.1 Budget over the whole timed phase, log off (rank 0 of the prefill; decodes summed)

| Quantity | `ub-of2-base60` | `ub-ax2-base60` | `ub-of2-old60` | `ub-of2-c60` | c vs `ub-of2-base60` |
|---|---|---|---|---|---|
| Requests completed (client) | 6,211 | 5,783 | 6,095 | 5,635 | -9.3% |
| Prompt tokens of completed requests (M) | 834.7 | 785.3 | 831.9 | 765.8 | -8.3% |
| Tokens computed new by the prefill (M) | 35.09 | 33.13 | 34.28 | 36.64 | +4.4% |
| Served from device hits (M) | 436.1 | 406.0 | 438.1 | 393.1 | -9.9% |
| Served from host hits = loaded host to device (M) | 361.8 | 334.3 | 361.1 | 338.6 | -6.4% |
| Backed up device to host at eviction / ahead (M) | 300.7 / 53.8 | 273.5 / 48.6 | 296.3 / 53.6 | 289.9 / 44.1 | -3.6% / -18% |
| Pushes started / stored / declined | 1,086 / 1,011 / 74 | 1,007 / 928 / 79 | 1,102 / 1,027 / 75 | 1,943 / 1,876 / 66 | +79% / +86% / -11% |
| of which tail pushes | 321 | 308 | 288 | 1,067 | x3.3 |
| Tokens left out of tail pushes as held (M) | 43.6 | 45.4 | 44.2 | 199.8 | x4.6 |
| Decodes: new tokens landed / reused from a held prefix (M) | 35.2 / 32.4 | n/a | 34.6 / 28.1 | 42.6 / 176.1 | +21% / x5.4 |
| Offers taken / filtered as covered by the prefill | 164 / 754 | 106 / 658 | 146 / 683 | 302 / 969 | +84% / +29% |
| Recalls inserted | 116 | 83 | 109 | 262 | x2.3 |
| Tokens recalled (M) | 30.0 | 24.0 | 29.8 | 56.2 | +87% |
| of which already device-resident (adopted as backup) (M) | 9.1 | 8.2 | 9.6 | 18.7 | x2.1 |
| Recalls of a path pushed within the recent-push window | n/a | n/a | 24 | 94 | x3.9 vs old |
| Wait: eviction for an allocation, count / s | 6,028 / 709 | 5,815 / 890 | 5,833 / 752 | 5,695 / 859 | -6% / +21% |
| Wait: backup ack, count / s | 9,720 / 651 | 9,312 / 830 | 8,646 / 693 | 9,150 / 817 | -6% / +26% |
| Wait: for the running forward (s) | 465 | 654 | 502 | 584 | +26% |
| Wait: host load, count / s | 2,555 / 347 | 2,215 / 432 | 2,474 / 363 | 2,255 / 406 | -12% / +17% |
| Stage `get_next_batch_to_run` (s) | 1,014 | 1,169 | 1,051 | 1,197 | +18% |
| Stage `process_batch_result` (s) | 824 | 750 | 792 | 789 | -4% |
| Stage `process_queue` (s) | 403 | 282 | 395 | 244 | -39% |

(The brief's "pushes started / declined" and "tokens recalled" were whole-log cumulative values including
warm-up: 1,478 / 78 and 34.7M for `ub-of2-base60`, 2,355 / 71 and 62.3M for `ub-of2-c60`.)

Reading:

- **The copy traffic of the prefill's own tiers does not move.** Backups, host loads and eviction counts are
  within 4% to 18% of the base, in step with the request count or below it. The eviction and load waits of `ub-of2-c60`
  (859 s, 406 s) sit inside the range of the two base runs (709 to 890 s, 347 to 432 s): no copy-channel
  contention from the extra pushes and recalls can be shown.
- **The fix doubles the offload's own traffic for a fifth more stored KV.** Pushes +79%, but new tokens landed
  on the decodes only +21% (35.2M to 42.6M); the rest are tail pushes on prefixes the decode already holds
  (reused tokens x5.4). Recalls x2.3, tokens recalled +87%.
- **The prefill computes the same amount whatever the variant** (33.1M to 36.6M new tokens per phase; 3.3M to
  5.9M in every 5-minute bucket of every run). `process_batch_result` follows new tokens (21.5 to 23.5 s per
  million). So requests completed = compute capacity / uncached tokens per request.

### 4.2 Where the uncached tokens come from (client export, whole timed phase)

Expected prefix of a returning turn = previous turn's prompt floored to a 256-token page; "lost prefix" = turns
that recompute 4,096 or more tokens of it.

| Run | Uncached total (M) | First turn of a session (M) | New tokens of returning turns (M) | Lost prefix (M) / turns | Uncached per request |
|---|---|---|---|---|---|
| `ub-of2-base60` | 31.08 | 9.37 | 17.86 | 3.85 / 62 | 5,005 |
| `ub-ax2-base60` | 30.45 | 8.61 | 16.88 | 4.97 / 60 | 5,261 |
| `ub-of2-old60` | 30.24 | 9.03 | 17.63 | 3.58 / 55 | 4,962 |
| `ub-of2-c60` | 31.02 | 8.25 | 16.56 | 6.21 / 100 | 5,505 |

The uncached total is constant (30.2M to 31.1M). `ub-of2-c60` spends 2.4M more of it on lost prefixes than
`ub-of2-base60`: 620 to 1,102 lost tokens per request, +482, which is the whole rise of uncached per request
(+500, +10.0%) and matches the -9.3% in requests. The same arithmetic explains the gap between the two
identical bases (`ub-ax2-base60` lost 4.97M against 3.85M: +5.1% uncached per request, -6.9% requests).

Lost prefix by the idle gap before the turn (gap = this request's start minus the previous turn's end):

| Gap before the turn | `ub-of2-base60` turns / lost turns / lost M | `ub-ax2-base60` | `ub-of2-old60` | `ub-of2-c60` |
|---|---|---|---|---|
| under 30 s | 4,681 / 5 / 0.28 | 4,370 / 5 / 0.42 | 4,578 / 5 / 0.36 | 4,237 / 7 / 0.31 |
| 30 to 60 s | 186 / 3 / 0.03 | 169 / 2 / 0.03 | 220 / 2 / 0.03 | 193 / 4 / 0.06 |
| 60 to 120 s | 123 / 1 / 0.04 | 122 / 2 / 0.10 | 111 / 0 / 0.00 | 109 / 4 / 0.05 |
| 120 to 300 s | 232 / 11 (4.7%) / 0.55 | 215 / 5 (2.3%) / 0.29 | 228 / 11 (4.8%) / 0.51 | 206 / **44 (21.4%)** / 1.53 |
| 300 s and more | 160 / 42 (26%) / 2.95 | 161 / 46 (29%) / 4.12 | 160 / 37 (23%) / 2.68 | 156 / 41 (26%) / 4.26 |

- **The 120 to 300 s bucket is the fix's signature**: 21% of the turns that return after 2 to 5 minutes find
  their prefix gone, against 2% to 5% in three old-behaviour runs. That is +1.0M to +1.2M lost tokens, about 3%
  to 4% of throughput, and it is outside the base spread.
- The 300 s bucket decides the rest (2.7M to 4.3M) and varies as much between the two identical bases as
  between base and fix. That part of the -8.6% is not attributable.
- Think time of this trace (`ub-of2-base60`, 5,382 turn-to-turn gaps; the other runs agree within 1 s at the
  median): p50 2.4 s, p75 7.2 s, p90 55 s, p95 182 s, p99 398 s. 87.0% of returning turns come back within 30 s,
  92.7% within 120 s, 97.0% within 300 s. The trace has 393 entries replayed by about 900 conversations, so
  several conversations share one radix path.

### 4.3 Budget over the first 1,500 s, with the verification log (pre-midnight)

| Quantity | `ub-of-a-old60` (old) | `ub-of-b-rel60` (b) | `ub-of-c-push60` (c) | `ub-of-d-all60` (d) | c vs old |
|---|---|---|---|---|---|
| Requests completed | 3,800 | 3,185 | 3,497 | 2,653 | -8.0% |
| Tokens computed new (M) | 20.32 | 18.54 | 19.84 | 19.73 | -2.4% |
| Device hits / host hits (M) | 316.9 / 179.4 | 239.0 / 177.6 | 276.2 / 186.3 | 169.0 / 166.0 | -13% / +3.8% |
| Backed up device to host at eviction / ahead (M) | 138.2 / 42.2 | 144.1 / 29.4 | 150.9 / 33.6 | 140.5 / 25.3 | +9% / -20% |
| Pushes finished: stored (whole + tail) / declined | 509 (395 + 114) / 46 | 920 (812 + 108) / 423 | 1,071 (465 + 606) / 40 | 1,033 (326 + 707) / 44 | x2.1 / -13% |
| Tokens pushed new / left out as held (M), stored pushes | 30.7 / 15.7 | 106.5 / 14.8 | 42.8 / 99.4 | 41.0 / 110.1 | +39% / x6.3 |
| Stored tail pushes carrying 4,096 new tokens or fewer | 17 | 43 | 194 | 292 | x11 |
| Slot time of a stored / a declined push (s, mean) | 0.6 / 120.2 | 0.8 / 0.5 | 0.7 / 0.6 | 0.8 / 0.6 | |
| Slot-seconds held by declined pushes (of 6,000) | 5,528 (92%) | 232 | 22 | 26 | |
| Selection steps: eligible / blocked by the 4-slot cap / no candidate left | 4,214 / 3,659 (87%) / 0 | 3,239 / 6 / 1,884 | 5,072 / 46 / 3,959 | 3,191 / 0 / 2,168 | |
| Age of the pushed turn at the push (s): p10 / p50 / p90 | 44 / 183 / 288 | 7.5 / 16 / 91 | 5.4 / 13 / 65 | 5.8 / 14 / 104 | 14x younger |
| Decodes: new tokens landed / reused (M) | 19.7 / 15.7 | 25.6 / 15.0 | 24.4 / 99.1 | 22.6 / 111.0 | +24% / x6.3 |
| Decodes: tails accepted on a device-resident prefix | n/a | n/a | 412 of 1,062 landings | 461 of 1,035 | |
| Decodes: landed tokens evicted (`landing-evict`) (M) | 10.0 | 18.6 | 18.3 | 15.6 | +83% |
| Decodes: host duplicates reclaimed (M) | 58.9 | 174.8 | 120.6 | 114.6 | x2.0 |
| Prefill host tokens lost (M) | 24.9 | 25.5 | 28.1 | 19.9 | +13% |
| of which stored on a decode first | 23.6 (94.8%) | 25.5 (100%) | 28.1 (100%) | 19.9 (100%) | |
| of which victim-marked | 20.7 (83%) | 25.5 (100%) | 28.1 (100%) | 19.7 (99%) | |
| of which evicted to make room for a recall landing | 3.9 (16%) | 7.8 (30%) | 9.1 (32%) | 7.5 (38%) | x2.3 |
| Prefill host duplicates reclaimed (not a loss) (M) | 164.3 | 167.6 | 180.2 | 156.7 | +10% |
| Prefill device tokens demoted / of which victim-marked (M) | 190.4 / 0.0 | 186.6 / 2.7 | 196.9 / 5.9 | 173.5 / 0 | |
| Stored-push copy on the prefill: evicted, count / mean life (s) | 487 / 132 | 505 / 203 | 558 / 183 | 599 / **41** | |
| Stored-push copy: used again before its eviction | 68 (12%) | 430 (46%) | 515 (48%) | 390 (39%) | x7.6 |
| Recall offers: inserted / filtered / not inserted | 57 / 367 / 20 | 107 / 316 / 10 | 136 / 354 / 12 | 190 / 250 / 10 | x2.4 |
| Tokens recalled, inserted pulls / of which device-resident (M) | 14.8 / 4.2 | 24.9 / 10.6 | 27.6 / 9.9 | 34.2 / 11.2 | +86% |
| Tokens pulled by recalls that inserted nothing (all device-resident) (M) | 4.5 | 2.0 | 2.6 | 1.5 | |
| Recall, seconds per stage (mean): ask / ready / start / read / commit / total | 0.03 / 0.40 / 0.02 / 0.53 / 0.03 / 1.01 | 0.03 / 0.61 / 0.02 / 0.63 / 0.07 / 1.36 | 0.02 / 0.50 / 0.02 / 0.52 / 0.05 / 1.12 | 0.05 / 0.62 / 0.03 / 0.71 / 0.08 / 1.49 | |
| Recall total: p50 / p90 / max (s); read rate | 0.83 / 1.78 / 3.9; 489K tok/s | 1.21 / 2.32 / 4.0; 369K | 0.97 / 2.12 / 3.8; 393K | 1.19 / 2.95 / 8.9; 253K | |
| Recalls of a path pushed within the recent-push window | 11 | 24 | 39 | 69 | x3.5 |
| Wait: eviction for an allocation / backup ack / host load (s) | 308 / 276 / 154 | 446 / 422 / 200 | 342 / 318 / 162 | 485 / 452 / 220 | +11% / +15% / +5% |
| Stage `get_next_batch_to_run` / `process_batch_result` / `process_queue` (s) | 466 / 573 / 129 | 651 / 394 / 162 | 549 / 461 / 138 | 710 / 412 / 125 | +18% / -20% / +7% |

The three unlogged runs give the same picture over their first 1,500 s where they have the counter:
pushes started 582 / 497 / 538 (`ub-of2-base60` / `ub-ax2-base60` / `ub-of2-old60`) against 1,041
(`ub-of2-c60`); recalls 79 / 50 / 72 against 111; tokens recalled 18.3M / 13.5M / 20.1M against 26.7M; decode
tokens reused 22.0M / n/a / 16.3M against 95.6M.

### 4.4 Following turns: push, eviction, return, recall

Method: a `push-done` line is joined to the client turn with the same page-floored prompt length that finished
its prefill last before the push (324 of 325 stored pushes of 4,096 tokens or more joined in `ub-of-a-old60`,
861 of 865 in `ub-of-c-push60`); a `recall-done` line is joined to the request in flight at that second whose
conversation has an earlier turn of the offered length (56 of 57 and 132 of 136). Because conversations share
radix paths, "returns within N s" below counts only the same conversation and is a lower bound; the exact
aggregate is the `push-copy-life` row above. Per-node eviction times are not logged, only the histogram.

| After a stored push (first 1,500 s) | `ub-of-a-old60` (old) | `ub-of-b-rel60` | `ub-of-c-push60` | `ub-of-d-all60` |
|---|---|---|---|---|
| Session never returns in the run | 38% | 22% | 21% | 14% |
| Next turn already queued, or arrives within 10 s | 39% | 35% | 34% | 55% |
| Returns within 30 s / 60 s / 120 s / 300 s | 42% / 45% / 53% / 62% | 47% / 53% / 60% / 77% | 49% / 55% / 61% / 77% | 66% / 70% / 73% / 85% |

Typical timeline, medians of `ub-of-a-old60` (old) against `ub-of-c-push60` (fix):

```
old:  turn's prefill done ──────────── 183 s ───────────► push (0.6 s) ── copy lives 132 s ──► evicted from prefill host
      88% of copies are evicted unused; 12% are used again first.  Next turn (if any): 87% of returns are < 30 s
      after the previous turn, so they arrive long before the push.

fix:  turn's prefill done ─ 13 s ─► push (0.7 s) ─────── copy lives 183 s ───────► evicted from prefill host
                                     └─ 48% of copies are used again before that (median gap between turns 2.4 s)
      a session idle 120-300 s:  old: 130 served from the prefill, 4 recalled, 4 lost
                                 fix:  69 served from the prefill, 42 recalled, 12 lost
```

One recalled turn (`ub-of-c-push60`, conversation `...60008762abfc0ab7`): turn 16 arrives at 337.7 s (prompt
132,202); the session is idle 297.8 s; turn 17 arrives at 656.7 s with a 158,948-token prompt; the recall is
inserted at 658 s (offered 114,432, held locally 0, pulled 114,432 in 0.91 s); the request is served with
114,432 cached tokens, TTFT 4.1 s. The decode's copy was older than the session's last state, so 17.7K tokens of
the expected 132,096 prefix were still recomputed. 21 of the 131 recalled turns of that run recompute 4,096
tokens or more for this reason (0.34M tokens); 4 of 56 in `ub-of-a-old60` (0.13M).

TTFT by what the returning turn needed (first 1,500 s; recalled turns have about twice the prompt length):

| Returning turn | `ub-of-a-old60`: n / TTFT p50 / mean (s) | `ub-of-c-push60`: n / TTFT p50 / mean (s) |
|---|---|---|
| Prefix kept on the prefill, no recall | 3,322 / 1.8 / 3.4 | 2,984 / 2.1 / 5.2 |
| Recalled from a decode | 56 / 4.6 / 6.2 | 131 / 4.6 / 10.9 |
| Prefix lost, recomputed (4,096 tokens or more) | 24 / 13.4 / 13.6 | 30 / 10.9 / 19.3 |
| Gap 300 s or more: kept / recalled / lost, TTFT p50 | 65: 4.7 / 22: 5.9 / 15: 14.2 | 56: 6.6 / 30: 7.0 / 13: 9.3 |

A recall costs about 1 s of bootstrap time and the turn that needed one has a median TTFT about 2.5 s above a
kept turn and about 6 to 9 s below a recompute. The recall is not the expensive part. What is expensive is a
prefix that is lost.

Recalls by the idle gap of the turn that triggered them (first 1,500 s):

| Gap before the turn | `ub-of-a-old60`: recalls / M pulled / of which device-resident | `ub-of-c-push60` |
|---|---|---|
| under 30 s | 26 / 6.7 / 3.2 | 53 / 14.2 / 8.5 |
| 30 to 120 s | 4 / 1.5 / 0.6 | 6 / 1.7 / 0.5 |
| 120 to 300 s | 4 / 0.4 / 0.0 | 42 / 6.4 / 0.0 |
| 300 s and more | 22 / 5.9 / 0.1 | 30 / 4.5 / 0.7 |

Even in the old mode, 26 of 56 recalls (46% of the tokens) serve a turn that returned within 30 s. Half of
those tokens are on the prefill's device already; the rest is a host tail the push had marked.

### 4.5 The loop

```mermaid
flowchart LR
  A[Turn ends on the prefill<br/>leaf becomes host-backed] -->|old: 183 s later, 87% of steps blocked<br/>fix: 13 s later, no block| B[Push to the decode<br/>0.6 s]
  B --> C[mark_next_victim:<br/>whole path oldest in host LRU<br/>and device LRU]
  C -->|host pool always full:<br/>19.9M-28.1M host tokens lost per 1,500 s,<br/>83%-100% of them marked| D[Prefill host copy evicted<br/>mean 132 s old, 183 s fix, 41 s host-only mark]
  C -->|session returns first:<br/>12% old, 48% fix| A
  D --> E{Session returns}
  E -->|decode still holds it| F[Recall about 1 s<br/>lands in prefill host RAM]
  E -->|decode evicted it<br/>10.0M old, 18.3M fix landed tokens evicted| G[Lost prefix:<br/>recompute]
  F -->|evicts other host KV:<br/>3.9M old, 9.1M fix| D
  F --> H[Host load to device, forward]
  G --> H
  H --> A
```

Is the loop real? Push, mark, eviction and recall rise together across variants (old to c, first 1,500 s:
stored pushes x2.1, host tokens lost +13% and 100% of them marked, recalls x2.4), and a recall landing does evict
other host KV (16% of the host tokens lost in the old run, 32% in c). The last arc of the brief's loop is not
supported: pushes do not react to pressure. The host pool is permanently under the 65,536-token threshold (76
to 81 selection steps of 136K to 271K skipped for "no pressure"), and the push rate in the 10 s after a recall
insert equals the rate in the 10 s before it (`ub-of-a-old60`: 0.46 against 0.50 per second; `ub-of-c-push60`:
0.89 against 0.84). The pusher is not a feedback controller that the stall kept stable; it is an open-loop
sweep over every host-backed leaf that the stall happened to slow to the coldest ones.

## 5. Why each fix made it worse

### (a) Release at once alone (`ub-of-b-rel60`): declines 46 to 423 in 1,500 s

Brief: "the freed slot retries the same tail and is declined again". The data says otherwise: the 423 declines
cover 365 distinct path lengths, no path is declined more than 3 times, and the 423 carry 352 distinct prefix
lengths. Chain, from the code and the counters:

1. Old mode: a declined tail push keeps its slot until the registrations expire. Measured 120.2 s per decline
   (not 60 s), 46 declines, 5,528 of 6,000 slot-seconds; 87% of the steps at which a push could start are
   refused by `len(self._pushes) >= MAX_INFLIGHT` (`prefill_dram_victim_pusher.py`, `_start_push_if_agreed`).
2. With the slots free, `_pick_coldest_host_leaf` runs on every step where the engine serves. It sorts by
   `last_access_time` but nothing bounds how warm a leaf may be: any tracked leaf that is host-backed and not
   yet pushed at its current length is a candidate. It reaches leaves 16 s old (median) and finds no candidate
   left on 1,884 steps.
3. A warm session is one the decode has just served: the decode loaded the held prefix to its device and its own
   write-back eviction reclaimed the host duplicate (174.8M duplicate tokens reclaimed on the decodes against
   58.9M in the old run). Without `TAIL_PUSH_ON_RESIDENT_PREFIX` the receiver requires the prefix whole in host
   RAM (`_held_prefix`, `have >= reused_tokens`) and declines. 423 of 531 tail pushes are declined (80%; old:
   46 of 160, 29%).
4. Each decline runs `_forget_held` and `_pushed_len.pop` (`_finish_push`), so the leaf is a candidate again at
   once and its next push leaves out nothing: 812 whole pushes, **106.5M tokens sent in 1,500 s against 30.7M**,
   for 25.6M tokens that are new to the decodes. The decodes evict 18.6M landed tokens to take them (10.0M).
5. Every stored push marks its path; 46% of the copies are used again before eviction, recalls double (107
   against 57), recall landings evict 7.8M host tokens (3.9M). Throughput -11% before midnight (one run).

### (b) + whole push and tail on a resident prefix (`ub-of2-c60`, `ub-of-c-push60`)

These two do what they were written for: declines fall to 40, the re-sends disappear (42.8M tokens sent, 99.4M
left out as held). What remains is step 2 above, now without any brake:

1. Pushes x2.1 (1,071 against 509), 57% of them tails, 194 of which carry 4,096 new tokens or fewer. New KV
   stored on the decodes: +24%.
2. `mark_next_victim` (`radix_host_ops.py`) is applied per stored push to the leaf **and every single-child
   ancestor**, in the host and device LRU lists. A 256-token tail push therefore re-marks a whole session path.
   The marked set, not the LRU, decides host eviction: 100% of the 28.1M host tokens the prefill lost were
   victim-marked (83% in the old run).
3. The push now comes 13 s after the turn. 87% of returns are within 30 s, so 48% of the marked copies are
   touched again before they are evicted (wasted pushes; 12% in the old run). The other half is evicted after
   183 s on average, which is where the session idle 120 to 300 s is: served from the prefill in 130 of 138
   cases before, in 69 of 123 now; 42 recalled, 12 lost.
4. A recall succeeds only if the decode still holds the prefix. The decodes evict 18.3M landed tokens per
   1,500 s (10.0M before) because they receive more, so more returns find nothing: lost-prefix turns in the 120
   to 300 s bucket go from 5 to 11 per phase to 44 (`ub-of2-c60`), +1.0M to +1.2M tokens.
5. The prefill is compute-bound, so those tokens are requests: about 3% to 4% of throughput from that bucket.
   The remaining part of the measured -8.6% lies in the 300 s bucket and is inside the noise of the base pair.

### (c) + recall missing only and host-only victim mark (`ub-of-d-all60`, `ub-of-d-all64`)

Measured before midnight: -27% (60 lanes) and -20% (64 lanes), TTFT mean 16.2 s against 5.8 s, 190 recalls in
1,500 s against 136, 96 lost-prefix turns against 51, of which 39 are turns that returned within 30 s (4 in c).

The two switches were only run together. What the data says about each:

- **Recall missing only barely acted**: 73 of 190 pulls were anchored and they left out 0.11M tokens; 11.2M
  recalled tokens were still device-resident. The code explains it: `_propose_pull` anchors only when
  `have < resident < tokens`. When the full KV is on the device for the whole offer and only the sliding window
  is missing, `resident == tokens`, and the comment "a prefix wholly held here is still read whole" applies. The
  same case produces the pulls that insert nothing (10 in this run, 20 in `ub-of-a-old60`, all of their tokens
  device-resident). The re-fetch it was meant to remove is mostly this case, which it excludes.
- **The host-only mark changed the dynamics measurably**: the prefill copy of a stored push is evicted 41 s
  after the push on average instead of 183 s (599 copies against 558), and 55% of pushes are followed by the
  session's next turn within 10 s. *(inference from the code)* With `host_only=True` the nodes of the path that
  are on the device keep their stamps and leave no mark; only the host-only nodes, typically the newest tail of
  the path, are aged. The marked population in host RAM is therefore several times smaller (fewer tokens per
  push), the constant host eviction demand consumes it several times faster, and the tail is gone before the
  session returns. The loss pattern fits: the short-gap lost turns of this run keep most of their prefix and
  miss the end (examples: `full_kv_hit=348,928` of an expected 353,280, usable prefix 332,288;
  `full_kv_hit=108,032` of 113,408, usable 77,568), and the pusher finds the window missing from host RAM five
  times as often (`candidate_window_not_in_host` 26,612 against 5,435).
- The hypothesis in the brief (device copy not demoted while its host copy is evicted, leaving device-only
  nodes that must be backed up again) is not confirmed by a counter: device tokens demoted and backups at
  eviction are lower than in c in proportion to the load (173.5M and 140.5M against 196.9M and 150.9M), and no
  `device_deleted` is logged.
- Why the run is 27% down when its lost-prefix tokens (3.3M in 1,500 s against 2.9M in c) explain only a few
  percent is **not established**. The prefill computes the same 19.7M new tokens but completes 24% fewer
  requests; `get_next_batch_to_run` takes 0.26 s per batch against 0.18 s. *(inference)* The run is in overload from early
  on (queue and TTFT grow), and tokens computed for requests that do not finish in the window account for the
  difference. Which switch tips it over needs each one run alone.

### (d) The verification log: no measurable cost; the "cost" was midnight

- Throughput: section 3.3. Before midnight the logged old run exceeds every unlogged run; after midnight every
  logged run collapses for the same reason, whatever the variant.
- Errors: all after midnight (section 3.2); zero before.
- Code (`verify_log.py`, `dram_offload_hooks._watch_evictions`): the watchers wrap `_evict_host_leaf`,
  `_release_full_host_duplicate`, `_release_all_component_layers`, `_demote` and
  `_delete_unbacked_device_leaf` on rank 0. Per call they do a dictionary lookup and a walk to the root
  (`held_to_end`, `path_token_count`); for a real host drop also the paths of the at most four pushes in flight,
  and only for a routed node that is not held a page list of its path (561 nodes in `ub-of-a-old60`). About
  184K watcher calls in the whole phase of `ub-of-a-old60` (92,199 demotes, 76,622 duplicate reclaims, 15,085
  drops). Nothing is O(tree) per eviction and nothing waits. The largest log-only cost is the candidate counter
  in the pusher's selection (3.0M calls in `ub-of-a-old60`, 21.4M in `ub-of-c-push60`), a function call each.
- Not log-specific, but visible through it: the selection itself visits every tracked route on every step it
  runs (2,500 to 3,500 routes; 21.4M candidate visits per phase with the fix against 3.0M before), on every
  rank. Its time is not measured separately.

## 6. Expectation against reality

| Assumption | What the data says | Why the assumption was wrong |
|---|---|---|
| The pusher is fully stalled 22% to 38% of the time; releasing declined pushes raises push throughput x1.3 to x1.6 | `ub-of-a-old60`: 87% of eligible selection steps blocked, declined pushes hold a slot 120 s and 92% of slot-seconds. Released, pushes go x2.1 (c) to x2.4 started (b) | The earlier estimate sampled the 30 s lines of other runs; per-step counters show a near-total stall. The throughput gain is real and larger than predicted |
| Some KV evicted from the prefill host tier never reached a decode; storing more of it raises the hit rate | Before the fix 94.8% of the host tokens the prefill lost were already on a decode, 100% after (first 1,500 s). The 1.29M never pushed are not what returns | Losses are on the other two legs: the decode evicts what it landed (10.0M to 18.6M per 1,500 s), and the push decides what the prefill evicts |
| The stall wastes capacity | The stall delayed each push to a median age of 183 s, at which 88% of pushed copies are never used again. Without it the median age is 13 s and 48% are used again | "Coldest leaf first" selects cold KV only while there is more to push than slots. Nothing in the selection tests idleness; the stall was the only age filter |
| A push is a backup: more pushes, more protection | A stored push makes the whole path the prefill's next host victim. 83% to 100% of host evictions fall on marked paths; sessions idle 120 to 300 s lose their prefix in 21% of returns instead of 2% to 5% | The push is coupled to an eviction order. Pushing more means evicting more of what was pushed, sooner |
| Hit rate up to +0.3 points, modest throughput gain | Client hit rate 0.9628 to 0.9595 (`ub-of2-base60` to `ub-of2-c60`), requests -9.3% against that base, -2.5% against the other | The ceiling assumed missing pushes; the gain had to come from lost prefixes, and those rose |
| Tail pushes fail because the decode's prefix moved to its device; accept them there and declines stop | True: 423 declines to 40, and 412 of 1,062 landings use it | The fix works and removes the re-sends of b; it also lets tails of active sessions through, each re-marking a whole path |
| Recall-missing-only cuts recall bytes by about a third | 0.11M tokens left out in 1,500 s; 11.2M of 34.2M recalled tokens still device-resident (`ub-of-d-all60`) | The dominant re-fetch is the case "full KV on the device, window missing", which the switch reads whole by design |
| Host-only victim marking stops pushes from ageing device KV | It does (0 marked device tokens demoted, against 5.9M in c), and that was a small effect (5.9M of 196.9M demoted). The side effect is larger: marked host tails evicted after 41 s instead of 183 s | The device-side ageing was not the cause of the recalls; the host-side mark is |
| The stall rate-limited a feedback loop (push, mark, evict, recall, the recall evicts host KV, more pushes) | Half true. Recall landings do evict host KV (3.9M to 9.1M per 1,500 s). Pushes do not respond to it: the pool is always under pressure and the push rate is the same before and after a recall | There is no pressure signal in the loop. The pusher is open-loop and saturates |
| The verification log costs 14% to 20% and causes errors | No cost before midnight; all errors after midnight | All six logged runs crossed 00:00 UTC, where every prompt stops matching its cache |

## 7. Is the offload worth it at this layout?

Status at 02:50 UTC on 2026-12-13: `ub-of3-nooff60a` and `ub-of3-nooff60b` have server logs but no
`muse_spark_tpu_v7x_sglang_pd_ix_conc_60.json` yet. Pending.

What the budget allows without them, for `ub-of2-base60` over the whole phase:

- Price of a lost token: the prefill credits about 30.7M uncached tokens per phase, so each 1M lost-prefix
  tokens is about 3.3% of the requests.
- Upper bound of the saving: 30.0M tokens recalled, 9.1M of them already on the device, so at most 20.9M tokens
  per phase that a recall brought back and the prefill held on neither tier. If every one of them would have
  been lost without the offload, the offload is worth far more than it costs.
- Lower bound: zero or negative. The only like-for-like pair on record, 1P:1D 56 lanes
  (`j-f0e0b8b0-5a21-42bb-ad5c` without, `j-2ffae662-da21-488a-9213` with, OFFLOAD_TRACE.md section B), lost
  2.38M against 2.33M tokens while the offload run recalled 60.5M: there the recalls only brought back what the
  victim mark had removed. The same signs are present here: 46% of the recalled tokens of the old mode serve
  turns that returned within 30 s (section 4.4), and a prefill without the offload loses 0.1% of such turns
  (five per run, the same trace artefacts in every run).
- Costs that are visible: a recall adds about 1 s of bootstrap and about 2.5 s of median TTFT to its turn (56
  to 131 turns per 1,500 s); recall landings evict 3.9M (old) to 9.1M (fix) host tokens per 1,500 s; the decodes
  give 13.2M tokens of host RAM each. No cost in prefill device time or copy-channel waits can be shown (section
  4.1).
- The gain measured at 1P:1D 56 lanes (+7% requests, MAIN_PORT.md 07:57 UTC) came with equal recompute and
  cheaper cache waits; that effect is not visible between runs here because no no-offload run exists yet.

How to read the pending runs: compare lost-prefix tokens per phase (`scripts/uncached.py`), not tok/s. Offload
runs: 3.58M, 3.85M, 4.97M. If the no-offload runs land in or below that range, the offload saves no recompute
at 1P:2D 60 lanes and its recalls are self-inflicted; each 1M above the range is about 3.3% in its favour.

## 8. What to try next (ranked)

1. **Push without the victim mark** (the decode copy is a spare; the prefill's own LRU decides what leaves).
   Evidence: 83% to 100% of lost host tokens are marked; the 120 to 300 s bucket; variant d shows how sensitive
   serving is to what the mark covers. Confirms: recalls fall to a fraction and concentrate on gaps of 300 s and
   more, lost-prefix turns in the 120 to 300 s bucket stay at 2% to 5% with the stall removed, lost-prefix
   tokens per phase at or below 3.6M. Refutes: the same sessions are evicted anyway and recalls stay at 110 or
   more per phase, which would mean the LRU and the mark choose alike.
2. **Push only idle leaves, with an explicit age gate instead of the accidental stall**: a leaf is a candidate
   only after N seconds without access and with no request of its session queued. From the think-time
   distribution N = 120 s lets 92.7% of returns pass before the push and N = 300 s 97.0%. Keep release-at-once,
   whole push and tail-on-resident (they remove 120 s slot holds and the 106.5M-token re-sends). Confirms:
   pushed copies used again before eviction back under 12% with no slot ever held, pushes per phase near 1,000.
   Refutes: the 120 to 300 s bucket still loses 20%.
3. **Do not re-read a prefix whose full KV is on the device**: fetch only the window, or fix why the match is
   not counted as covered. Evidence: 28% to 43% of recalled tokens are device-resident in every run, and 10 to
   20 pulls per 1,500 s (1.5M to 4.5M tokens) insert nothing. Confirms: `adopted_backup_tokens` and
   `not_inserted` near zero, host tokens evicted for landings down by about a third.
4. **Run each switch of variant d alone, away from midnight**, if either is to be kept. As measured together
   they are -20% to -27%. With item 1 the host-only mark has no purpose.
5. **A push rate bound** (pushes per second, or tokens per second): the blunt form of item 2. The stall was one
   at about 0.37 pushes per second. Useful as a safety net, not as the selection rule.
6. **Recall to the device instead of host RAM**: saves the landing room (3.9M to 9.1M host tokens per 1,500 s)
   and one host load of about 0.13 s. Small against items 1 to 3.
7. **Recall only when cheaper than recompute**: no case for it. A recall reads 250K to 490K tokens per second
   and takes 1.0 to 1.5 s in total; the prefill computes about 13K new tokens per second. A recall wins above
   roughly 15K tokens, and the median recall is 99K to 184K.
8. **Pin recalled KV until used**: already there (`_RecalledPrefixPin` holds the path until the request leaves
   the queues). The recalled turns that still recompute do so because the decode's copy is older than the
   session, not because the recalled pages were evicted.

Process, before any of the above is judged: keep every run clear of 00:00 UTC or fix the date dependence;
three runs a side; judge on lost-prefix tokens per request and on the 120 to 300 s bucket, which separate
variants that tok/s cannot.

## 9. What is not verified

- **The cause of the midnight invalidation.** Established: time (00:00:00 UTC in all six runs), scope (every
  session), nothing evicted. Not established: what in the prompt changes. One check: render the chat template
  for the same messages on two dates and diff the first 256 tokens. Any earlier run that crossed 00:00 UTC is
  suspect in the same way; none was re-examined here.
- **Every comparison is single runs.** Two identical bases differ by 6.7% whole-phase; four old-behaviour runs
  span 11.7% over the first 1,500 s. Only b (-11%), d (-20% to -27%) and the 120 to 300 s bucket of c are
  outside that spread. The -8.6% of `ub-of2-c60` is not, and `ub-of-c-push60` is 1.0% below the control mean
  before midnight.
- **Which switch of variant d does the damage**, and why that run is 27% down with only 0.4M more lost-prefix
  tokens than c. The explanation in section 5 (c) is an inference from one run and the code.
- **Whether the offload is net positive at 1P:2D**: pending the two no-offload runs.
- **Prefill host evictions in the unlogged runs** in tokens: there is no counter without the log (`evict_host`
  is a call count). The logged values are for 1,500 s of one run per variant.
- **Per-session eviction times**: only the lifetime histogram exists; "evicted 183 s after the push" is a mean
  over copies, not a per-conversation timeline. The push-to-conversation join uses the page-floored prompt
  length; shared radix paths (393 trace entries, about 900 conversations) make "returns within N s" a lower
  bound.
- **Rank 0 only.** Other ranks were checked for equal push, recall and eviction counters in `ub-of-a-old60`
  and nowhere else.
- **The cost of the pusher's selection loop** (up to 21.4M candidate visits per phase with the fix) and of the
  log's counters in it: counted, not timed.
- **Why a declined push holds its slot 120 s** when the transfer deadline is described as 60 s: measured
  (120.1 to 120.8 s in every decline of `ub-of-a-old60`), not traced in the code.
- **The 1P:1D runs** were read only for the midnight test and the first-1,500 s throughput; no budget was built
  for them.

---

## 10. Follow-up runs: idle gate and no victim mark (2026-12-13, 04:33 to 05:26 UTC, clear of midnight)

Tree `muse-main-offload-fixes` at `b2d84e0bdc` (unit tests 283 passed): commits `a30b2cebc5` (idle gate on
pushes, `SGLANG_DRAM_OFFLOAD_PUSH_MIN_IDLE_S`, default 180), `697ada06e3` (a stored push no longer marks the
prefill's copy as the next victim), `236c79757a` (release at once, whole push after `prefix_missing` and tail push on
a device-resident prefix are the defaults), `b2d84e0bdc` (decode counts the prefix it holds for its own requests).
1P:2D, 60 lanes, 2,700 s, same queue and hour.

| Run | Variant | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 (s) | Hit rate (last 3/4 of batches) | Errors |
|---|---|---|---|---|---|---|---|
| `ub-of4-base` | main + offload | 25,651 | 2.251 | 190.9 / 282.4 | 9.5 / 26.0 | 0.9576 | 0 |
| `ub-of4-g180a` | gate 180 s, no mark | 24,521 (-4.4%) | 2.165 (-3.8%) | 187.5 / 292.5 | 9.5 / 25.6 | 0.9583 | 0 |
| `ub-of4-g180b` | gate 180 s, no mark | 24,989 (-2.6%) | 2.199 (-2.3%) | 192.4 / 289.4 | 9.9 / 27.3 | 0.9590 | 0 |
| `ub-of4-g0` | no gate, no mark | 15,170 (-40.9%) | 1.329 (-41.0%) | 195.9 / 328.8 | 27.5 / 90.1 | 0.9066 | 0 |

Four runs of main + offload at this point now read 24,159 / 25,775 / 25,624 (old mode on the fix branch) / 25,651:
the gated variant (mean 24,755) is 2% under their mean (25,302), inside their 6.7% spread.

Counters (rank 0, whole log):

| | `ub-of4-base` | `ub-of4-g180a` | `ub-of4-g180b` | `ub-of4-g0` |
|---|---|---|---|---|
| pushes started / declined | 1,430 / 84 | 1,262 / 26 | 1,255 / 25 | 1,376 / 35 |
| tail pushes | 478 | 402 | 402 | 842 |
| mean idle age of a pushed session | n/a (no counter) | 194 s | 193 s | 37 s |
| pushed copies used again before eviction | n/a | 19% | 19% | 48% |
| host tokens evicted: stored on a decode / not stored | n/a | 37.7M / 0.7M | 37.1M / 0.2M | 19.7M / 6.1M |
| recalls / tokens recalled | 137 / 33.9M | 83 / 20.4M | 101 / 31.1M | 286 / 46.5M |
| of those, already on the prefill's device | 8.7M | 6.7M | 14.0M | 17.7M |
| new prompt tokens, last 3/4 of batches | 39.4M | 37.6M | 36.6M | 50.7M |
| prefill queue, mean | 8.7 | 9.6 | 8.2 | 14.0 |
| decode's own requests that found a prefix on the decode | n/a | 45% and 41% | 46% and 46% | 65% and 61% |
| share of their prompt tokens already on the decode | n/a | 47% and 39% | 46% and 50% | 71% and 68% |

Reading:

- **The gate does what it was built for**: pushed sessions are 3 minutes idle (194 s), 19% of pushed copies are
  used again before eviction (48% without the gate, 12% with the old stall), declines fall from 84 to 25, recalls
  by a quarter to 40%, and 98% to 99% of the host tokens the prefill evicts are on a decode.
- **It does not raise throughput or the hit rate** (0.958 to 0.959 against 0.958). The offload behaves better and
  serving is the same, within noise: the prediction "fewer lost prefixes per request than main" is not supported
  by these totals (new tokens per request about 1% to 5% lower, requests per second 2% to 4% lower).
- **Without the gate it collapses** (-41%, hit rate 0.907, TTFT p90 90 s), far worse than the earlier variant
  that kept the victim mark (-9%). The mechanism is not established: host evictions are lower than in the gated
  runs, so the lost prefixes do not come from plain host eviction. The gate is not optional once the stall is
  removed.
- **Correction to the "tail-only transfer" finding.** The earlier estimate (13% to 22% of requests find a prefix
  on the decode) was a lower bound from a proxy. The decode's own counter gives 41% to 46% of requests and 39% to
  50% of prompt tokens with the gate, and 61% to 65% of requests without it: tail-only transfer already applies
  to almost half the requests when the offload is on.

Open: the per-conversation classification of lost prefixes for these four runs (the 120 to 300 s bucket) and the
cause of the no-gate collapse.

---

## 11. Lost-prefix budget of the gated runs, and the cause of the no-gate collapse (2026-12-13)

Read-only analysis of `ub-of4-base`, `ub-of4-g180a`, `ub-of4-g180b`, `ub-of4-g0` and, because they finished in the
meantime, the two runs without the offload (`ub-of3-nooff60a`, `ub-of3-nooff60b`: 23,023 and 22,396 tok/s per
chip, 2.026 and 2.049 req/s, 0 errors, timed 03:24 to 04:09 UTC). Same extracts and scripts as before in
`/mnt/disks/scratch/alisachen/tmp/lad/offpm/`; new scripts `scripts/pfsplit.py` (budget on the prefill's own
numbers), `idlewait.py`, `series2.py`, `lostsplit.py`. The verification log was off in these runs, so there are
no per-push or per-recall lines and no pool gauges: only the cumulative `push` / `recall` / `landing` lines, the
`Recompute diag` lines and the `Cache wait diag` lines. Code read at `b2d84e0bdc`.

### 11.1 A correction to sections 3 to 7 first: the client's cached-token figure understates recompute

Sections 3.3, 4.2, 4.4 and 7 took the cached prefix of a request from the client's
`usage_prompt_cache_read_tokens`. That figure is not the prefix the prefill resumed from. In 35 to 84 requests
per run (334 in `ub-of4-g0`) it is larger than the `prefix` of the request's first `Recompute diag` line, by
2.6M to 6.1M tokens per run (8.6M in `ub-of4-g0`). In 11 to 30 of those requests per run it equals the line's
`full_kv_hit`: KV that the prefill holds but cannot resume from is then reported to the client as cached,
although the prefill recomputes it. In most of the others it is above even that. Example, `ub-of4-base`: a
request of 85,711 tokens that the prefill admitted with nothing held (`prefix=0`, `full_kv_hit=0`,
`uncached=85711`) is reported with 83,456 cached tokens; its second diag line, five seconds later, has
`prefix=80128`. *(Inference)* the usage figure reflects a later admission of the same request, which matches KV
the request itself has just computed. Not traced in the code.

This section therefore uses the prefill's own numbers: the prefix of a request is the `prefix` of its first
`Recompute diag` line (logged when the request must compute 4,096 tokens or more; joined on exact prompt length
and time), and the client's figure only for requests without such a line (they compute under 4,096 tokens).
Check: summed over the profiled requests this gives the tokens the prefill computed, within -0.4% to +1.9% of
the prefill's own `Prefill batch` counter in all ten runs (for example 35.11M against 35.11M in `ub-of4-base`,
45.12M against 45.18M in `ub-of4-g0`). Everything else is defined as before: expected prefix = previous turn's
prompt floored to a page; lost-prefix turn = 4,096 tokens or more of it recomputed; idle gap = this request's
start minus the previous turn's end.

What changes in the earlier sections:

- Lost prefix of main + offload is 6.6M to 7.1M per phase in all four runs, not 3.6M to 5.0M, and it is far more
  uniform than the client figure suggested.
- "The prefill credits a constant 30.2M to 31.1M uncached tokens" (sections 1 and 4.2) was the client's credit.
  The prefill computes 32.3M to 36.5M tokens per phase in the nine runs that did not collapse.
- **The reading rule of section 7 would have given the wrong answer.** On the client's figure the runs without
  the offload lose less (2.33M and 2.86M) than main (3.58M to 4.97M). On the prefill's numbers they lose more
  (7.62M and 7.75M against 6.62M to 7.10M): the client's figure hides 6.0M and 6.1M tokens of their recompute
  against 3.0M to 4.1M in main.
- The findings on fix variant c hold and are stronger: `ub-of2-c60` loses 10.44M against 6.62M to 7.10M, and
  23.8% of the turns in its 120 to 300 s bucket against 3.7% to 7.5%.
- Any "hit rate (client)" in this document is too high by those tokens: 0.3 to 0.8 points in the runs that did
  not collapse, 1.8 points in `ub-of4-g0`.

### 11.2 Uncached budget and lost-prefix classes: base against gated

Whole timed phase, prefill's own numbers. "Computed" = tokens the prefill computed for the profiled requests.
"Full KV gone" = expected prefix beyond `full_kv_hit`; "held, not resumable" = `full_kv_hit` minus the prefix the
request resumed from (the full KV is in the tree, on the device or in host RAM, but no node with a whole window
above it lets a match end there).

| Run | Variant | Requests | Computed (M) | First turns (M) | New tokens of returning turns (M) | Lost prefix (M) / turns | of which full KV gone / held, not resumable (M) | Lost prefix per request | Computed per request | Client-side figure: lost prefix (M) / turns |
|---|---|---|---|---|---|---|---|---|---|---|
| `ub-of4-base` | main + offload | 6,142 | 35.11 | 10.29 | 17.82 | 7.00 / 82 | 6.42 / 0.59 | 1,140 | 5,716 | 4.49 / 68 |
| `ub-of4-g180a` | gate 180 s, no mark | 5,910 | 32.47 | 10.09 | 17.13 | 5.24 / 51 | 4.61 / 0.64 | 887 | 5,493 | 3.80 / 44 |
| `ub-of4-g180b` | gate 180 s, no mark | 6,002 | 32.33 | 10.03 | 17.47 | 4.84 / 50 | 4.48 / 0.36 | 805 | 5,387 | 3.17 / 41 |
| `ub-of4-g0` | no gate, no mark | 3,625 | 45.12 | 5.27 | 11.68 | 28.17 / 815 | 9.26 / 18.91 | 7,771 | 12,447 | 19.50 / 702 |
| `ub-of3-nooff60a` | no offload | 5,528 | 33.10 | 9.17 | 16.31 | 7.62 / 72 | 5.81 / 1.81 | 1,378 | 5,988 | 2.86 / 38 |
| `ub-of3-nooff60b` | no offload | 5,588 | 32.95 | 9.00 | 16.19 | 7.75 / 74 | 6.34 / 1.41 | 1,387 | 5,896 | 2.33 / 37 |
| `ub-of2-base60` | main + offload (earlier) | 6,211 | 35.17 | 10.34 | 17.84 | 6.99 / 79 | 6.68 / 0.31 | 1,124 | 5,661 | 3.85 / 62 |
| `ub-ax2-base60` | main + offload (earlier) | 5,783 | 33.49 | 9.52 | 16.87 | 7.10 / 73 | 6.02 / 1.08 | 1,227 | 5,790 | 4.97 / 60 |
| `ub-of2-old60` | fix branch, old mode (earlier) | 6,095 | 34.26 | 10.02 | 17.61 | 6.62 / 74 | 5.99 / 0.64 | 1,086 | 5,620 | 3.58 / 55 |
| `ub-of2-c60` | mark kept, stall removed (earlier) | 5,635 | 36.50 | 9.54 | 16.52 | 10.44 / 133 | 9.91 / 0.53 | 1,852 | 6,477 | 6.21 / 100 |

Gains against the same-hour base `ub-of4-base` (and, for tok/s, against the mean of the four main + offload
runs, 25,302):

| Run | Requests | Lost prefix | Lost prefix per request | Computed per request | Tokens computed | tok/s per chip | tok/s vs mean of four main runs |
|---|---|---|---|---|---|---|---|
| `ub-of4-g180a` | -3.8% | -25.1% | -22.2% | -3.9% | -7.5% | -4.4% | -3.1% |
| `ub-of4-g180b` | -2.3% | -30.9% | -29.2% | -5.8% | -7.9% | -2.6% | -1.2% |
| `ub-of4-g0` | -41.0% | +302% | +582% | +118% | +28.5% | -40.9% | -40.0% |
| `ub-of3-nooff60a` | -10.0% | +8.9% | +20.9% | +4.7% | -5.7% | -10.2% | -9.0% |
| `ub-of3-nooff60b` | -9.0% | +10.7% | +21.7% | +3.2% | -6.2% | -12.7% | -11.5% |

Lost prefix by the idle gap before the turn: turns / lost turns (share) / lost M tokens.

| Run | under 30 s | 30 to 120 s | 120 to 300 s | 300 s and more | 120 to 300 s share on the client figure |
|---|---|---|---|---|---|
| `ub-of4-base` | 4,624 / 7 (0.2%) / 0.47 | 322 / 3 (0.9%) / 0.09 | 228 / 17 (7.5%) / 1.06 | 161 / 55 (34.2%) / 5.38 | 5.7% |
| `ub-of4-g180a` | 4,501 / 5 (0.1%) / 0.41 | 280 / 3 (1.1%) / 0.10 | 220 / **7 (3.2%)** / 0.49 | 159 / **36 (22.6%)** / 4.24 | 2.7% |
| `ub-of4-g180b` | 4,521 / 6 (0.1%) / 0.38 | 305 / 4 (1.3%) / 0.06 | 230 / **5 (2.2%)** / 0.39 | 160 / **35 (21.9%)** / 4.01 | 1.7% |
| `ub-of4-g0` | 2,760 / 546 (19.8%) / 18.30 | 181 / 107 (59.1%) / 2.91 | 146 / 86 (58.9%) / 2.82 | 127 / 76 (59.8%) / 4.15 | 50.0% |
| `ub-of3-nooff60a` | 4,205 / 6 (0.1%) / 0.40 | 279 / 3 (1.1%) / 0.09 | 202 / 12 (5.9%) / 0.48 | 151 / 51 (33.8%) / 6.64 | 1.5% |
| `ub-of3-nooff60b` | 4,201 / 5 (0.1%) / 0.36 | 297 / 3 (1.0%) / 0.07 | 203 / 15 (7.4%) / 0.65 | 150 / 51 (34.0%) / 6.67 | 2.0% |
| `ub-of2-base60` | 4,681 / 5 (0.1%) / 0.32 | 309 / 4 (1.3%) / 0.08 | 232 / 13 (5.6%) / 0.80 | 160 / 57 (35.6%) / 5.79 | 4.7% |
| `ub-ax2-base60` | 4,370 / 5 (0.1%) / 0.47 | 291 / 4 (1.4%) / 0.15 | 215 / 8 (3.7%) / 0.51 | 161 / 56 (34.8%) / 5.98 | 2.3% |
| `ub-of2-old60` | 4,578 / 5 (0.1%) / 0.40 | 331 / 2 (0.6%) / 0.03 | 228 / 14 (6.1%) / 0.81 | 160 / 53 (33.1%) / 5.39 | 4.8% |
| `ub-of2-c60` | 4,237 / 11 (0.3%) / 1.03 | 302 / 13 (4.3%) / 1.04 | 206 / 49 (23.8%) / 2.29 | 156 / 60 (38.5%) / 6.08 | 21.4% |

What the lost turns look like (first `Recompute diag` line of each):

| Run | Lost turns | 4,096+ tokens of full KV gone | 4,096+ held, not resumable | `swa_branch` set | Nothing held (`full_kv_hit` under 4,096) | Resumed from a host window below full KV that was still on the device (`host_loaded` > `host_promised`): turns / M tokens | TTFT of lost turns p50 / mean (s) | TTFT of kept returning turns p50 / mean (s) |
|---|---|---|---|---|---|---|---|---|
| `ub-of4-base` | 82 | 78 | 15 | 20 | 30 | 7 / 0.30 | 22.1 / 31.4 | 2.7 / 8.4 |
| `ub-of4-g180a` | 51 | 46 | 15 | 22 | 18 | 6 / 0.67 | 27.0 / 42.3 | 3.3 / 8.9 |
| `ub-of4-g180b` | 50 | 46 | 14 | 20 | 21 | 5 / 0.39 | 23.3 / 37.8 | 2.9 / 8.8 |
| `ub-of4-g0` | 815 | 642 | 673 | 752 | 14 | 285 / 43.70 | 75.3 / 75.3 | 2.5 / 10.8 |
| `ub-of3-nooff60a` | 72 | 62 | 36 | 47 | 26 | 11 / 0.77 | 48.6 / 51.6 | 3.4 / 10.2 |
| `ub-of3-nooff60b` | 74 | 63 | 37 | 46 | 27 | 7 / 0.35 | 44.7 / 48.8 | 4.0 / 11.4 |
| `ub-of2-base60` | 79 | 77 | 10 | 17 | 36 | 5 / 0.23 | 19.3 / 29.5 | 2.8 / 7.8 |
| `ub-ax2-base60` | 73 | 71 | 14 | 21 | 33 | 6 / 0.46 | 22.9 / 39.9 | 3.2 / 9.5 |
| `ub-of2-old60` | 74 | 72 | 11 | 17 | 36 | 7 / 0.32 | 25.2 / 30.4 | 2.7 / 8.3 |
| `ub-of2-c60` | 133 | 132 | 14 | 21 | 48 | 7 / 0.30 | 34.5 / 41.4 | 3.0 / 9.6 |

Answers:

- **Did the gate bring the 120 to 300 s bucket back?** Yes, and below the old behaviour: 3.2% and 2.2% of the
  turns that return after 2 to 5 minutes lose their prefix, against 3.7% to 7.5% in the four main + offload runs,
  23.8% with the mark kept and the stall removed, and 5.9% and 7.4% without the offload. (On the client figure of
  section 4.2: 2.7% and 1.7% against 2.3% to 5.7% and 21.4%.)
- **It also cuts the 300 s bucket by a third**: 36 and 35 lost turns of 159 and 160 (22.6%, 21.9%) against 53 to
  57 of 160 (33.1% to 35.6%) in main and 51 of 151 and 150 without the offload. Main + offload is no better than
  no offload for sessions idle five minutes or more; the gated variant without the mark is.
- **Lost prefix in total**: 5.24M and 4.84M against 6.62M to 7.10M (four main runs) and 7.62M and 7.75M (no
  offload). Both gated runs are outside the spread of the four main runs, on tokens (-25% to -31% against the
  same-hour base), on turns (51 and 50 against 73 to 82) and per request (887 and 805 against 1,086 to 1,227).
  The remark in section 10 that "fewer lost prefixes per request than main" is not supported holds for the
  totals it used (new tokens per request); on the per-turn accounting the prediction is met.
- **Resolved from section 7: the offload is net positive at 1P:2D 60 lanes.** Main + offload: 24,159 to 25,775
  tok/s per chip; no offload: 23,023 and 22,396 (-9.0% and -11.5% against the mean of main), with 12% to 28% more
  lost prefix per request (1,378 and 1,387 against 1,086 to 1,227) and 329 to 535 s more of the phase in
  `get_next_batch_to_run` (table below). Two runs against four.

Is anything worse in the gated runs that explains 2% to 4% less throughput than the same-hour base?

| Prefill, rank 0, timed phase | Four main + offload runs (range) | `ub-of4-base` | `ub-of4-g180a` | `ub-of4-g180b` | `ub-of3-nooff60a` | `ub-of3-nooff60b` | `ub-of4-g0` |
|---|---|---|---|---|---|---|---|
| Tokens computed (M) | 33.5 to 35.2 | 35.11 | 32.47 | 32.33 | 33.10 | 32.95 | 45.12 |
| Stage `process_batch_result` (s) | 750 to 824 | 814 | 711 | 706 | 828 | 742 | 1,160 |
| Stage `get_next_batch_to_run` (s) | 979 to 1,169 | 979 | 1,093 | 1,176 | 1,498 | 1,514 | 1,081 |
| Wait: eviction for an allocation (s) | 698 to 890 | 698 | 756 | 874 | 1,119 | 1,124 | 560 |
| Wait: backup ack (s) | 644 to 830 | 644 | 697 | 823 | 1,057 | 1,062 | 449 |
| Wait: for the running forward (s) | 455 to 654 | 455 | 516 | 650 | 831 | 836 | 319 |
| Wait: host load, s / loads | 347 to 432 / 2,215 to 2,555 | 347 / 2,503 | 356 / 2,395 | 422 / 2,214 | 514 / 2,394 | 526 / 2,611 | 232 / 1,510 |
| Host eviction calls / s in them | 53,406 to 63,252 / 42 to 48 | 53,406 / 42 | 71,257 / 42 | 64,179 / 39 | 91,148 / 48 | 91,331 / 44 | 60,354 / 160 |
| Synchronous backups at eviction (count) | 82,784 to 92,130 | 82,784 | 96,639 | 88,265 | 111,906 | 113,756 | 69,558 |

- Nothing in the lost-prefix accounting is worse: every bucket and class is equal or better, and the gated runs
  compute 3.9% and 5.8% fewer tokens per request.
- What is lower is the amount of work the prefill got through: 32.47M and 32.33M tokens computed against 35.11M
  in the same-hour base (-7.5%, -7.9%), below all four main runs (33.5M to 35.2M) and equal to the runs without
  the offload (33.0M, 33.1M). About 105 s less `process_batch_result` and 114 s and 197 s more
  `get_next_batch_to_run` than the same-hour base.
- **It cannot be told from noise.** `ub-of4-base` has the shortest cache waits of the four main runs; the gated
  runs (1,093 s, 1,176 s) are inside or 7 s above main's range (979 to 1,169 s), as are their requests (5,910 and
  6,002 in 5,783 to 6,211) and tok/s per chip (24,521 and 24,989 in 24,159 to 25,775).
- If there is a systematic part, it is here *(inference)*: on the counters that describe how much eviction work
  the host tier does, both gated runs sit between main and no offload (host eviction calls 64K and 71K against 53K
  to 63K and 91K; synchronous backups 88K and 97K against 83K to 92K and 112K to 114K). With the mark, the
  prefill's host evictions fell on whole pushed paths; without it the tree's own LRU does that work. The saved
  recompute (about 2M tokens, 6% of the prefill's compute) would then be paid back in cache waits. Three or more
  runs a side on `get_next_batch_to_run` would settle it.
- Costs that did rise: new tokens landed on the decodes, 45.4M and 47.0M against 34.3M (+32%, +37%), and in
  `ub-of4-g180b` recalled tokens that were already on the prefill's device, 13.1M against 7.3M.

### 11.3 The no-gate collapse (`ub-of4-g0`)

**What collapses is the window tier, not the full KV.** Of the 28.17M lost-prefix tokens, 18.91M (67%) are full
KV the prefill still held and could not resume from; 673 of the 815 lost turns have 4,096 tokens or more of it
and `swa_branch` is set in 752. In the other nine runs this class is 0.31M to 1.81M. "Full KV gone" also rises
(9.26M against 4.5M to 6.7M in the main, gated and no-offload runs), mostly as the newest few thousand tokens of
sessions that came back within 30 s (5.02M over 546 turns). In 285 lost turns the request resumed from a
boundary whose window was in host RAM while the full KV below it was still on the device (`host_loaded` above
`host_promised`, 43.7M tokens; 5 to 11 turns and 0.2M to 0.8M in every other run): **the device had dropped
these sessions' windows and kept their full KV, and the newest boundary had no window anywhere.**

Time course, 3-minute buckets of the timed phase (requests by end time, lost turns by start time; counters from
the cumulative lines):

| min | req/s | TTFT mean (s) | Queue mean | Hit rate (batches) | New tokens (M) | Lost turns | Full KV gone / held, not resumable (M) | Pushes started (tails) | Recalls inserted / abandoned for no host memory | Host tokens evicted: stored on a decode / not stored (M) | Host eviction call (ms each) | Synchronous backups classed "other" |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 to 3 | 2.11 | 1.0 | 0.6 | 0.9255 | 2.30 | 8 | 0.19 / 0.20 | 41 (14) | 9 / 0 | 0.63 / 0.00 | 2.0 | 0 |
| 3 to 6 | 1.28 | 3.3 | 8.2 | 0.9544 | 1.34 | 30 | 0.92 / 1.21 | 65 (33) | 31 / 0 | 1.62 / 0.07 | 1.2 | 0 |
| 6 to 9 | 0.67 | 72.2 | 21.8 | 0.8787 | 2.55 | 7 | 0.29 / 0.27 | 73 (51) | 13 / 0 | 1.68 / 0.02 | 0.9 | 0 |
| 9 to 12 | 3.01 | 12.8 | 15.0 | 0.9614 | 2.72 | 7 | 0.03 / 0.24 | 197 (139) | 8 / 0 | 2.20 / 0.19 | 0.6 | 0 |
| 12 to 15 | 2.69 | 4.0 | 4.6 | 0.9592 | 2.93 | 28 | 0.33 / 0.59 | 166 (102) | 38 / 0 | 1.79 / 0.14 | 1.0 | 0 |
| 15 to 18 | 1.93 | 12.4 | 15.3 | 0.9319 | 3.13 | 23 | 0.81 / 0.47 | 130 (83) | 32 / 0 | 2.63 / 0.11 | 1.2 | 0 |
| 18 to 21 | 1.43 | 24.7 | 16.7 | 0.9010 | 3.34 | 87 | 0.46 / 2.22 | 87 (59) | 24 / 0 | 1.28 / 0.44 | 1.6 | 0 |
| 21 to 24 | 1.16 | 35.6 | 14.7 | 0.9025 | 3.10 | 95 | 0.52 / 1.76 | 62 (29) | 25 / 0 | 0.87 / 0.77 | 1.7 | 1 |
| 24 to 27 | 1.01 | 45.5 | 15.2 | 0.8869 | 3.23 | 85 | 0.69 / 1.69 | 22 (12) | 22 / 7 | 0.76 / 0.58 | 3.8 | 113 |
| 27 to 30 | 0.96 | 42.7 | 15.4 | 0.8831 | 3.29 | 101 | 1.18 / 1.97 | 14 (2) | 13 / 5 | 0.22 / 0.59 | 4.6 | 253 |
| 30 to 33 | 0.69 | 59.4 | 14.2 | 0.8526 | 3.18 | 72 | 0.79 / 1.72 | 22 (10) | 16 / 1 | 0.94 / 0.52 | 2.6 | 35 |
| 33 to 36 | 0.78 | 57.1 | 16.8 | 0.8341 | 3.44 | 81 | 0.86 / 1.93 | 8 (4) | 15 / 10 | 0.77 / 0.48 | 4.7 | 225 |
| 36 to 39 | 0.74 | 63.2 | 18.8 | 0.8179 | 3.49 | 81 | 0.89 / 2.31 | 4 (1) | 7 / 8 | 0.60 / 0.50 | 5.3 | 308 |
| 39 to 42 | 0.74 | 81.5 | 19.6 | 0.8318 | 3.21 | 78 | 0.84 / 1.68 | 12 (2) | 9 / 6 | 0.21 / 0.64 | 5.5 | 210 |
| 42 to 45 | 0.83 | 70.9 | 18.1 | 0.8063 | 3.52 | 32 | 0.47 / 0.66 | 17 (7) | 13 / 2 | 0.85 / 0.73 | 5.6 | 160 |

(The slow bucket at 6 to 9 minutes is in the gated runs too: `ub-of4-g180a` 1.48 req/s, queue 18, 3 lost turns.)

Loss rate of returning turns by how long the session had been off the prefill when the request was admitted
(idle gap + queue wait; queue wait = `waited` of the first `Recompute diag` line, else the TTFT): turns / lost
turns (share) / lost M.

| Idle gap + queue wait | `ub-of4-g0`, first 18 min | `ub-of4-g0`, after minute 18 | `ub-of4-g180a` | `ub-of4-g180b` | `ub-of4-base` | `ub-of3-nooff60a` | `ub-of2-c60` |
|---|---|---|---|---|---|---|---|
| 0 to 20 s | 1,437 / 6 (0.4%) / 0.26 | 418 / 11 (2.6%) / 0.27 | 3,762 / 4 (0.1%) / 0.25 | 3,775 / 6 (0.2%) / 0.38 | 3,835 / 4 (0.1%) / 0.28 | 3,408 / 5 (0.1%) / 0.34 | 3,504 / 4 (0.1%) / 0.30 |
| 20 to 40 s | 199 / 6 (3.0%) / 0.21 | 407 / **353 (86.7%)** / 11.71 | 516 / 1 (0.2%) / 0.15 | 545 / 0 (0.0%) / 0.00 | 613 / 2 (0.3%) / 0.19 | 552 / 0 (0.0%) / 0.00 | 447 / 6 (1.3%) / 0.39 |
| 40 to 60 s | 91 / 11 (12.1%) / 0.41 | 180 / 150 (83.3%) / 5.21 | 228 / 2 (0.9%) / 0.05 | 222 / 2 (0.9%) / 0.03 | 224 / 2 (0.9%) / 0.05 | 232 / 2 (0.9%) / 0.04 | 278 / 2 (0.7%) / 0.54 |
| 60 to 120 s | 47 / 12 (25.5%) / 0.31 | 103 / 78 (75.7%) / 2.06 | 249 / 0 (0.0%) / 0.00 | 247 / 1 (0.4%) / 0.01 | 248 / 1 (0.4%) / 0.01 | 265 / 1 (0.4%) / 0.07 | 286 / 9 (3.1%) / 0.67 |
| 120 to 300 s | 101 / 28 (27.7%) / 0.88 | 100 / 80 (80.0%) / 2.51 | 243 / 8 (3.3%) / 0.54 | 261 / 3 (1.1%) / 0.17 | 251 / 17 (6.8%) / 1.05 | 224 / 10 (4.5%) / 0.42 | 222 / 47 (21.2%) / 2.18 |
| 300 s and more | 80 / 40 (50.0%) / 3.47 | 51 / 40 (78.4%) / 0.88 | 162 / 36 (22.2%) / 4.24 | 166 / 38 (22.9%) / 4.25 | 164 / 56 (34.1%) / 5.43 | 156 / 54 (34.6%) / 6.75 | 164 / 65 (39.6%) / 6.36 |

Reading, in order of time:

1. **From the start the prefill's host tier holds a resumable boundary for much less time than in any other
   run.** In the first 18 minutes, with throughput still normal in the good buckets (2.7 to 3.0 req/s at a hit
   rate of 0.96), 12% of the turns that had been off the prefill for 40 to 60 s lose their prefix, 26% at 60 to
   120 s and 28% at 120 to 300 s; the gated, base and no-offload runs lose 0% to 1% up to 120 s.
2. Between minutes 13 and 17 the queue grows from 2 to 18 requests at an unchanged hit rate (0.945 to 0.961),
   while recalls run at 11 to 14 a minute (0 to 13 per three minutes in `ub-of4-g180a`) and pushes at 36 to 61 a
   minute, over half of them tails.
3. **From minute 18 any session that was off the prefill for more than about 20 s has lost its newest boundary**:
   87% at 20 to 40 s, 76% to 83% beyond, 2.6% under 20 s. Throughput is then set by recompute: 0.7 to 1.4 req/s
   at 3.1M to 3.5M new tokens per three minutes, lost turns wait 30 s in the queue on average (TTFT p50 75 s),
   and the wait itself keeps every session past the 20 s. This is the amplifier; it is not the origin (step 1).
4. From minute 24 the host side fails to make room: 39 recalls abandoned for no host memory (none in any other
   run), 1,316 synchronous backups of 2.3K tokens on average that `cache_wait_diag` classes "other" (the
   copy-ahead walk reached the node and queued no copy: by its code no host room, a stale window, or only
   component state missing; none in any other run), host eviction calls at 2.6 to 5.6 ms each instead of 0.6 to
   2.0. Pushes fall to 4 to 22 per three minutes with no slot in use (0 to 0.2 in flight on average), so the
   selection finds nothing pushable, and the prefill evicts as many host tokens that no decode holds as tokens
   that one does (0.5M to 0.7M against 0.2M to 0.9M per three minutes; 25% of the phase's host evictions against
   0.5% and 1.8% in the gated runs): host KV is leaving before it could be pushed.

The candidates, each against the data and the code:

| Candidate | Verdict | Data | Code |
|---|---|---|---|
| Plain host eviction of full KV | Not the driver | Host tokens evicted 22.8M against 37.4M and 35.7M in the gated runs, 6.3K per request against 6.3K and 6.0K; 67% of the lost tokens are KV the prefill still holds | |
| The window (SWA) tier loses boundaries | **Yes: this is the class that grows** | 18.91M of 28.17M; `swa_branch` set in 752 of 815 lost turns; full KV still on the device below a host window in 285 turns (43.7M tokens); the step at 20 s | A match can end at a node only with a whole window of sliding-window KV above it (`create_match_validator`). The prefill's device window pool is 313,344 tokens (153 windows), its host window pool 1,834,240 (895 windows) |
| The draft sidecar displaced | Not a separate event | `pulled_draft_swa_tokens` equals `pulled_swa_tokens` in every run | The sidecar has no allocator; it is addressed by the window pool's host pages (`radix_host_ops.draft_swa_host_pool`) |
| A path host-locked by a push in flight when its next turn arrives: the request waits or recomputes | Ruled out | At most 0.83 pushes in flight on average in any 3-minute bucket, never 4 at a 30 s sample | Host locks are reference counts; the load-back and the admission take their own (`UnifiedRadixCache.load_back`, `_lock_node(..., lock_host=True)`) and none tests for another holder. A host lock blocks host eviction, duplicate reclaim and the write-back drop of the node. It is not neutral for windows, see below |
| Recalls landing over other sessions' host KV | Contributes, through the window pool rather than the full pool | Recalls inserted 275 against 77 and 96 (gated) and 125 (base); they land 563,200 tokens of windows, 31% of the host window pool (9% and 11% gated, 14% base); 39 fail for memory; 16.5M recalled tokens adopted as backups of device-resident nodes | A landing makes room in the window pool by evicting that pool's LRU tail (`_reserve_host_landing`), and when the tail is a host leaf the whole leaf goes, full KV included (`SWAComponent._evict_host_node`): window pressure evicts full KV out of the full tier's order |
| Copy channel or transfer link saturated by tail pushes | Ruled out | `ub-of4-g0` moves less than the gated runs: 920 pushes against 1,141 and 1,139, 21.9M new tokens landed against 45.4M and 47.0M, 44.2M tokens recalled in 2,720 s (16K a second against read rates of 250K to 490K, section 4.3); backup ack waits 32 ms each against 70 to 98, host loads 153 ms against 139 to 191 | |
| Congestion feedback | Yes, as the amplifier | Step 3 above | |

How pushing active sessions strips windows is **not established** from these logs: there is no counter of the
window pools and `SGLANG_SWA_DROP_DIAG` was off. The code offers three paths, all specific to a push or recall on
a path that is in use, which is what the gate prevents (with a gate the pusher also skips a leaf while a request
that ended on it is queued or running; with 0 the whole test is off, `_pick_coldest_host_leaf`). *(Inference for
all three; they are not exclusive.)*

- **Windows dropped from the device without a host copy.** The device window walk backs a slice up before
  dropping it only for a node without a Full host copy; for a node that has one the slice is dropped unless
  `SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES` is on (`SWAComponent._evict_device_next_node` and `_walk_backs_up`;
  the code's own comment: "A Full host copy says nothing about the window: a loaded-back or copied-ahead node can
  hold a device-only window slice"). The offload makes that state: a recall gives every device-resident node of
  the recalled range a Full host copy and no window (`adopt_received_backups` calls `commit_backup(node, pages,
  {})`; 16.5M tokens here, 6.6M and 13.1M gated, 7.3M base), and a push or recall host lock keeps Full host
  copies of device nodes from being reclaimed as duplicates while it is held. This is the path that fits the
  285 turns with full KV on the device and no device window. The same walk, on loaded-back or copied-ahead
  nodes, is the likely source of the 1.4M to 1.8M "held, not resumable" in the runs without the offload.
- **The host window pool's eviction order.** `lock_host_path` takes `inc_host_lock_ref` on every node of the
  path, which for the window component locks each node's trailing window: the slices leave the pool's LRU list
  and are put back at its most-recent end on release (`SWAComponent.acquire_component_lock` /
  `release_component_lock`). The tree's own copy-ahead pins Full only, with the comment that an SWA host lock
  "would hold a window of ancestors off the SWA host LRU and steer SWA host eviction onto host leaves"
  (`hicache_write_back_copy_ahead._pin_full_host`). Without the gate these cycles run on active paths after every
  turn, so their old slices stay young and the slices of sessions that are waiting to return, and whole young
  host leaves, are evicted instead (the "not stored" evictions). With the mark (`ub-of2-c60`) the pushed path
  was evicted from the full host tier soon after and its slices with it, which would explain why that run lost
  9% and not 41%.
- **A host window pool that cannot take new slices.** The room failures of step 4. Whether the pool is held by
  locks, by slices outside its LRU list or by something else cannot be read; the failures start six minutes after
  the losses, so they may be a consequence.

Checks that would settle it, cheapest first: (1) rerun `ub-of4-g0` for 30 minutes with `SGLANG_SWA_DROP_DIAG=1`
(one line per window dropped while its node keeps full KV, with the node's tier, `backuped` flag and caller
chain: device walk, host LRU walk or landing) and with the verification log, after adding the prefill's host
window pool occupancy to its gauge (the decode's gauge has it, the prefill's does not); (2) the same run with
`SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1`, and separately with `SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1`, the
two existing switches written for "full KV cached and no boundary a match can end at" (checked afterwards: BOTH were on,
set to 1 on the prefill, in every run of this document, `ub-of4-g0` included; so check (2) is void, the first
path above is less likely than it reads, and the windows were lost with both switches on); (3) host locks of the push and of the recall plan
on the Full component only.

The gate avoids the condition, it does not remove the fault: the same tree already loses 12% to 28% of the
turns off the prefill for 40 to 300 s before anything collapses, and no gate between 0 and 180 s was run.

### 11.4 What this says about the next step

With the gate and without the mark the offload is close to its useful limit for hit rate at this layout. The
gated runs still lose 4.8M to 5.2M tokens of prefix per phase, 15% to 16% of what the prefill computes; serving
all of it would move the prefill's hit rate from 0.9593 and 0.9601 to at most 0.966, and 4.0M to 4.2M of it is
35 or 36 turns of sessions idle five minutes or more whose full KV is gone from the prefill and was not brought
back from a decode: a question of how much KV the three hosts keep for that long (12.3M tokens on the prefill,
13.2M on each decode, of which the decodes evicted 10M to 19M landed tokens per 1,500 s in the logged runs), not
of push policy, which is at 2% to 3% in the 120 to 300 s bucket and at 0% to 1% below it. The offload already
recovers a third of what a prefill without it loses (4.8M to 5.2M against 7.6M to 7.8M). The larger levers are
elsewhere. First, the time the prefill spends in cache waits: 979 to 1,197 s of a 2,700 s phase with the
offload and 1,498 to 1,514 s without it; the runs without the offload are 9% to 12% below main and spend 300 to
535 s more there, and the gated variant may have given 100 to 200 s back (not separable from noise). Second,
the window tier: "full KV held, not resumable" is 0.4M to 0.6M in the gated runs, 1.4M to 1.8M without the
offload and two thirds of the no-gate collapse, (the two existing switches for it,
`SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES` and `SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED`, were already on in all these
runs, so what remains is not covered by them). The decode-resident
prefix share is not a throughput lever at a prefill-bound layout: it removes transfer bytes, the prefill still
has to hold the prefix to compute the new tokens, and the run that raised the share from 41% to 46% of requests
to 61% to 65% by pushing active sessions is the one that collapsed.
