# P/D against the best aggregated curve: a fair comparison and where the gap is (2026-12-13)

Muse Spark, AgentX, TPU7x. "Aggregated" here is `devjain-tp-best`, the aggregated line on dash
`d-98daa381-510e-4d1f-8641`, not my own reruns of the submission profile (see the correction in README 18.2).
Scripts: `repro/enghour.py`, `repro/agghour.py`, `ubench-muse/pdhour.sh`, `ubench-muse/tracemix.py`.

> **Where this stands on 2026-12-19 (sections 19 to 24 are newer than the block below).** Best 1P:1D P/D point:
> 37,122 to 37,890 tok/s per chip at p90 144 to 147 (8 chips, cap 16, 56 lanes). Best aggregated point: 43,247 at
> 120.4 (4 chips, 32 lanes). In requests per chip-second the two are level at cap 16 (-1.4% and +0.8%); the tok/s
> difference is tokens per request, which fall as a run goes deeper into the benchmark's conversation list, and an
> 8-chip run goes 3.2 to 3.8 times as deep as a 4-chip one (sections 23 and 24). Against the designated target
> `devjain-tp-best`, P/D is +2.6% at p90 222, +7.4% at p90 253 and -13.7% at p90 113 (23.4). **Equal-size
> comparison, run on 2026-12-19 (section 25):** on the same 8 chips two aggregated engines read 35,079 at p90
> 129.5, and 1P:1D P/D 37,432 at 143.7 (56 lanes) and 38,177 at 142.4 (64 lanes, 40.5 minutes): P/D +6.7% and
> +9.4%. The 43,247 target is a one-hour, 4-chip figure; at 45 minutes it reads 41,036. Found the same day: the
> decode's transfer slots are held by cold prompts through their whole prefill, which leaves 7% to 10% of decode
> capacity empty (25.3). Separate slots for short and long transfers, counted by what the decode still holds,
> returned no throughput at 72 lanes (37,144 against 37,501; it did end the timed-phase timeouts, 0 against 25;
> 25.4). The turns that wait are cached on the prefill but evicted from the decode, so they still counted as long.
> A second version that counts by the prefill's work, guessed on the decode from the prompts it has received,
> lost 8.7% against a same-hour control (33,438 against 36,614, no errors, cache read 96.2% against 96.4%; 25.6):
> the guess is wrong for prompts the prefill has to recompute and for requests too long to share a prefill pass,
> and those fill the short slots. **A third version reads the outcome instead: a short transfer that later transfers keep
> arriving before gives its slot back; a fourth gives those stuck transfers a bound of their own. Eight same-hour
> pairs against the unchanged tree (five at 72 lanes, three at 64; default cluster): +10.1%, +10.7%, +2.4%, +7.5%,
> +0.3%, +4.8%, +7.0%, -0.5% tok/s per chip: mean +5.3%, standard error 1.5 points (+6.2% at 72 lanes, +3.8% at
> 64). First-token wait falls 11% to 28%, cache read is level (-0.04 point on average), and the one request
> that times out (after 600 s, the same turn every time) does so in 5 of 8 unchanged runs and 1 of 12 changed
> ones (25.8, 25.10).** The best
> point of that evening is 64 lanes, cap 16: 37,228 to 38,308 at p90 141 to 143, on the aggregated line (-3.3% to
> +0.1%). Cap 20 and 24 add no throughput and cost 22% to 30% of the interactivity; cap 14 and 12 move along the
> aggregated line (36,986 at p90 153, 35,452 and 35,852 at p90 167: -0.5%, -0.5%, +0.8%) and at cap 12 the better
> load is 56 lanes (25.10). Open: the three KV pools add up to 31.7M tokens and behave like 18M; where the offload
> avoids duplicate KV and where it does not is in 25.11, the measurement is running. With
> the decode fed its own ceiling shows: about 2,400 to 2,500 output tok/s from 14 rows up. Engine work left: prefill forward 1.2x to
> 1.33x identified (worth 2% to 4% at 1P:1D, section 21); decode fp4 experts run 8% above their copy-only
> time, at most 5% of the step (24.3); ~~packed 4.5-bit KV storage would give a pool 1.78 times larger~~ (withdrawn 2026-12-19: lossy on this model, see the correction in 24.5). VR200 per dollar: 0.71x to 0.83x as scored, less at equal depth.

> **2026-12-20 (25.13, 25.14).** Larger host pools (80 GB a rank on the prefill, 88 on the decode) are +4.6% and
> +5.4% on same-hour pairs and now the default: 38,731 at p90 140.4 at 64 lanes, cap 16. The change that evicts
> pushed sessions before host copies passed its unit and static checks and lost in the replay (requests/s -5.8%,
> p90 -7.5%): closed. At high interactivity one prefill feeds two decodes: 30,283 at p90 304.8 (cap 4), 31,598
> at 270.0 (cap 5), 33,275 at 246.2 (cap 6), one run each, first-token wait 11.5 to 27 s. Against the sheet of the
> recipe `exos-muse-spark-agg-knobs` (26,791 at p90 260.9, 15,213 at 451.9) that is +17% to +25%; against my own
> capped aggregated runs it is level (+0.5% to +3.7%). P/D has no point above p90 412; the sheet has three.
>
> **2026-12-20 (25.15).** The far end is measured. Three decodes per prefill with 8-token verify: 20,678 at p90
> 392.0 at cap 2 (+9.7% against the `exos-muse-spark-agg-knobs` sheet), and with the fused draft kernels 22,079
> at p90 433.1 (+35.0%) and 14,930 at p90 567.9 at cap 1, above the sheet's two last points (9,140 at 554.9, 7,366
> at 561.0) on both axes. One run each. The kernels' accuracy at 8-token verify then passed its checks (128K: 678
> right against 628 of 864; 256K: 382 against 402 of 576, inside the rule written before the run), and the profile
> change is committed locally for caps 1 to 5. Cap 3 on three decodes: 24,950 at p90 338.1 (+12.8%), 4% under my
> prediction. Cap 8 on two decodes: 34,071 at p90 214.1 (+5.5%), prefill-bound. Against my capped aggregated runs
> these are -17% to -1%. The push-cadence change was neutral; the push path's real fault is
> that pushes the decode refused hold 2.5 of the prefill's 4 push places for 100 s each (fix written, under test).

> **2026-12-20 (25.16).** Correction to the far end. Under the strict longest-prompt-first order that every P/D
> point since 2026-12-15 ran on, short prompts wait up to 39 minutes and 11% to 51% of the lanes are held by
> requests waiting over a minute; lanes added at caps 1 and 2 mostly parked (requests +2.2% and +4.1% for 40% and
> 31% more lanes). The sheet's points above p90 260 are light-load runs (1 to 8 lanes on 4 chips), so the bar there
> is the capped aggregated line (P/D -8.8% to +3.7%). At the high-throughput end P/D serves as many requests a
> chip-second as the sheet (+1.0% at p90 139, -1.9% at 165); the 4% to 6% tok/s deficit is request size. A bound on
> overtaking is written and tested (branch `muse-main-pd-lpf-yield`); its first runs are in flight.

<!-- BEST-LINE-START -->
## Current state (updated 22:59 UTC, 2026-12-13): three TPU lines

All runs are one hour on gsc. Sections 1 to 16 below are the analysis in the order it was done; where they
disagree with this block, this block is newer. Two earlier statements are superseded: **"P/D is ahead of
aggregated above p90 250"** (true only against the four `devjain-tp-best` jobs) and **"P/D is 10% to 14% behind
below p90 215"** (that was against a straight line between two `devjain-tp-best` points; the aggregated engine
measured there is higher).

**1. Aggregated with a capped batch, 32 lanes** (4 chips, image `muse-submission-dcc5fd2f60`, adaptive interval
off; dash sheet `alisachen-muse-tpu7x-agg-smallcap-frontier`):

| Profile (running, verify, interval) | Jobs | tok/s per chip | p90 / p50 | TTFT mean / p90 | Against the `devjain-tp-best` line (public aggregated points past 343) | Against VR200 per dollar |
|---|---|---|---|---|---|---|
| 12, 4, 64 | `j-a6575990-b481-42b6-8d94` | 42,140 | 129.9 / 160.6 | 7.9 / 9.8 s | +6% | 0.83x |
| 12, 4, 128 | `j-d184d1dd-3d62-46f2-bb47` | 39,511 | 167.0 / 219.7 | 13.3 / 10.4 s | +11% | 0.90x |
| 16, 4, 256 | `j-c4ada5fb-9357-4e7b-8f6d` | 33,225 | 215.5 / 300.0 | 23.3 / 15.9 s | +10% | 0.85x |
| 12, 4, 256 | `j-8d47d829-033b-4091-a373` | 33,329 | 220.4 / 294.5 | 23.5 / 16.0 s | +12% | 0.87x |
| 8, 4, 256 (two runs) | `j-d97a042b-a84a-474c-8c0f`, `j-69e6fb26-0759-464c-bbbf` | 33,123 and 33,142 | 233.6 and 233.2 / 299 to 303 | 24 / 17 to 21 s | +18% | 0.89x |
| 7, 4, 256 | `j-fd303136-27a7-4427-a2ca` | 32,222 | 250.0 / 310.0 | 24.9 / 21.3 s | +25% | 0.91x |
| 6, 4, 256 | `j-76688717-9e5d-493d-b655` | 30,955 | 283.1 / 336.5 | 27.6 / 28.1 s | +35% | 0.96x |
| 5, 4, 256 | `j-c8544531-c2f5-4035-8804` | 28,538 | 313.0 / 366.0 | 33.7 / 42.2 s | +40% | 0.95x |
| 4, 8, 512 | `j-91f6b377-2a14-43cf-81e4` | 25,020 | 388.5 / 481.5 | 44.0 / 39.3 s | +54% | 0.97x |
| 3, 8, 512 | `j-f779453e-d8fa-44d9-ad6b` | 21,263 | 488.1 / 643.4 | 54.2 / 60.1 s | +97% | 1.06x |
| 1, 8, 256 | `j-c40b49ac-a1c7-4821-a9cf` | 14,565 | 575.4 / 677.3 | 70.7 / 113.2 s | past every published TPU point | 0.97x (VR200 extrapolated 44 units past its last point) |

Off the line: 8, 4, 64 (36,477 at 160.7); interval 256 at caps 4 and 3 (24,681 and 25,115 at 365 to 369; 19,545 to
19,817 at 458 to 461 in three runs); interval 128 at caps 4 and 3; cap 2; 8-token verify at caps 5 and 6.

**The same with 16 or 22 lanes, so that fewer requests wait:**

| Lanes; running, verify, interval | Job | tok/s per chip | p90 / p50 | TTFT mean / p90 | P/D best line there |
|---|---|---|---|---|---|
| 16; 6, 4, 256 | `j-54ec6a1a-6a59-41ff-a1b1` | 26,036 | 285.6 / 358.4 | 4.1 / 6.7 s | 25,230 (aggregated +3%) |
| 16; 4, 8, 256 | `j-9d8638a5-698b-4626-b5f2` | 22,670 | 315.6 / 447.7 | 8.1 / 15.4 s | 23,380 (aggregated -3%) |
| 16; 3, 8, 256 | `j-88e87c43-5d7b-444c-917f` | 20,139 | 359.3 / 528.2 | 11.2 / 22.1 s | 20,590 (aggregated -2%) |
| 22; 4, 8, 256 | `j-d9115188-ddca-46f4-a042` | 22,213 | 377.9 / 469.4 | 23.7 / 34.2 s | 19,750 (aggregated +12%) |

**2. P/D best line** (base tree `cdc6c546b8`; dash sheet `alisachen-muse-tpu7x-pd-best-frontier`):

| p90 | Layout, lanes, decode cap | Job | tok/s per chip | TTFT mean | Against `devjain-tp-best` | Against the aggregated capped line (32 lanes) |
|---|---|---|---|---|---|---|
| 131.0 | 1P:1D, 48, 16 | `j-f3907970-07eb-436c-8add` | 34,004 | 4.0 s | -14% | -19% |
| 156.3 | 1P:1D, 48, 12 | `j-223fa1ca-8c2f-45f1-b636` | 32,990 | 5.6 s | -10% | -18% |
| 168.6 | 1P:1D, 48, 10 | `j-f346b473-ba4d-462e-a651` | 30,894 | 7.6 s | -13% | -21% |
| 174.2 | 1P:1D, 44, 10 | `j-26c775d1-5803-4bb2-bed1` | 30,745 | 4.9 s | -12% | -20% |
| 200.0 | 1P:1D, 44, 8 | `j-4e44f715-57d0-4e08-b7cd` | 28,951 | 7.1 s | -10% | -18% |
| 210.6 and 211.2 | 4P:6D, 224, 8 (two runs) | `j-d17e0575-3657-4acd-b8fc`, `j-b7051876-6aa9-49fa-9359` | 28,569 and 28,981 | 9.2 and 8.5 s | -7% and -6% | -16% and -14% |
| 236.4 | 1P:1D, 32, 6 | `j-2c61977c-6d03-445c-b35d` | 26,558 | 4.7 s | -4% | -19% |
| 237.6 | 1P:2D, 48, 8 | `j-8c3d821c-64c0-425c-8e67` | 26,672 | 3.3 s | -3% | -19% |
| 270.6 | 1P:2D, 48, 5 | `j-dc3205a9-a12a-4643-861b` | 25,438 | 4.6 s | +6% | -19% |
| 298.0 | 1P:2D, 48, 4 | `j-c17e7531-25a3-4826-8770` | 25,061 | 5.6 s | +16% | -16% |
| 301.8 | 1P:2D, 48, 4 (second run) | `j-0a4f3f1a-8dd7-4933-9a6d` | 24,432 | 6.1 s | +14% | -17% |
| 303.3 | 1P:2D, 48, 4 (third run) | `j-5bf906d5-9ca9-483b-ad90` | 24,805 | 6.1 s | +17% | -15% |
| 327.3 | 1P:2D, 48, 3, 8-token verify | `j-9ea84dcc-402e-402d-83af` | 22,031 | 8.4 s | +15% | -21% |
| 400.5 | 1P:2D, 40, 2, 8-token verify | `j-fcaf0043-95dd-4f61-9843` | 18,733 | 8.4 s | +19% (line to the public 8-lane point) | -24% |
| 407.2 | 1P:2D, 32, 2, 8-token verify | `j-6750b1c6-062d-4ca8-be12` | 18,638 | 4.8 s | +20% | -23% |
| 413.6 | 1P:1D, 16, 1, 8-token verify | `j-be2fde6f-b828-4448-9ff6` | 7,836 | 18.7 s | | |

**3. `devjain-tp-best`** (the aggregated target): 41,528 at 113.1; 29,601 at 221.9; 25,462 at 252.8; 17,915 at
342.6; TTFT p90 5 to 10 s.

What the lines say:

- **The aggregated engine with a capped batch is the best TPU configuration at every p90 measured.** It is 6% to
  97% above `devjain-tp-best` and the public aggregated points, 14% to 24% above P/D, and 0.83x to 1.06x of VR200
  per dollar (the `devjain-tp-best` line and the public points give 0.41x to 0.83x).
- **Below p90 240 that lead comes at a TTFT like P/D's** (cap 12 at intervals 64 and 128: mean 8 and 13 s; P/D 4
  to 9 s). There P/D is 15% to 21% behind.
- **Above p90 270 the lead at 32 lanes is bought with the queue** (mean TTFT 28 to 71 s). With 16 lanes and the
  same caps the aggregated engine's TTFT is P/D's or lower (4 to 11 s) and it is level with P/D: +3%, -3%, -2% at
  p90 286, 316 and 359.
- **Against `devjain-tp-best` P/D is 6% to 17% ahead from p90 271 to 327** at a similar TTFT; that comparison is
  between a line that uses the capped-batch setting and one that does not.
- Why (section 15): per request the aggregated engine spends 5.6 chip-seconds against P/D's 6.1 at the same
  interactivity, because P/D leaves 22% of its chip time idle (the prefill engine waits 42% of the hour) while the
  aggregated device always has a queue; P/D's decode is the more efficient of the two (3.6 against 4.2
  chip-seconds per request). And 32 lanes carry 12% more tokens per request than 48 (section 16).
- The P/D measurements themselves are solid (the 1P:2D point has three runs within 1.3%, the 4P:6D point two
  within 1.4%); what was incomplete was the reference.

**Update 16:45 UTC, 2026-12-14: lost prefixes at high lane counts (MAIN_PORT.md, 14:17 and 16:29 entries).**
Under host pressure the decode used to drop the host copy of prefixes the prefill had pushed to it, and the prefill
then recomputed them. Branch `muse-main-decode-keep-host` (fork, `613c70cca2`) keeps those copies. On 1P:3D it is
+27.9% at 88 lanes (18,183 mean of two against 14,219) and +5.2% at 76, and 88 lanes now beats 76. That is a fix
of a lossy regime **below this best line**, not a new best point: 1P:3D at 88 makes the same req/s as 1P:2D at 48
with one decode more. Past 88 lanes on 1P:3D the prefill is the limit (13K new tok/s, flat), and 100 lanes loses
13% to 21% to cache churn. In flight: the fix on the best-line layout, 1P:2D cap 5 at 48, 56, 64 lanes, and 2P:5D at
160 lanes, to test whether more lanes or more prefill per chip moves the P/D line toward the aggregated one.
<!-- BEST-LINE-END -->

## 1. The two curves

`devjain-tp-best` (4 chips, 3,600 s, image `muse-submission-fd30f88e01`; profile = running requests, verify
tokens, decode steps between prefill batches):

| Lanes | Profile | Job | tok/s per chip | p90 / median interactivity | Requests per s | TTFT mean |
|---|---|---|---|---|---|---|
| 10 | 8, 4, 256 | `j-3f8f7558-3cd9-43d0-bad9` | 17,915 | 342.6 / 453.1 | 0.437 | 2.5 s |
| 16 | 16, 4, 256 | `j-a9854b16-951f-4748-8d6c` | 25,462 | 252.8 / 348.1 | 0.677 | 3.7 s |
| 22 | 16, 4, 256, adaptive interval off | `j-70831c76-1413-4fe6-9bb7` | 29,601 | 221.9 / 301.5 | 0.765 | 11.4 s |
| 32 | 20, 4, 64, adaptive interval off | `j-c4ff0378-70df-4de9-9a9c` | 41,528 | 113.1 / 148.0 | 1.010 | 7.6 s |

The image's own profiles use interval 64 at every load; interval 256 is what lifts the 10- to 22-lane points.

Our P/D best points (dash sheet `alisachen-muse-tpu7x-pd-best-frontier`):

| p90 | Layout, lanes | Job (carrier for nap runs) | tok/s per chip | `devjain-tp-best` there | Gap |
|---|---|---|---|---|---|
| 131.0 | 1P:1D, 48 | `j-f3907970-07eb-436c-8add` | 34,004 | about 39,570 | -14% |
| 156.1 | 2P:3D, 112, active-session routing | `j-b9982b79-957c-437d-9ec7` | 30,026 | about 36,810 | -18% |
| 159.1 | 2P:3D, 112, active-session routing | `j-4ac7e207-0a90-434b-995a` | 29,581 | about 36,490 | -19% |
| 177.4 | 2P:3D, 112, gateway, cap 12 | `j-049ef150-c770-45e8-9d0d` | 29,209 | about 34,480 | -15% |
| 196.7 | 3P:5D, 144, active-session routing | `j-987b9163-7e8b-4bac-8d58` | 26,462 | about 32,360 | -18% |
| 197.1 | 3P:5D, 144, gateway | `j-eff1a6ed-965c-416a-bdf0` | 26,156 | about 32,320 | -19% |
| 201.1 | 3P:5D, 144, gateway | `j-459835a8-cdee-4ea8-af6c` | 25,437 | about 31,880 | -20% |
| 222.6 | 3P:5D, 120, gateway | `j-579a2bbf-8cc7-424e-9c62` | 22,383 | 29,507 | -24% |

"There" is a straight line between the aggregated points; it has no measurement between p90 113 and 222, which
is where six of our eight points sit. Same chip on both sides, so the per-dollar gap is the same percentage.

## 2. The gap is two factors, and the larger one is not engine efficiency

tok/s per chip = requests per chip-second x tokens per request.

| p90 | Chip-seconds per request, P/D | Aggregated there (interpolated) | P/D against aggregated | Tokens per request, P/D | Aggregated | P/D against aggregated |
|---|---|---|---|---|---|---|
| 131 | 4.52 | 4.17 | 8% worse | 154K | 163K | -6% |
| 156 | 4.25 | 4.46 | 5% better | 127K | 161K | -21% |
| 177 | 4.38 | 4.71 | 7% better | 128K | 159K | -19% |
| 197 | 4.94 | 4.93 | equal | 131K | 157K | -17% |
| 223 | 5.84 | 5.24 | 11% worse | 131K | 155K | -15% |

Aggregated chip-seconds per request are measured at p90 113.1 (3.96) and 221.9 (5.23) and interpolated between;
the controls of section 7 replace the interpolation.

(Tokens per request are input plus output on both sides.)

**Per request served, P/D is within 11% of the best aggregated curve and ahead at p90 156 to 177. What reads as
-15% to -24% on the dashboard is mostly that our multi-engine runs replay requests with fewer tokens.**

### The token mix follows the lane count

Mean input tokens per request (profiled requests; several independent runs per lane count agree within 2%):

| Lanes | 10 | 16 | 22 | 26 | 32 | 40 | 48 | 52 | 56 | 64 | 112 | 120 | 144 | 244 (GB300) | 1,024 (VR200) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K tokens | 163 | 150 to 153 | 154 | 153 | 164 | 160 | 149 to 153 | 141.5 | 136 | 129 | 126 to 127 | 130 | 130 | 144 | 142 |

- Same lane count, different engines and clusters: 48 lanes 149.4K to 152.9K over five runs (submission line,
  main, main with offload); 52 lanes 141.3K to 141.6K over three runs (nap 45 minutes and gsc one hour). So it is
  a property of the replay at that concurrency, not of the system or the run length.
- A run consumes more traces the more lanes it has (60 traces at 32 lanes, 103 at 48, 258 at 144), and the traces
  it adds beyond the first 50 to 60 are shorter: in the 144-lane run the 51 traces shared with the 32-lane
  aggregated run average 272K tokens per request, the other 207 average 108K.
- Output tokens per request are the same everywhere (976 to 1,047), and so is the prefill work per request (section
  3). A request with a shorter cached context costs about the same to serve and is credited fewer tokens.
- Consequence: 64 to 144 lanes is the worst place to sit on this metric; 16 to 48 lanes is the best. Any layout
  that needs 112 to 144 lanes starts 16% to 21% behind a 4-chip engine at 16 to 32 lanes before efficiency counts.

## 3. Where the chip time goes (device launch log of chip 0, timed phase)

Chip-seconds per completed request. Aggregated rows are my reruns of the image's interval-64 profile (the only
aggregated runs with a device log so far); programs are attributed by name (`get_logits_mul` = decode step,
`compile_mlir_as_strided` of 5 ms or more = prefill step of about 200 tokens, shorter = small per-step programs).

| Run | p90 | Total | Decode steps | Prefill | Small programs, draft | Idle |
|---|---|---|---|---|---|---|
| Aggregated, 32 lanes `j-34ab7828-8c77-454d-aa22` | 113.7 | 3.79 | 1.99 | 1.39 | 0.22 | 0.18 |
| Aggregated, 26 lanes `j-bb4eec8f-4019-44b7-aeb2` | 124.9 | 3.85 | 2.16 | 1.24 | 0.28 | 0.17 |
| Aggregated, 16 lanes `j-520a4d80-c95c-4ce3-b8d4` | 185.1 | 5.64 | 2.66 | 1.26 | 1.06 | 0.66 |
| P/D 2P:3D, cap 12 (`ub-gw23-c112r12`) | 177.4 | 4.38 | 2.48 (decode chips busy) | 1.20 (prefill chips busy) | in decode | 0.55 prefill + 0.15 decode |
| P/D 3P:5D, 144 lanes (`ub-sp-35`) | 196.7 | 4.94 | 2.92 | 1.24 | in decode | 0.62 prefill + 0.17 decode |

(README 16.7 split the aggregated hour at a 40 ms program length and called 2.9 of it decoding and 0.8
prefilling; by program name it is 2.0 and 1.4. The total, 3.8, is unchanged.)

Per engine:

| | Prefill engines | Decode engines |
|---|---|---|
| 2P:3D, cap 12 | 67% to 69% busy; 12.2K to 12.5K new tokens per s; 5.9K to 6.3K per batch; hit rate 0.953 to 0.962, 33% to 34% of hits from host; queue empty at 41% to 52% of batch formations | 93% to 95% busy; 6.5 to 7.6 requests running on average; step 10.5 to 11.5 ms |
| 2P:3D, cap 16, active-session routing (`ub-sp-23b`) | 69% to 71% busy; 12.6K to 12.9K new tokens per s; queue empty 41% to 56% | (being read) |
| 3P:5D, 144 lanes | 65% to 68% busy; 11.8K to 11.9K new tokens per s; 5.4K to 5.8K per batch; hit rate 0.954 to 0.961, 25% to 28% from host; queue empty 56% to 66% | 90% to 96% busy; 4.2 to 5.3 running on average (p90 8 to 9); step 8.3 to 9.4 ms |
| Aggregated, interval 64 | one engine: 80.5% busy at 10 lanes, 88.3% at 16, 95.7% at 26, 95.3% at 32; hit rate 0.971 to 0.973 | 1.7 / 2.5 / 6.2 / 7.8 requests decoding (batch-line mean) |

## 4. Layer by layer

| Layer | What the data say | Size |
|---|---|---|
| Benchmark mix | Tokens per request fall from 150K to 165K at 16 to 48 lanes to 126K to 130K at 64 to 144 | -16% to -21% of tok/s at 112 to 144 lanes |
| Routing | Hash routing left one prefill with a queue of 9 to 17; least-loaded and active-session placement fixed it (26.2K to 29.4K became 29.6K to 30.0K at 2P:3D). The image gateway still skewed the prefills at 168 lanes | done at 2P:3D; open at 3P:5D 168 |
| Layout (P:D ratio) | Prefill chips idle 29% to 35% at the best points; the ratio is set by interactivity (decodes), not by prefill load | 0.55 to 0.62 of 4.4 to 4.9 chip-seconds per request |
| Prefill engine | Device rate about 18K new tokens per s when busy (0.22 chip-ms per token) against the aggregated engine's 0.28 to 0.31 in 200-token steps. New tokens per request are the same as aggregated at the same lane count (correction in section 11) | prefill compute per request is equal or lower (1.20 to 1.24 against 1.24 to 1.39) |
| Cache | Hit rate 0.970 to 0.974 at 1P:1D with 32 to 48 lanes, as aggregated (0.971 to 0.973); 0.954 to 0.964 at 52 to 184 lanes, where 22% to 50% of hits come back from host | follows the lane count (section 11) |
| Decode engine | 90% to 96% busy, but at 4 to 8 running requests, where a step costs 8.3 to 11.5 ms. Device-bound at 5 or more running; per-arrival host waits 2.4% to 2.7% (fix ready, unit-tested, not yet run); long stalls 2% on a saturated decode (open) | decode compute per request 2.5 to 2.9 against 2.0 to 2.7 aggregated |
| Decode kernel | Same megakernel on both sides, same speed: 10.3 ms per step at 6.8 running aggregated, 10.5 ms at 6.5 running on a P/D decode. Step = about 4.2 ms fixed + 0.77 ms per request, so a small batch is expensive per token: 16 running gives 2,470 tok/s per engine, 8 gives 1,790, 4 gives 1,330 to 1,460 | the fixed part is the lever |

## 5. Does the P/D run benefit from disaggregation?

- **On the decode side, yes.** Nothing interrupts a P/D decode, so it holds p90 197 with 5 requests running on
  average and p90 177 with 6.5 to 7.6. The aggregated engine with interval 64 needs about 2.5 to 3.7 running to
  hold p90 185, and reaches p90 222 only with interval 256 and mean TTFT 11.4 s.
- **On the prefill side, no.** The dedicated prefill engines idle a third of the time. (An earlier version also
  said they recompute the previous turn's output; that was wrong, see section 11.)
- **Net:** per request served the two cancel to within 11%. P/D does not waste chips relative to aggregated; it
  also does not gain any at the points measured so far.

## 6. What follows

1. **Trade TTFT for interactivity on a small layout** (TTFT is not on the chart). Hold the decode at a small fixed
   batch and keep it full with a queue: the decode then runs at its cap all the time, every request gets the
   cap's speed, and waiting moves to TTFT. Expected decode capacity at 1,030 output tokens per request: cap 12
   about 2.1 requests per s, cap 8 about 1.7, cap 6 about 1.5, cap 4 about 1.3; one prefill delivers up to 1.9.
2. **Run at 40 to 48 lanes** (150K to 160K tokens per request). 1P:1D at 48 lanes is the one P/D point without the
   mix penalty.
3. ~~Give the prefill the decode's output KV.~~ Withdrawn (section 11): the replay sends the recorded history, so
   neither system can reuse generated KV, and both compute the same new tokens per request.
4. **Decode fixed cost per step** (4.2 ms of verify): the kernel-level lever for every high-interactivity point,
   on both systems. Not started.

## 7. Runs in flight (gsc, one-hour timed phase)

Predictions written before the results.

| Runs | Jobs | Prediction | Falsifier |
|---|---|---|---|
| 1P:1D, 52 lanes, decode cap 12 / 10 / 8 / 6 / 4 (prefill keeps 16) | `j-90181b47-fb87-4233-b5f4`, `j-c927e5ea-679d-4176-9ef5`, `j-9c78a50b-3c3e-48fc-b807`, `j-c9eaa07f-bbbe-4b4a-9803`, `j-3a0800d1-e952-4e26-9bb6` | p90 about 175 / 195 / 210 / 250 / 320; throughput about 32K / 32K / 29K to 31K / 26K / 22K to 24K | cap 8 below 27K or below p90 195; hit rate below 0.95 |
| 1P:1D, 44 lanes cap 8 and cap 10; 40 lanes cap 8 | `j-0e51bb96-bf5f-40d6-8254`, `j-26c775d1-5803-4bb2-bed1`, `j-9154eee0-15e1-4c71-95b0` | fewer lanes: less waiting, more tokens per request; 28K to 30K at p90 205 to 225 | decode not full (mean running under 6) and throughput under 26K |
| 1P:1D, 48 lanes, cap 12 / 10 / 8 / 6 | `j-223fa1ca-8c2f-45f1-b636`, `j-f346b473-ba4d-462e-a651`, `j-6024242b-e9b5-4ba2-b1b0`, `j-2a91f55b-6bfd-430e-8a23` | the 153K-token mix: cap 8 about 31K to 32K at p90 about 205, on or above the aggregated line (31.4K) | cap 8 below 29K |
| Aggregated, interval 256: 16 lanes (16, 4, 256), 22 (16, 4, 256), 26 (19, 4, 256), 32 (20, 4, 256) | `j-7582e587-10f9-4e6c-b508`, `j-c9532c8c-1efa-4a90-877e`, `j-16eaecc1-49d4-4c71-b3a9`, `j-11668f00-8671-4634-b1e7` | 16 and 22 lanes reproduce `devjain-tp-best` within 5% on image `muse-submission-dcc5fd2f60`; 26 and 32 lanes fill the line between p90 113 and 222 | 22 lanes below 28K or below p90 205 |
| Aggregated with the same trade: 26 lanes running 16; 32 lanes running 16 / 12 / 8, interval 256 | `j-ef39cea5-2951-47af-8698`, `j-c4ada5fb-9357-4e7b-8f6d`, `j-8d47d829-033b-4091-a373`, `j-d97a042b-a84a-474c-8c0f` | the aggregated line also moves right when its running cap is lowered; this is the line P/D has to beat if both sides trade TTFT | no change against (20, 4, 256) |

Two controls at 24 and 28 lanes failed at start (the image only serves its own swept concurrencies) and were
deleted: `j-76e2bbcf-4bc7-4049-a56f`, `j-c6a7ba73-7911-47f5-8567`.

Also running on nap (45-minute phase, submitted 09:27 UTC): cap 12 twice and cap 8 at 2P:3D, cap 8 at 3P:5D, a
third repeat of 2P:3D at cap 16, 128 lanes under cap 12, 3P:5D at 156 and 168 lanes, 4P:5D, cap 12 at 1P:2D.

## 8. Against the GPUs, per dollar (corrected; README 18.4)

`devjain-tp-best` is ahead of GB300 disaggregated by 15% to 24% per dollar (dynamo-trt; 40% to 72% ahead of
dynamo-sglang) and behind VR200 disaggregated by 17% to 29%. Our P/D best line is level with GB300 disaggregated
(dynamo-trt) and 30% to 35% behind VR200. GB300 at 244 lanes and VR200 at 1,024 lanes replay 142K to 144K tokens
per request, between our two regimes.

## 9. First results of the small-cap runs (nap, 45-minute phase, 11:30 UTC)

| Run | Layout, lanes, decode cap | tok/s per chip | p90 / median | Requests per s | TTFT mean / p90 | Tokens per request | `devjain-tp-best` there | Gap | Chip-seconds per request, P/D / aggregated |
|---|---|---|---|---|---|---|---|---|---|
| `ub-sp23-c112c` | 2P:3D, 112, 16 | 29,919 | 157.2 / 216.8 | 4.766 | 5.2 / 11.9 s | 126K | 36,690 | -18% | 4.20 / 4.47 |
| `ub-sp45-c184s` (30 minutes) | 4P:5D, 184, 16 | 28,733 | 160.8 / 218.6 | 7.894 | 2.3 / 3.7 s | 131K | 36,300 | -21% | 4.56 / 4.52 |
| `ub-sp23-c112r12a`, `ub-sp23-c112r12b` | 2P:3D, 112, 12 | 29,108 / 28,723 | 176.9 / 177.5 | 4.61 / 4.52 | 6.0 to 6.3 / 13.5 to 15.2 s | 126K | 34,500 | -16% / -17% | 4.34 to 4.42 / 4.71 |
| `ub-sp23-c128r12` | 2P:3D, 128, 12 | 25,816 | 176.3 / 220.9 | 4.398 | 13.3 / 31.1 s | 117K | 34,600 | -25% | 4.55 / 4.70 |
| **`ub-sp35-c156`** | 3P:5D, 156, 16 | **27,713** | **191.5** / 276.3 | 6.685 | 3.6 / 6.0 s | 133K | 32,930 | -16% | 4.79 / 4.87 |
| **`ub-gw12-c60r12`** | 1P:2D, 60, 12 | **27,305** | **202.5** / 295.2 | 2.349 | 8.3 / 22.9 s | 139K | 31,730 | -14% | 5.11 / 5.00 |
| **`ub-sp23-c112r8`** | 2P:3D, 112, 8 | **26,406** | **212.0** / 232.8 | 4.153 | 10.0 / 19.9 s | 127K | 30,690 | -14% | 4.82 / 5.11 |
| **`ub-sp35-c144r8`** | 3P:5D, 144, 8 | **25,556** | **221.0** / 279.3 | 6.312 | 4.1 / 9.2 s | 130K | 29,700 | -14% | 5.07 / 5.22 |

`ub-sp35-c168` (3P:5D, 168 lanes) was stopped by the 120-minute limit and left no export.

- **Three new best points above p90 200**: 27,305 at 202.5, 26,406 at 212.0 and 25,556 at 221.0 replace 25,437 at
  201.1 and 22,383 at 222.6. The gap to `devjain-tp-best` above p90 200 is now -14% (was -20% to -24%), and in
  chip-seconds per request P/D is 3% to 6% better at p90 212 to 221.
- Cap 12 at 2P:3D is confirmed by three runs (29,209 / 29,108 / 28,723 at p90 177.4 / 176.9 / 177.5).
- The engine metrics sampler changes nothing: the third run of 2P:3D at cap 16 gives 29,919 at 157.2 against
  29,581 and 30,026 before it.
- Predictions that failed: cap 8 at 2P:3D costs 12% of throughput, not "at most 5%" (three cap-8 decodes deliver
  1.38 requests per s each and bound the system); 128 lanes under cap 12 did not raise throughput (4.40 requests
  per s against 4.52 to 4.61) and landed on a worse token mix (117K per request).
- Device time of `ub-sp23-c112r8` per request: decode chips 2.69 busy + 0.21 idle (92.5% to 93.4% busy, 5.3 to 6.7
  running); prefill chips 1.24 busy + 0.69 idle (63.6% to 64.8% busy, queue empty at 47% to 50% of batch
  formations, 5,400 new tokens per request).
- Aggregated control with the `devjain-tp-best` profile at 22 lanes (`j-c9532c8c-1efa-4a90-877e`, last 40 minutes
  while still running): device 97.1% busy; decode steps 53.0% of the time at 2.6 requests running (batch-line
  mean), prefill steps 25.0%, small programs 17.3%, draft 1.5%; requests wait in the prefill queue (9.7 on average
  at batch formation). With `devjain-tp-best`'s 0.765 requests per s that is 2.77 chip-seconds of decode steps,
  0.98 of small programs and draft, 1.31 of prefill and 0.15 idle per request (total 5.23).
  At 16 lanes (`j-7582e587-10f9-4e6c-b508`): 90.0% busy, decode steps 46.9%, prefill steps 20.3%, small programs
  21.2%.

P/D best line on the dashboard after these (sheet `alisachen-muse-tpu7x-pd-best-frontier`): 34,004 at 131.0;
30,026 at 156.1; 29,581 at 159.1; 29,209 at 177.4; 27,713 at 191.5; 27,305 at 202.5; 26,406 at 212.0; 25,556 at
221.0.

## 10. Small-cap and ratio results (gsc one-hour runs and nap 45-minute runs, 13:30 UTC)

### 10.1 P/D best line against `devjain-tp-best`

(Superseded by section 13, which has the line as of 15:30 UTC.)

| p90 | Layout, lanes, decode cap | Run | tok/s per chip | `devjain-tp-best` there | Gap | TTFT mean |
|---|---|---|---|---|---|---|
| 131.0 | 1P:1D, 48, 16 | `j-f3907970-07eb-436c-8add` | 34,004 | 39,570 | -14% | 4.0 s |
| 156.3 | 1P:1D, 48, 12 | `j-223fa1ca-8c2f-45f1-b636` | 32,990 | 36,790 | -10% | 5.6 s |
| 168.6 | 1P:1D, 48, 10 | `j-f346b473-ba4d-462e-a651` | 30,894 | 35,440 | -13% | 7.6 s |
| 174.2 | 1P:1D, 44, 10 | `j-26c775d1-5803-4bb2-bed1` | 30,745 | 34,830 | -12% | 4.9 s |
| 199.6 | 1P:1D, 44, 8 | `j-0e51bb96-bf5f-40d6-8254` | 28,616 | 32,050 | -11% | 7.3 s |
| 203.9 | 1P:1D, 40, 8 | `j-9154eee0-15e1-4c71-95b0` | 28,287 | 31,570 | -10% | 5.7 s |
| 214.0 | 2P:3D, 112, 8 | `ub-s23-c112r8b` (`j-8d3c3ad1-e15f-45a0-a63f`) | 26,452 | 30,470 | -13% | 10.5 s |
| 221.0 | 3P:5D, 144, 8 | `ub-sp35-c144r8` (`j-b843aa25-1f3a-41e3-9a04`) | 25,556 | 29,700 | -14% | 4.1 s |
| 222.9 | 1P:1D, 48, 6 | `j-2a91f55b-6bfd-430e-8a23` | 25,117 | 29,470 | -15% | 15.6 s |
| 251.2 | 3P:5D, 144, 6 | `ub-s35-c144r6` (`j-6643173c-741a-4daa-b122`) | 24,749 | 25,680 | -4% | 5.4 s |
| 287.2 | 1P:1D, 32, 4 | `j-53476ffc-748e-4cf7-8450` | 23,743 | 22,570 | **+5%** | 8.3 s |
| 297.4 | 1P:2D, 48, 3 | `j-6801fcfa-10c2-4da1-8eae` | 21,659 | 21,710 | 0% | 9.0 s |
| 303.2 | 2P:5D, 112, 4 | `ub-s25-c112r4` (`j-6ecd1b12-0a04-496f-b570`) | 20,777 | 21,230 | -2% | 7.9 s |
| 388.0 | 1P:1D, 22, 2, 8-token verify | `j-4014d08e-ed22-4748-9ad0` | 15,292 | beyond its last point (17,915 at 342.6) | | 10.7 s |
| 413.6 | 1P:1D, 16, 1, 8-token verify | `j-be2fde6f-b828-4448-9ff6` | 7,836 | beyond | | 18.7 s |

- Before today the P/D line ended at p90 223 and was 14% to 24% under the aggregated line. It now reaches p90 414,
  is level with or above the aggregated line from p90 250 to 303, and is 10% to 15% under it from 131 to 223.
- What moved it: a small fixed decode batch with the queue absorbed in TTFT; 32 to 48 lanes, where a request
  carries 150K to 169K tokens; several small-capped decodes per prefill above p90 250; 8-token verify above 350.

### 10.2 All results of these batches

1P:1D on gsc (one hour; lanes, cap: tok/s per chip at p90 / median; requests per s; TTFT mean; tokens per request):

| Lanes | cap 12 | cap 10 | cap 8 | cap 6 | cap 4 | cap 3 |
|---|---|---|---|---|---|---|
| 52 | 31,265 at 149.3 / 172.6; 1.770; 9.9 s; 141K | 28,759 at 163.8 / 187.8; 1.636; 12.5 s | 26,388 at 187.4 / 215.3; 1.487; 16.6 s | 23,529 at 219.4 / 250.6; 1.295; 22.2 s | 18,689 at 250.3 / 286.8; 1.032; 34.2 s | |
| 48 | 32,990 at 156.3 / 174.9; 1.706; 5.6 s; 155K | 30,894 at 168.6 / 188.7; 1.621; 7.6 s | 28,410 at 194.8 / 216.2; 1.500; 10.9 s | 25,117 at 222.9 / 250.9; 1.315; 15.6 s | | |
| 44 | | 30,745 at 174.2 / 193.4; 1.567; 4.9 s; 157K | 28,616 at 199.6 / 218.0; 1.478; 7.3 s | | | |
| 40 | | | 28,287 at 203.9 / 224.0; 1.394; 5.7 s; 162K | | 20,617 at 270.4 / 303.5; 1.097; 18.7 s; 150K | |
| 32 | | | | | 23,743 at 287.2 / 320.8; 1.116; 8.3 s; 170K | 18,626 at 284.9 / 324.6; 0.958; 16.1 s; 155K |

Also: 16 lanes cap 1: 5,749 at 319.2; 8-token verify 22 lanes cap 2: 15,292 at 388.0 / 440.3; 8-token verify
16 lanes cap 1: 7,836 at 413.6 / 476.3; 1P:2D, 48 lanes, cap 3: 21,659 at 297.4 (manual placement) and 19,977 at
294.9 (power_of_two decode choice).

Multi-engine on nap (45 minutes, prefill kept at 16 running):

| Run | Layout, lanes, cap | tok/s per chip | p90 / median | Requests per s | TTFT mean / p90 | Tokens per request | Errors |
|---|---|---|---|---|---|---|---|
| `ub-s23-c112r8b` | 2P:3D, 112, 8 | 26,452 | 214.0 / 233.1 | 4.136 | 10.5 / 21.2 s | 128K | 0 |
| `ub-s23-c128r8` | 2P:3D, 128, 8 | 24,964 | 211.7 / 232.5 | 4.259 | 14.1 / 31.4 s | 117K | 14 |
| `ub-s23-c144r8` | 2P:3D, 144, 8 | 22,481 | 209.0 / 234.8 | 3.887 | 26.3 / 55.9 s | 116K | 84 |
| `ub-s23-c112r6` | 2P:3D, 112, 6 | 24,457 | 245.0 / 265.4 | 3.878 | 14.2 / 27.2 s | 126K | 2 |
| `ub-s23-c128r6` | 2P:3D, 128, 6 | 22,804 | 241.7 / 262.6 | 3.933 | 19.1 / 34.9 s | 116K | 15 |
| `ub-s35-c144r6` | 3P:5D, 144, 6 | 24,749 | 251.2 / 283.1 | 6.204 | 5.4 / 12.5 s | 128K | 0 |
| `ub-s35-c176r8` | 3P:5D, 176, 8 | 25,743 | 214.8 / 258.6 | 6.083 | 10.6 / 27.3 s | 135K | 12 |
| `ub-s35-c208r8` | 3P:5D, 208, 8 | 19,613 | 212.9 / 272.5 | 4.895 | 31.5 / 79.9 s | 128K | 15 |
| `ub-s24-c96r4` | 2P:4D, 96, 4 | 20,279 | 294.9 / 338.2 | 3.917 | 9.5 / 21.8 s | 124K | 1 |
| `ub-s24-c112r4` | 2P:4D, 112, 4 | 19,660 | 281.3 / 312.2 | 3.782 | 15.0 / 29.3 s | 125K | 7 |
| `ub-s24-c128r6` | 2P:4D, 128, 6 | 23,668 | 250.2 / 283.4 | 4.635 | 10.7 / 25.0 s | 123K | 8 |
| `ub-s25-c112r4` | 2P:5D, 112, 4 | 20,777 | 303.2 / 354.8 | 4.604 | 7.9 / 19.1 s | 126K | 3 |

### 10.3 What the grid says

- **The cap sets the median, the saturated decode sets how far p90 falls below it.** Median speed is 7% to 14%
  under the step table's speed at the cap (cap 8: 215 to 224 against 227 to 232; cap 4: 287 to 321 against 333);
  p90 is another 9% to 13% lower. My predictions, made from the step table, were 15% to 25% too high in p90 and in
  throughput (decode capacity at cap 4 / 6 / 8 is 1.03 to 1.12 / 1.30 to 1.32 / 1.39 to 1.50 requests per s, not
  1.3 / 1.5 / 1.7).
- **Fewer lanes are better at the same cap**: at cap 8, 40 and 44 lanes beat 52 lanes on both axes (28,287 at 203.9
  and 28,616 at 199.6 against 26,388 at 187.4): shorter queue, fewer stalls, more tokens per request.
- **More lanes under a cap do not help a multi-engine layout**: 2P:3D at cap 8 falls from 26,452 (112 lanes) to
  24,964 (128) and 22,481 (144, 84 errors); 3P:5D at cap 8 collapses at 208 lanes (19,613, TTFT p90 80 s).
- **Above p90 250, decode-heavy layouts win**: 3P:5D at cap 6 (24,749 at 251.2, TTFT 5.4 s) beats 1P:1D at cap 4
  with 52 lanes (18,689 at 250.3); 2P:5D at cap 4 gives 20,777 at 303.2.
- **8-token verify extends the curve**: at 2 running requests it gives p90 388 (median 440).
- The sticky decode placement beat power_of_two in the one pair run (21,659 against 19,977 at 1P:2D cap 3).

### 10.4 Decode wait fixes: measured

1P:1D, 52 lanes, cap 16, one hour, same day and cluster, two runs a side:

| | tok/s per chip | p90 interactivity | Median interactivity | TTFT mean |
|---|---|---|---|---|
| Base tree `j-26c9f1ee-de95-49fe-8b3a`, `j-a1cf91f5-c124-4e58-a365` | 33,286 / 34,153 | 122.7 / 129.6 | 146.9 / 148.2 | 7.0 / 6.2 s |
| Fixes `j-1a137bc0-7855-4985-bf3b`, `j-465387d9-7da8-4691-9660` | 34,203 / 34,606 | 130.3 / 128.5 | 153.5 / 153.2 | 6.3 / 6.0 s |
| Gain (means) | +2.0% | +2.5% | +3.9% | -8% |

The median gain is outside the spread of the two controls; the p90 gain is inside it (controls differ by 5.6%).
The mechanism is confirmed by the fence counter on the branch: 1.4% to 2.6% of forwards are formed after the
previous one finished (39 to 78 of 2,500 to 3,000 per minute); before the fix every admitting step and one more
step per arrival were. Fast accuracy check: identical answers to the base tree in both rounds.

### 10.5 Aggregated controls (kept for the record; the target stays `devjain-tp-best`)

Interval 256 on image `muse-submission-dcc5fd2f60`, 4 chips, one hour:

| Lanes, running cap | Job | tok/s per chip | p90 / median | Requests | TTFT p90 |
|---|---|---|---|---|---|
| 16, 16 (adaptive interval on) | `j-7582e587-10f9-4e6c-b508` | 26,331 | 260.2 / 350.0 | 2,489 | 5.9 s |
| 22, 16 | `j-c9532c8c-1efa-4a90-877e` | 30,624 | 230.7 / 315.8 | 2,824 | 11.1 s |
| 26, 19 | `j-16eaecc1-49d4-4c71-b3a9` | 31,490 | 227.6 / 307.7 | 2,891 | 14.8 s |
| 26, 16 | `j-ef39cea5-2951-47af-8698` | 31,390 | 219.5 / 306.9 | 2,893 | 13.8 s |
| 32, 20 | `j-11668f00-8671-4634-b1e7` | 32,722 | 215.7 / 298.6 | 2,742 | 18.1 s |
| 32, 16 | `j-c4ada5fb-9357-4e7b-8f6d` | 33,225 | 215.5 / 300.0 | 2,783 | 15.9 s |
| 32, 12 | `j-8d47d829-033b-4091-a373` | 33,329 | 220.4 / 294.5 | 2,796 | 16.0 s |
| 32, 8 | `j-d97a042b-a84a-474c-8c0f` | 33,123 | 233.6 / 299.0 | 2,771 | 21.2 s |

- The 16- and 22-lane controls reproduce `devjain-tp-best` on today's image (26,331 at 260.2 against 25,462 at
  252.8; 30,624 at 230.7 against 29,601 at 221.9).
- **Caveat for anyone comparing later:** with interval 256 the aggregated engine at 32 lanes reaches 33,100 to
  33,300 at p90 216 to 234, which is 12% to 18% above the `devjain-tp-best` line there (its 32-lane point uses
  interval 64). `devjain-tp-best` is the agreed target, but it is not the aggregated ceiling between p90 215 and 235.

## 11. Correction: the P/D prefill does not compute more tokens than aggregated

Sections 3 to 6 first said that the P/D prefill computes 5,400 to 5,500 new tokens per request against 4,200 to
4,500 aggregated because the previous turn's output, generated on the decode, never reaches the prefill's cache.
That was an inference from comparing runs at different lane counts, and the per-engine metrics of the 1P:1D runs
contradict it:

| Run | Lanes | Prefill hit rate (device / host share of hits) | New tokens per request |
|---|---|---|---|
| Aggregated (interval 64) | 10 / 16 / 26 / 32 | 0.971 to 0.973 | 4,520 / 4,220 / 4,370 / 4,460 |
| P/D 1P:1D, cap 4 | 32 | 0.974 (81% / 16%) | 4,555 |
| P/D 1P:1D, cap 8 | 40 | 0.973 (76% / 21%) | 4,417 |
| P/D 1P:1D, cap 8 | 44 | 0.969 (69% / 28%) | 4,815 |
| P/D 1P:1D, cap 12 | 48 | 0.970 (64% / 33%) | 4,631 |
| P/D 1P:1D, cap 12 and cap 16 | 52 | 0.966 (53% to 56% / 40% to 43%) | 4,810 to 4,850 |
| P/D 1P:2D, cap 12 | 60 | 0.963 (53% / 44%) | 5,160 |
| P/D 2P:3D, cap 16 | 112 | 0.957 to 0.959 | 5,140 to 5,510 |
| P/D 3P:5D, cap 16 | 156 | 0.959 to 0.961 | 5,380 to 5,490 |
| P/D 4P:5D, cap 16 | 184 | 0.956 to 0.964 | 4,950 to 5,630 |

- At the same lane count (32) the two systems compute the same new tokens per request (4,555 against 4,460) at the
  same hit rate (0.974 against 0.973). There is no P/D penalty.
- The replay sends each turn's recorded prompt, so the assistant text in the history is the trace's, not what the
  engine generated. Neither system can reuse generated KV; both compute the previous turn as new tokens.
- New tokens per request rise with the lane count (4,400 to 4,600 at 32 to 48 lanes, 4,800 at 52, 5,100 to 5,600
  at 60 to 184), together with the share of hits that come back from host. Whether that is the trace mix at those
  lane counts or cache pressure is not separated here.
- What stands: prefill compute per request is equal on both sides, and the P/D loss is idle prefill time.
- Withdrawn: "the prefill recomputes the previous turn's output (+21% to +28% tokens)" and lever 3 of section 6.

## 12. Device time at the new best 1P:1D points: the prefill is half idle

Device launch log of chip 0 over the one-hour timed phase (`repro/gschour.sh`), per completed request:

| Run | Total chip-seconds | Decode chips: busy + idle | Prefill chips: busy + idle | Prefill busy share | Prefill queue empty at batch formation | Decode running (mean, median) |
|---|---|---|---|---|---|---|
| 48 lanes, cap 12 (32,990 at 156.3) `j-223fa1ca-8c2f-45f1-b636` | 4.69 | 2.16 + 0.19 | 1.28 + 1.07 | 54.5% | 75.8% | 9.5, 12 |
| 40 lanes, cap 8 (28,287 at 203.9) `j-9154eee0-15e1-4c71-95b0` | 5.74 | 2.72 + 0.15 | 1.23 + 1.64 | 42.9% | 87.0% | 6.6, 8 |
| 32 lanes, cap 4 (23,743 at 287.2) `j-53476ffc-748e-4cf7-8450` | 7.17 | 3.30 + 0.29 | 1.28 + 2.30 | 35.8% | 92.1% | 3.65, 4 |

- The decode is the bound by construction (92% to 95% busy, at its cap most of the time, 4 to 5 requests queued).
- Prefill compute per request is constant (1.23 to 1.28 chip-seconds); its idle time is 23% to 32% of everything the
  pair spends, the larger the smaller the cap.
- **Why the ratio cannot simply fix this at these points:** a second decode behind the same prefill needs about
  twice the lanes to stay full, and above 48 lanes the tokens per request fall (153K at 48 lanes, 136K at 56 to 60,
  126K to 130K at 64 to 144). 1P:2D with cap 12 at 60 lanes gave 27,305 at 202.5 against 28,287 at 203.9 for 1P:1D
  with cap 8 at 40 lanes: the gain from a busier prefill was paid back in the token mix.
- **So this is the case for letting the prefill decode** (the user's suggestion): it adds decode capacity at the
  same lane count on chips that are idle. Bound at 48 lanes: with no decode queue the lanes would cycle in about
  23.5 s instead of 28.1 s, about 2.0 requests per s instead of 1.71, about +19% tok/s per chip at the same token
  mix, if the prefill's idle half can decode 0.3 requests per s without slowing its own forwards. That would put
  the point near 39K at p90 about 156 to 170, against 36.8K to 35.3K for `devjain-tp-best`. Not built; the
  obstacles are the ones listed in the 11:40 log entry (hybrid scheduler loop, decode plan on the expert-parallel
  layout, 300 ms prefill forwards stalling local decodes).
- In flight to test the cheaper variants first: 1P:2D at 48 and 32 lanes with cap 4, 1P:3D at 48 lanes with cap 3
  (`j-c17e7531-25a3-4826-8770`, `j-d4c1d590-1382-41c8-9329`, `j-200c72a4-f8d6-465c-a923`).

## 13. Best line at 15:30 UTC: first points above the aggregated line

| p90 | Layout, lanes, decode cap | Run | tok/s per chip | `devjain-tp-best` there | Gap | TTFT mean |
|---|---|---|---|---|---|---|
| 131.0 | 1P:1D, 48, 16 | `j-f3907970-07eb-436c-8add` | 34,004 | 39,570 | -14% | 4.0 s |
| 156.3 | 1P:1D, 48, 12 | `j-223fa1ca-8c2f-45f1-b636` | 32,990 | 36,790 | -10% | 5.6 s |
| 168.6 | 1P:1D, 48, 10 | `j-f346b473-ba4d-462e-a651` | 30,894 | 35,440 | -13% | 7.6 s |
| 174.2 | 1P:1D, 44, 10 | `j-26c775d1-5803-4bb2-bed1` | 30,745 | 34,830 | -12% | 4.9 s |
| 200.0 | 1P:1D, 44, 8 | `j-4e44f715-57d0-4e08-b7cd` | 28,951 | 32,000 | -10% | 7.1 s |
| 203.9 | 1P:1D, 40, 8 | `j-9154eee0-15e1-4c71-95b0` | 28,287 | 31,570 | -10% | 5.7 s |
| 207.9 | 1P:1D, 32, 8 | `j-1798b7d9-0b5e-4139-8550` | 27,800 | 31,140 | -11% | 2.9 s |
| 211.3 | 4P:6D, 224, 8 (nap, 30-minute phase) | `ub-r46-c224r8` | 27,795 | 30,760 | -10% | 7.6 s |
| 236.4 | 1P:1D, 32, 6 | `j-2c61977c-6d03-445c-b35d` | 26,558 | 27,660 | -4% | 4.7 s |
| 298.0 | 1P:2D, 48, 4 | `j-c17e7531-25a3-4826-8770` | 25,061 | 21,660 | **+16%** (single run; two repeats in flight) | 5.6 s |
| 327.1 | 1P:2D, 32, 4 | `j-d4c1d590-1382-41c8-9329` | 20,158 | 19,220 | **+5%** | 1.9 s |
| 388.0 | 1P:1D, 22, 2, 8-token verify | `j-4014d08e-ed22-4748-9ad0` | 15,292 | beyond its last point (17,915 at 342.6) | | 10.7 s |
| 413.6 | 1P:1D, 16, 1, 8-token verify | `j-be2fde6f-b828-4448-9ff6` | 7,836 | beyond | | 18.7 s |

- The line is 10% to 14% under the aggregated line from p90 131 to 211, 4% under at 236, and above it from about
  p90 250 on. The largest gap is still the high-throughput end: 41,528 at 113.1 against our 29,901 at 113.6 (-28%).
- The full table of the runs behind it, what they show and the predictions of the wave now in flight are in
  `MAIN_PORT.md`, entry 15:26 UTC.

### Why the low-p90 half stays behind: requests per chip against tokens per request

tok/s per chip = requests per chip-second x tokens per request. At one p90 (about 210):

| Run | Requests per chip-second | Tokens per request | tok/s per chip |
|---|---|---|---|
| `devjain-tp-best` line there | about 0.19 | about 160K | 30,800 |
| 1P:1D, 32 lanes, cap 8 | 0.157 | 176K | 27,800 |
| 1P:1D, 44 lanes, cap 8 (p90 200) | 0.186 | 155K | 28,951 |
| 4P:6D, 224 lanes, cap 8 | 0.216 | 128K | 27,795 |

A pair of engines is lane-starved at the lane counts where requests are long (32 lanes supply 1.26 requests per s
to 8 chips), and a layout large enough to use every chip needs lane counts where requests are 20% to 27% shorter.
The aggregated engine on 4 chips is saturated by 22 to 32 lanes, in the long-request range. The 4P:6D layout
already serves 14% more requests per chip-second than the aggregated line at the same p90.

### Device time at the new best point (1P:2D, 48 lanes, cap 4, `j-c17e7531-25a3-4826-8770`)

| Engine | Device busy | Running (mean, median) | Queue (mean) |
|---|---|---|---|
| Prefill | 57.5% (9,199 new tokens per s; batch queue empty at 68.8% of formations) | | 1.2 |
| Decode 1 | 87.0% | 3.12, 4 | 1.6 |
| Decode 2 | 88.0% | 3.22, 4 | 2.0 |

Per completed request: 6.09 chip-seconds, of which decode 3.55 busy + 0.51 idle and prefill 1.17 busy + 0.86 idle.
Against 1P:1D at 32 lanes with cap 4 (7.17 chip-seconds: decode 3.30 + 0.29, prefill 1.28 + 2.30) the second
decode turns 1.4 chip-seconds of prefill idle per request into decode work, at the lane count where requests
carry 153K tokens. The decodes are not always full (running mean 3.1 to 3.2 of 4), which is why p90 holds at 298.

## 14. Inside the aggregated engine at a small cap (device log and batch lines, 32 lanes, interval 256; 20:55 UTC)

| | Cap 8 `j-d97a042b-a84a-474c-8c0f` | Cap 6 `j-76688717-9e5d-493d-b655` | Cap 4 `j-2b6f3a16-ce41-45fc-991c` | Cap 3, 8-token verify `j-9d089fc1-2579-4fbd-97cc` |
|---|---|---|---|---|
| tok/s per chip at p90 / p50 | 33,123 at 233.6 / 299.0 | 30,955 at 283.1 / 336.5 | 24,293 at 368.3 / 440.5 | 19,773 at 460.7 / 627.5 |
| Requests per s | 0.764 | 0.716 | 0.573 | 0.495 |
| Chip-seconds per request | 5.24 | 5.59 | 6.98 | 8.08 |
| Device busy | 95.9% | 95.5% | 95.3% | 93.7% |
| Requests decoding (mean / p50 / p90 / max) | 2.71 / 2 / 5 / 8 | 2.39 / 2 / 4 / 6 | 1.58 / 2 / 2 / 4 | 1.05 / 1 / 1 / 3 |
| Requests waiting when a prefill batch forms (mean, of 32 lanes) | 15.8 | 17.5 | 23.2 | 26.9 |
| Prefill batches per s; new tokens per batch | 0.43; 7,742 | 0.46; 6,874 | 0.57; 4,418 | 0.75; 2,924 |
| New tokens computed per s | 3,361 | 3,168 | 2,510 | 2,181 |
| TTFT mean / p90 | 24.0 / 21.2 s | 27.6 / 28.1 s | 43.2 / 58.4 s | 57.3 / 84.0 s |

- The device stays 94% to 96% busy at every cap: nothing idles, the engine just spends more chip time per request
  as fewer requests share a decode step (5.2 chip-seconds per request at cap 8, 8.1 at cap 3). That is the price
  of interactivity on this kernel, and it is the same price P/D pays (7.0 chip-seconds per request at p90 327).
- The cap starves the prefill batch as expected (7.7K tokens of its 8,192 at cap 8, 2.9K at cap 3): admission to
  prefill is gated by `running`, so the request rate falls from 0.76 to 0.50 per s and 23 to 27 of the 32 lanes
  wait. The token mix holds (160K to 173K per request), so tok/s per chip falls only with the request rate.
- At cap 3 with 8-token verify one request decodes at a time (mean 1.05) at 135 verify forwards per s of 6.2 ms
  each: that is the 627 tok/s median. The P/D decode at one running request steps every 7.8 to 8.5 ms.
- The device-log buckets of `repro/agghour.py` do not separate prefill from decode reliably at these caps (the
  program names change with the batch shape), so no prefill / decode split is given here.

## 15. Why the aggregated run is ahead: prefill and decode of two runs side by side (21:39 UTC)

The two runs with the closest interactivity: aggregated, 32 lanes, cap 6, interval 256
(`j-76688717-9e5d-493d-b655`: 30,955 tok/s per chip at p90 283.1, median 336.5, 4 chips) and P/D, one prefill and
two decodes capped at 4, 48 lanes (`j-c17e7531-25a3-4826-8770`: 25,061 at p90 298.0, median 347.0, 12 chips).
Device launch log of chip 0 of every engine, programs split by duration (`repro/aggsplit.py`: 40 ms and more is
a prefill forward, 2 to 40 ms a decode step, under 2 ms a small program), the scheduler's batch lines, and each
engine's own counters.

### Where each run's chip time goes, per completed request

| Chip-seconds per request | Aggregated | P/D | Difference |
|---|---|---|---|
| Prefill forwards | 1.12 | 1.18 | P/D +0.06 |
| Decode steps and small programs | 4.22 (3.75 + 0.47) | 3.58 | P/D -0.64 |
| Idle | 0.25 | 1.38 (prefill engine 0.87, decode engines 0.51) | P/D +1.13 |
| **Total** | **5.59** | **6.15** | P/D +0.56 (+10%) |
| Tokens per request | 172,981 | 154,030 (152,989 input) | aggregated +12% |
| tok/s per chip = tokens / chip-seconds | 30,955 | 25,061 | aggregated +23.5% |

### Prefill

| | Aggregated engine | P/D prefill engine |
|---|---|---|
| Device time per new token | 63.0 us (0.252 chip-ms) | 61.5 us (0.246 chip-ms) |
| New tokens per request | 4,425 | 4,690 |
| Cache hit rate | 97.44% | 96.96% |
| Forwards per s; duration p10 / p50 / p90 | 0.52; 180 / 386 / 584 ms | 1.95; 150 / 257 / 477 ms |
| New tokens per batch | 6,874 | 5,164 |
| New tokens per s | 3,168 | 9,219 |
| Share of the engine's hour | 20.0% | 56.7% busy, 42.4% idle |
| Requests waiting when a batch forms (mean) | 17.5 of 32 lanes | 1.2 (none in 69% of the batches) |
| Queue wait before prefill (mean) | 25.2 s | 0.7 s |

Prefill is the same work at the same cost in both runs. The difference is what the chips do between forwards: the
P/D prefill engine waits 42% of the hour, the aggregated engine decodes.

### Decode

| | Aggregated engine | P/D decode engines (each of two) |
|---|---|---|
| Share of the engine's hour in decode steps and small programs | 75.6% | 87% to 89% |
| Decode steps per s | 104 | 103 to 110 |
| Device time per step (verify forward + small programs) | 6.46 + 0.80 = 7.26 ms | 6.86 to 7.43 + 1.23 to 1.37 = 8.1 to 8.8 ms |
| Requests sharing a step (mean) | 2.33 | 3.1 to 3.2 |
| Device time per request per step | 3.12 ms | 2.6 to 2.7 ms |
| Step cycle with 1 / 2 / 3 / 4 requests decoding (median) | 5.38 / 6.49 / 8.35 / 9.91 ms | 7.10 / 7.63 / 8.35 / 9.27 ms |
| Time spent with 1 or 2 / 3 / 4 or more requests decoding | 56% / 25% / 19% | 30% / 14% / 55% |
| Interruptions | a prefill forward of 387 ms every 1.9 s (20% of the hour) | none |
| Per-request speed, median / p90 | 336.5 / 283.1 tok/s | 347.0 / 298.0 tok/s |

The P/D decode is the more efficient of the two per request (3.58 against 4.22 chip-seconds): more requests share
each step and nothing interrupts it. The aggregated engine holds the same per-request speed differently: fewer
requests per step, steps that are 15% to 24% shorter at one and two requests, and a fifth of the time lost to
prefill forwards.

### Why the aggregated run is ahead by 23.5%

Per request P/D spends 0.56 chip-seconds more (6.15 against 5.59, +10%) and its requests carry 12% fewer tokens;
1.100 x 1.123 = 1.235. The 0.56 is three things:

1. **Idle chips: P/D +1.13 chip-seconds per request.** P/D leaves 22% of its chip time idle (1.38 of 6.15); the
   aggregated engine 4.5% (0.25). The P/D prefill engine has work for 57% of the hour because two decodes capped
   at 4 take 1.95 requests per s and 48 lanes supply no more; the decode engines idle 11% to 13% because they are
   not always full (3.1 to 3.2 of 4). The aggregated engine never idles because 17 of its 32 lanes are always
   queued and one device takes whichever job is ready. With the aggregated run's idle time and nothing else
   changed, the P/D run would be at about 30.7K (+22.6%).
2. **Decode efficiency: P/D -0.64 chip-seconds per request.** This is P/D's advantage (3.58 against 4.22); it
   takes back about half of the idle loss.
3. **Prefill compute: equal** (P/D +0.06).

And separately, **tokens per request: +12% for aggregated.** 32 lanes carry 173K tokens per request, 48 lanes
154K. A 4-chip engine is full at 32 lanes; a 12-chip P/D layout needs 48.

What the aggregated run pays for its busy device is the queue that keeps it busy: mean TTFT 27.6 s against 5.6 s.

What this leaves for P/D: its engines are not slower. To use its idle time it would need either a third decode
behind the prefill (needs about 72 lanes, where requests carry 130K tokens: lower on the chart) or a queue as long
as the aggregated run's, which a capped decode cannot turn into throughput (more lanes at the same cap gave no more
requests per s in every run today).

## 16. Why a larger setup gets shorter requests (22:13 UTC)

From the per-request records of four one-hour runs (`repro/whyshort.py`) and the benchmark's own description of
its scheduler (AgentX document: lanes start part-way through a recorded session, and a lane whose session ends
recycles to the next session of a seeded order, starting at turn 0).

| Run | Requests | Mean prompt | Sessions already mid-way at the start: share of requests, mean prompt | Sessions started from turn 0 during the run: share, mean prompt |
|---|---|---|---|---|
| Aggregated, 32 lanes, cap 6 `j-76688717-9e5d-493d-b655` | 2,598 | 171.9K | 59%, 208.9K | 41%, 119.7K |
| P/D 1P:1D, 32 lanes, cap 6 `j-2c61977c-6d03-445c-b35d` | 4,369 | 174.6K | 39%, 236.3K | 61%, 134.6K |
| P/D 1P:2D, 48 lanes, cap 4 `j-c17e7531-25a3-4826-8770` | 7,070 | 153.0K | 35%, 251.9K | 65%, 100.2K |
| P/D 2P:6D, 96 lanes, cap 4 `j-e7eaf382-4332-41d3-a81d` | 15,458 | 138.8K | 41%, 193.9K | 59%, 99.8K |

Prompt length is extremely uneven between sessions. By position of the root session in the dataset, requests
average 45K to 130K tokens for positions under 128 and 200K to 760K for the few sessions beyond (one session
averages 757K to 761K tokens per request in every run). Splitting each run at that line:

| Run | Giant sessions (position 128 and up): sessions, requests, mean prompt, share of all tokens | Ordinary sessions: requests, mean prompt |
|---|---|---|
| Aggregated, 32 lanes | 7; 671 (26%); 336K; 50% | 1,927; 114.9K |
| P/D, 32 lanes | 8; 951 (22%); 325K; 41% | 3,418; 132.8K |
| P/D, 48 lanes | 9; 935 (13%); 442K; 38% | 6,135; 108.9K |
| P/D, 96 lanes | 23; 2,496 (16%); 326K; 38% | 12,962; 102.8K |

- The order in which sessions are handed out is fixed by the benchmark's seed, and several of the same giant
  sessions are in every run (the one averaging about 760K tokens per request, and two more beyond position 384,
  appear in all four with nearly the same request counts). **From 32 to 48 lanes the number of giant sessions and
  of their requests barely changes (8 sessions and 951 requests against 9 and 935), while the ordinary requests
  nearly double (3,418 to 6,135)**: the 16 extra lanes bring ordinary sessions. The giants fall from 22% to 13%
  of the requests and the mean from 175K to 153K.
- From 48 to 96 lanes more giant sessions do appear (23 against 9), but the ordinary ones still outnumber them and
  the mean keeps falling (139K). At several hundred lanes the mean settles near the dataset average: 143K to 145K
  in our 224- and 244-lane hours, 142K to 150K in the GPU vendors' 240- to 1,024-lane runs.
- It is therefore a small-sample effect of a fixed, very skewed session list, not something the serving system
  does: a 4-chip deployment that is full at 32 lanes has a fifth of its requests from giant sessions, a 12- or
  16-chip deployment that needs 48 to 72 lanes has an eighth.


## 17. The high-throughput end of P/D: what bounds it and what is being tried (2026-12-14, 20:30 to 21:00 UTC)

Where it stands: P/D 34,004 tok/s per chip at p90 131.0 (1P:1D, 48 lanes, cap 16, `j-f3907970-07eb-436c-8add`);
aggregated with a capped batch 42,140 at 129.9 and 43,247 at 120.4 (32 lanes). P/D is 19% to 21% behind.
Scripts: `repro/slowdec.py`, `repro/slowfit.py`, `repro/mixload.py`, `repro/pfsum.py`. Log: MAIN_PORT.md, 2026-12-14 20:3x to 20:5x.

**17.1 The pair in tokens per second.** The 8 chips deliver 272K input tok/s. The decode engine is the bound; the
prefill engine is 57% busy. Two aggregated engines on 8 chips deliver 346K.

**17.2 One prefill is worth about one cap-16 decode, so the ratio cannot fix it.** A prefill delivers 285K to 310K
tok/s at any lane count measured (48 lanes 1.99 req/s x 156K; 56 lanes 2.15 x 142K; 88 lanes 2.33 x 124K at 80%
busy), because the new tokens per prompt token rise with the lanes (3.0% at 48, 4.4% at 88). A layout with fewer
prefill chips per decode needs more than that from each prefill: 3P:4D 363K, 2P:3D 408K, 1P:2D 544K. Even a prefill
100% busy at the 88-lane mix gives 370K to 397K. Measured today on the keep-host branch: 2P:5D at 128 lanes makes
the same requests per chip as 1P:2D at 48 (0.168 against 0.166) with 15% fewer tokens per request.

**17.3 The decode is full a third of the time.** Requests decoding (first token to end) over the hour: 16 for 31%
of the time, 15 for 9%, 10 to 14 for 26%, 5 to 9 for 25%, fewer for 8%. The 48 lanes arrive in bursts; throughput
follows the mean (12.4 over requests), p90 interactivity follows the bursts (the slow decile decodes with 15.6
others and waited 8.7 s for its first token; the rest 12.1 and 3.5 s).

**17.4 A decode slot costs the same for any prompt.** Per-request inter-token time (ms) = 1.51 + 0.290 x requests
decoding + 0.054 x (context sum / 150K), R2 0.71. Output rate n / ITL(n): 1,877 tok/s at 8, 2,128 at 12, 2,281 at
16; weighted by the time shares above 1,995 (measured 1,970). Always full: +14%.

**17.5 So tok/s per chip here is requests per s times prompt size, and under a queue the large prompts lose.**
Every queue is first come first served. The 300K+ sessions are a fixed set (rate = 15.8 / (55.6 s + TTFT) fits
three runs); from 48 to 64 lanes on 1P:2D cap 5 their TTFT goes 6.1 -> 17.1 s and their requests 0.256 -> 0.208 per
s (-19%), while requests under 100K grow. That is why more lanes add requests per s (+8%) and no tok/s. Section 16
called the mix a property of the session list; under a queue the serving order changes it too.

**17.6 Levers at this end.**

| Lever | Status | Size |
|---|---|---|
| Keep the decode full (more lanes) and admit the longest prompt first (`schedule_policy=lpf`, branch `muse-main-lpf`) | unit tests pass; 1P:1D cap 16 at 56, 64, 80 lanes against first come first served in flight | predicted +7% to +12% at equal lanes; see the caution below |
| Decode wait fixes (branch `muse-main-decode-hostgap`) | measured, two runs a side at 52 lanes cap 16 | +2.0% throughput, +2.5% p90 |
| Decode keeps host copies (branch `muse-main-decode-keep-host`) | measured | +28% at 88 lanes on 1P:3D (a lossy regime below the line); +2.2% at 1P:2D 48 lanes (one run) |
| Decode cap above 16 | closed | cap 24 at 64 lanes: 32,384 at p90 82.2; the step grows as fast as the batch |
| Fewer prefill chips per decode | closed for now (17.2) | needs a prefill that delivers 360K+ tok/s |
| Let the prefill engine decode in its idle time | not built (section 12) | bound about +19% at 48 lanes |
| Raise what one prefill delivers at 80+ lanes (cache reach, copy chain) | keep-host was step one (1.80 -> 2.33 req/s at 88 lanes) | each +0.1 req/s per prefill is about +1.7% per chip at balance |

**Caution on `lpf`.** It does not make an engine faster. It moves the queue's wait from large prompts to small ones,
and the benchmark counts prompt tokens. A modest use (a queue of ten to twenty requests) restores the large
sessions' own request rate; with many more lanes the same policy would select a much heavier mix while small
requests wait a minute or more. That is a decision about how to run the benchmark, to be taken by the owner, and a
comparison with the aggregated engine or a GPU curve is only fair if they get the same ordering (the aggregated
engine has the same first-come queue; `lpm`, which the GLM AgentX P/D config already uses on its prefill, is the
stock policy closest to it).

## 18. Longest-prompt-first, the cap and ratio sweeps, and what bounds 1P:1D now (2026-12-15, 20:40 UTC)

All runs one hour on gsc, branch `muse-main-pd-best` 1cfe8e1b81, prefill SP+EP, `schedule_policy lpf` on both
engines. Run-by-run entries are in `MAIN_PORT.md`.

### 18.1 The 1P:1D line with longest-prompt-first

| Cap, lanes | Job | tok/s per chip | p90 | Against the best aggregated point (43,247 @ 120.4) |
|---|---|---|---|---|
| 16, 56 | `j-14520485-7d21-41c6-bd7f` | 37,668 | 138.0 | -12.9% |
| 14, 52 | `j-d38307c9-7ed2-4aff-9765` | 36,394 | 148.0 | |
| 12, 50 | `j-b817d02b-0509-4958-8d40` | 34,689 | 162.8 | |
| 10, 46 | `j-0db77e16-4610-468c-a71d` | 33,408 | 175.8 | |
| 8, 42 | `j-0e57013f-82c8-4989-b67e` | 30,109 | 204.8 | |
| 6, 36 | `j-77e8f743-0f88-4e83-a069` | 27,864 | 236.6 | |

### 18.2 What does not raise it (each with a written prediction that failed)

| Idea | Best result | Verdict |
|---|---|---|
| A larger decode cap (20, 24, 32) | 36,164 @ 100.0 (`j-ad3b5047-6d4f-4ea6-9926`, cap 24) | Lower throughput and lower p90 than cap 16. Closed. |
| A second prefill, 2P:1D | 26,382 @ 94.8 (`j-5aaf0c71-c916-45c4-81a6`) | One decode carries at most about 33K per chip on 12 chips. Closed. |
| More decode per prefill (2P:3D, 3P:4D, 3P:5D, 4P:5D) | 31,192 @ 154.3 (`j-f0d3263d-54bc-4606-b270`) | 17% to 26% below 1P:1D, hundreds of errors. Closed. |

### 18.3 Why: the prefill delivers about 290K to 300K prompt tok/s per 4 chips, whatever is behind it

| Run | Decode at cap | Decode waiting on the prefill | Prefill busy while the decode waits | Prompt tok/s then |
|---|---|---|---|---|
| Cap 16 (`j-15c2af18-8ab0-443a-b071`) | 70.5% | 10.7% | n/a | n/a |
| Cap 24 (`j-ad3b5047-6d4f-4ea6-9926`) | 43.0% | 43.8% | 79.7% | 302K |
| Cap 32 (`j-9ff5c3bb-cd95-4ebb-899c`) | 21.7% | 66.9% | 82.0% | 285K |
| 2P:3D cap 16 (`j-f0d3263d-54bc-4606-b270`) | 12% to 18% | 26% to 58% | 69% | about 290K |

- At cap 16 the two engines are close to balanced: the decode is the limit 70% of the hour and the prefill idles
  43% of it. First measured split of that idle (20 minutes of `j-b908b598-b4f1-41e2-8121`, `repro/spanov.py`):
  89.8% with no request in the prefill's queue, 10.2% with a request waiting (6.3% batch formation, 3.4%
  eviction). A full-hour confirmation is running.
- Above cap 16 the prefill is the limit. 285K at 82% busy extrapolates to about 348K per 4 chips at 100%, which is
  43.5K per chip on 8 chips: the 1P:1D ceiling equals the best aggregated point, and only with zero prefill idle.

### 18.4 What is left that could close the gap to aggregated (43,247 @ 120.4)

| Lever | Size | State |
|---|---|---|
| Remove prefill idle while a request waits (above cap 16) | up to about +10% at cap 24, if the decode then holds its cap | Being measured (`spn24lpf`): which scheduler step holds the device |
| A faster prefill forward (405 to 414 ms each) | each 10% is about +10% at the prefill-bound end | Not started; the aggregated engine's prefill uses the same kernels, so this is shared work |
| A faster decode step at cap 16 to 24 (output 2,300 to 2,500 tok/s at cap) | moves the balance point to a higher cap with the same p90 | Not started |
| Requests that fail ("No responses with actual content") | 85 to 120 per hour at 1P:1D; hundreds in larger layouts | Not traced yet |

The honest reading today: 1P:1D P/D is 12.9% under the best aggregated point at a higher p90 (138 against 120),
and no layout or cap change closes that. The remaining gain is inside the prefill engine.

## 19. Draft kernels landed; what bounds P/D now; GB300 by role (2026-12-17, 08:55 UTC)

Run-by-run entries are in `MAIN_PORT.md` (2026-12-16 21:10 UTC onward). nap ubench runs are 45 minutes; gsc
runs one hour; nap reads 0% to 7% under gsc at the same setting, and nap run-to-run spread at cap 16 is about
+-3.5%.

### 19.1 What landed: the fused DFlash2 draft kernels on the P/D decode

Merged from upstream PR 2944 into our P/D branch (local branch `muse-main-pd-dflash2`, merge 1010e1ef61) and made
the default of the P/D decode profile at 4-token verify (6ad969169a). Accuracy: 128K and 256K two-round checks at
or above the control level; replay error counts unchanged.

| Same-wave nap pair | Throughput | p90 | Median |
|---|---|---|---|
| Merge alone, cap 8 (`df8off` against `g8ctl`) | -0.2% | +0.6% | -0.4% |
| Kernels, cap 8 (`df8on` against `df8off`) | +3.3% | +5.2% | +6.3% |
| Kernels, cap 16 (`df16on` against `mt12c16b`) | not established (-1% to +8% over two pairs) | +3.7% | +5.2% |

Best 1P:1D line now (kernels on, lpf; each point against the earlier gsc lpf point at its cap):

| Cap, lanes | Run | tok/s per chip | p90 | Earlier point | p90 gain |
|---|---|---|---|---|---|
| 6, 36 | `df6on` | 27,338 | 257.0 | 27,864 @ 236.6 | +8.6% |
| 8, 42 | `df8on` | 30,358 | 220.3 | 30,109 @ 204.8 | +7.6% |
| 10, 46 | `df10on` | 33,671 | 186.0 | 33,408 @ 175.8 | +5.8% |
| 12, 50 | `df12on` | 35,571 | 171.6 | 34,689 @ 162.8 | +5.4% |
| 14, 56 | `t56c14` | 36,337 | 154.6 | 36,394 @ 148.0 | +4.5% |
| 16, 56 | `df16on` (top of seven runs spanning 35.4K to 37.9K) | 37,890 | 146.5 | 37,668 @ 138.0 | +6.2% |

### 19.2 Closed since section 18 (each with a failed prediction or a fired falsifier)

| Idea | Result |
|---|---|
| Decode transfer limit 12 to 24 at cap 24 | +0.9%: the queue moves from the decode's gate to the prefill |
| Transfer limit 20 at cap 16 | +3.3% once, -5% with the kernels: inside the spread |
| Host-side guard switches on the decode | +0.3% / +0.2% |
| More lanes at cap 16 (60, 64) | no throughput; TTFT doubles |
| Larger prefill batch (24 running) | -0.3% |

### 19.3 What bounds P/D at the throughput end: the prefill's KV does not fit its device

`df16on`, prefill, 45 minutes: device KV pool 5.03M tokens against a working set of about 8.4M (56 lanes at about
150K tokens); 59.5% of cached prompt tokens served from the device and 40.5% from host; 222M tokens evicted
(the pool turns over every minute); 31 of 61 scheduler seconds in eviction and load-back. Eviction is slow
because 91% of evicted tokens are copied to host inside the eviction, and each copy waits for the device.
The eviction order is not the lever: the device share equals the capacity ratio. The decode-DRAM tier carries
little (recalls are 18% of host-served tokens; pushes already skip the prefix the decode holds).

Device memory per prefill rank: 94.7 GB, of which weights 64.6 GB (68%), draft 1.8 GB, KV about 24 GB, slack
3.7 GB. The weights are the whole model spread over the engine, so an 8-chip prefill would have about 5.6x the KV
capacity of a 4-chip one.

### 19.4 GB300 disaggregated against our P/D, by role (InferenceX API, 2026-12-17)

At p90 about 126 to 146: GB300 72,584 per GPU on 8 prefill + 12 decode GPUs against 37,890 per chip on 4 + 4.
Accelerator-seconds per request 2.00 against 4.01: prefill 0.80 against 2.00 (2.5x), decode 1.20 against 2.00
(1.67x). Their prefill is about as busy as ours (about three quarters); the gap is work per busy second. GPU
cache hit 96% against our 59.5% device share; TTFT 1.5 s against 7.0 s. Per dollar ($2.31 and $1.03 per hour)
TPU7x P/D is 11% cheaper per request; VR200 (184,472 per GPU at p90 124.8, $3.61) is ahead of both.

### 19.5 What is left, in order

| Lever | Expected | State |
|---|---|---|
| One 8-chip prefill for two 4-chip decodes (KV fits the device) | 42K to 45K per chip at cap 16 if the reloads go | being sized: needs a two-host engine launch, the prefill kernel at 16 ranks, a 16-to-8 KV re-shard |
| Copy evicted KV to host ahead of eviction (so making room does not wait) | part of the 19 s a minute | closed by earlier runs: `write_through` removes the wait but recomputes 29% more tokens and lost 16% (`j-69f489c8-719a-4273-b18e`); a 262,144-token copy-ahead window lost too. The volume has to fall, which is the first row |
| Draft kernels above 16 requests and at 8-token verify | decode step at caps 1 to 3 and above 16 | kernel limit of 64 draft rows; not started |
| Suffix-only P to D transfer | decode memory and copy time (4.96 GB per request today) | not re-measured on the current path |
| Aggregated engine at the low-interactivity end | 43,247 @ 120.4 today | already ahead there; P/D's place is p90 above about 150 |

## 20. More prefill KV and prefix routing: both land, neither lifts throughput (2026-12-17, 18:41 UTC)

### 20.1 Freeing the weights the megakernel replaced (`muse-main-pd-dflash2` 06d43e0513)

The EP megakernel keeps its own packed weights, so the original dense weights (4.60 GiB), the native rope tables
(0.25 GiB) and the decode-only `w_wo` (0.48 GiB) were dead on the prefill. Freeing them grows the prefill
full-attention KV pool from 5,031,424 to 6,179,584 tokens (+22.8%); the 128K two-round accuracy check is identical
item for item.

| Cap, lanes | Pool 5.03M | Pool 6.18M | Device share of cached tokens (after) |
|---|---|---|---|
| 12, 50 | 34.9K to 35.6K @ 171 | 35,354 @ 169.4 | |
| 16, 56 | 35.4K to 37.9K, mean 36.2K @ 145 | 37,122 @ 144.1 | 73.4% (was 59.5%) |
| 20, 64 | 35,006 @ 111.8 | 35,617 @ 112.3 | |
| 24, 64 | 34.9K to 36.2K @ 100 to 103 | 36,141 @ 99.8 | 64.2% |
| 32, 80 | 33.3K to 33.6K @ 86 to 88 | 34,151 @ 89.1 | 55.9% |

Every point is 0% to +2.5% against its reference, inside the 3.5% run-to-run spread. Two predictions failed
(38.5K or more at cap 16; 37.5K or more at cap 24).

Why, from the time split (`repro/pfidle.py`):

| | cap 16, 56 lanes | cap 24, 64 lanes | cap 32, 80 lanes |
|---|---|---|---|
| Decode at its cap | 54.4% | 54.3% | 17.6% |
| Decode starved, prefill behind | 12.2% | 26.0% | 70.9% |
| Prefill device busy | 73.5% | 75.6% | 80.6% |
| Prefill scheduler in eviction, s per minute | | 13.6 (12.8 waiting on copies) | 18.7 (17.8) |
| Cached tokens from host | 26.6% | 35.8% | 44.1% |

- At cap 16 the decode is the bound more than half the time, so prefill time freed by fewer reloads is not asked
  for.
- At caps 24 and 32 the prefill is the bound, but those settings run 64 to 80 lanes, a working set of about 9.6M to
  12M tokens against the 6.18M pool. Eviction is back to 14 to 19 s a minute, nearly all of it waiting for the
  device-to-host copy, and the device is idle for about the same time.
- Consequence for section 19.5: the 8-chip prefill was expected to give 42K to 45K at cap 16 "if the reloads go".
  A third fewer reloads gave nothing at cap 16, so that estimate does not stand there. An 8-chip prefill could only
  pay at caps 24 and above, where the prefill is the bound.

### 20.2 Routing by prefix with 4-hour session affinity at 2P:2D (the GB300 recipe)

Router: a session returns to the prefill that holds its prefix; new sessions go by shared prefix, with a balance
knob (`STICKY_PREFIX_BALANCE_SLACK`). Four 2P:2D runs: least-loaded 33,536; prefix placement with slack 1, 4 and 8:
33,896, 34,275 and 33,689. No order beyond the spread. 2P:2D now costs 5% to 7% per chip against 1P:1D (was 16% to
24%).

### 20.3 Where this leaves the gap

Best P/D stays about 36K to 38K per chip at p90 about 145; aggregated is 43,247 at p90 120.4. Trading
interactivity for throughput stops at cap 16: throughput falls at caps 24 and 32 while p90 keeps dropping. Open
tests: caps 20 to 24 with 48 to 56 lanes (working set nearer the pool); the 8-chip prefill for caps 24 and above.

### 20.4 Correction: suffix-only transfer already exists (2026-12-17, 22:35 UTC)

Sections 19 and 19.5 said each request ships its whole context from prefill to decode (4.96 GB). That was read
from a counter that counts pages from token 0 whether or not they move. The decode keeps a radix cache and pulls
only the pages after its cached prefix (cap 24, 56 lanes: 529M cached tokens served from its device and 212M
from its host tier in the timed phase). "Suffix-only P to D transfer" is not an open lever, and the transfer is
not the ceiling.

What bounds the prefill instead: one forward of at most 8,192 new tokens costs about 310 to 400 ms whatever it
holds (1 to 4 sequences), and forwards run about 42% full on average (11K new tokens per s against about 26K).
Being tested: a 16,384-token chunk, which should cut the fixed part per token and let more sequences share a
forward.

## 21. Roofline of the SP+EP prefill forward, and what it is worth (2026-12-18)

Question: how far is the prefill program (`prefill/spep`: sequence-parallel attention, whole experts per device)
from what 4 chips (8 devices) can do, and how much of that can be had.

### 21.1 Inputs

- Geometry (`test_muse_megakernel_numerics.py`, journal entry 36): 62 layers, hidden 8,192, 128 query heads, 16 KV
  heads of 64, 256 experts, top-8, expert 4,096 x 8,192 + 4,096 x 4,096, window 2,048. Global-attention layers: 2
  of the 8 in the microbench, taken as 15.5 of 62 (assumed proportional; not read from the config).
- Work per new token: 88.4 GFLOP (experts 49.9, q/k/v/gate projection 18.7, output projection 8.3, pooler 8.3,
  window attention 3.1). Global attention adds 32.8 kFLOP per new token per token of context per global layer.
- Hardware figures (derived on 2026-12-02 from the megakernel README, not from a specification): MXU peak about
  2.36 PFLOP/s per device at fp8 and half that at bf16; HBM 3.5 TB/s per device.
- Expert weights: 6.4 GB per layer at fp4, 397 GB over 62 layers. From 4,096 rows up every expert is hit, so one
  forward reads all of them: 14.2 ms on 8 devices whatever the batch.

### 21.2 Floor against measured, one forward on 8 devices

| Rows, context | Floor at fp8 / bf16 rate | Microbench (8 layers x 62/8) | Serving (`fw24c56`, 1 sequence) | Serving over floor |
|---|---|---|---|---|
| 4,096, 0 | 19 / 38 ms | 111 ms | about 135 ms | 7.0x / 3.5x |
| 4,096, 130K | 34 / 67 ms | 195 ms | about 210 ms | 6.3x / 3.1x |
| 8,192, 0 | 38 / 77 ms | 185 ms | about 223 ms | 5.8x / 2.9x |
| 8,192, 130K | 67 / 134 ms | 352 ms | about 379 ms | 5.7x / 2.8x |

- Context slope per 1K: floor 0.11 / 0.22 ms (4,096 rows) and 0.22 / 0.44 ms (8,192 rows); microbench 0.65 and
  1.29 ms; serving 0.58 and about 1.2 ms.
- As a rate at 130K of context: floor 122K new tokens per second at fp8 (61K at bf16), serving 21.6K: 18% (35%)
  of the floor. The forward is compute-bound; the weight read (14.2 ms) binds only below about 3,000 rows.
- Serving is 20% to 22% above the microbench at context 0 (223 against 185 ms, 135 against 111 ms).
- Correction: the "0.4 ms per 1K of context" for the 8,192 program in `MAIN_PORT.md` (03:45 UTC entry) is wrong.
  `#cached-token` is 0 on continuation chunks of a long prompt although their real context is the chunks before,
  and it sums over the sequences of a batch. Single-sequence batches with a non-zero count give about 1.2 ms per
  1K, in line with the microbench.

### 21.3 Where the distance is (region trace `j-8299199b-40da-4260-8b16`, 4,096 rows, 8 layers, context 0: 13.70 ms)

| Part | Measured | Floor (fp8 / bf16, or HBM) | Over floor | Bound named by the trace |
|---|---|---|---|---|
| Expert kernels | 5.37 ms | 1.40 / 2.79 compute, 1.83 weight read | 1.9x to 2.9x | 0.85 ms is waiting for first input tiles |
| q/k/v/gate projection + all-gather | 2.71 | with output projection 0.99 / 1.98 | 1.8x to 3.5x | 1.56 ms of it is the gather over ICI |
| Output projection all-to-all | 0.80 | (above) | | ICI |
| EP glue (routing, pack, unpack) | 1.9 | 0 if fused | | pieces of 0.1 to 0.4 ms |
| Window attention | 0.70 | 0.09 / 0.17 | 4x to 8x | |
| Rest | about 2.0 | | | |
| Global attention at 172K (2 layers) | 14.35 | 2.45 / 4.89 | 2.9x to 5.9x | elements through the vector unit, not FLOPs or HBM |

### 21.4 How much can be had

| Step | Size | Status |
|---|---|---|
| Fuse the EP glue | up to 1.9 of 13.70 ms at context 0 | modelled, not built |
| Remove expert cold starts | up to 0.85 ms | modelled |
| Exchange per-head slices in the projection instead of gathering x | 0.7 to 1.1 ms, about 8 GB more weights per device | modelled |
| fp8 PV in the global attention | PV 11.4 -> 3.9 ms of a 33.8 ms slope (-22% of attention) | needs the compiler to emit narrow results; kernel code alone loses 30 ms converting |
| Attention tile and block parameters | 0 | eight variants measured, none wins |
| Serving overhead over the microbench | up to 20% | not broken down |

- Identified total: 25% to 28% of the forward at context 0, about 25% at 130K if the compiler-side attention
  change lands (about 15% without it). That is a 1.2x to 1.33x faster forward against a paper headroom of 2.8x
  (bf16 rate) to 5.7x (fp8 rate). The rest of the headroom has no identified mechanism.

### 21.5 What a faster forward is worth at the system level

- At 1P:1D it is worth little today. Three measurements: the 16,384 chunk cut the forward's share of the device
  from 71% to 60% with no change in throughput; the prefill's device is idle 29% to 40%; and a second whole
  prefill (2P:1D, `r21c24`) raised total output by 9%. A forward 1.33x faster is bounded by that 9% and is
  probably 2% to 4%.
- It pays only if it changes the layout: one prefill feeding two decodes (12 chips) needs about twice today's
  prefill capacity, forward and cache traffic together. 2 x 289K tok/s on 12 chips would be 48K per chip, above
  the aggregated 43.2K. The identified 1.33x does not reach 2x, and the cache traffic (working set against pool)
  doubles with the second decode's sessions; it is the binding part there, not the kernel.
- A 2-chip prefill is not possible: the weights alone are about 400 GB against 388 GB of HBM on 4 devices.

## 22. Where 1P:1D stands after the 2026-12-18 runs (written 08:31 UTC)

Best P/D point: 37,122 tok/s per chip at p90 144.1 (`fw16c`). Aggregated best: 43,247 at 120.4. Gap: 14% in
throughput at a worse interactivity for the aggregated side's cap; P/D does not reach parity.

### 22.1 The layout is balanced

Across caps 16 to 24 and 56 to 64 lanes the system serves 1.94 to 2.03 requests per second and 2,065 to 2,111 output
tok/s. At cap 16 the decode limits (stepping 98.7% of the time, 76% at cap with 72 lanes, output unchanged); at
cap 24 the prefill limits (decode at cap 61% or less). Both engines saturate near the same request rate.

### 22.2 Closed by measurement on 2026-12-17/18

| Lever | Result |
|---|---|
| Lanes 72 and 80 at cap 16 | 36,931 and 36,066 against 37,122; TTFT x3; timed-phase errors |
| 16,384-token prefill chunk | +0.8% over control (forward cost follows compiled size) |
| Larger prefill KV pool (+22.8%) | within spread |
| 2P:1D on 12 chips | 26,368 per chip (total +9% for +50% chips) |
| 2P:2D with prefix-aware placement | 33.5K to 34.3K per chip, 5% to 7% under 1P:1D |
| Transfer limit, eviction timing, sequence packing | within spread or re-closed |

### 22.3 What can still move it

| Item | Size | State |
|---|---|---|
| Prefill forward: glue fusion, expert cold starts, per-head exchange, fp8 second stage (section 21) | 1.2x to 1.33x faster forward; a few percent of throughput at 1P:1D | modelled, not built |
| Decode step: 5.5 ms fixed + 0.87 ms per row, 90% of it the verify forward | each 10% off the step is at most 10% more decode output at cap 16, less once the prefill limits | per-row part not broken down |
| 1P:2D (about 48K per chip if the prefill could feed two decodes) | needs about 2x prefill capacity including cache traffic | out of reach of the identified steps |

No scheduling or layout setting is left that closes the gap; the remaining items are engine changes.

Section 23 splits this gap: at cap 16 the request rate per chip already equals the aggregated engine's; the
rest is prompt size at 32 lanes against 56.

## 23. The gap at equal interactivity, split into request rate and prompt size (2026-12-19, 05:25 UTC)

No new runs (cluster credentials expired); this re-reads the summaries of the runs already made
(`repro/mixsplit.py`). tok/s per chip = requests per chip-second x tokens per request. The aggregated line is the
capped engine at 32 lanes on 4 chips (gsc, one hour), interpolated linearly in p90 between its measured runs; the
P/D runs are 1P:1D on 8 chips with the draft kernels on (nap, 2,700 s).

| P/D run | Cap, lanes | p90 | tok/s per chip, P/D / aggregated | Gap | Requests per chip-second, P/D / aggregated | Gap | Tokens per request, P/D / aggregated | Gap |
|---|---|---|---|---|---|---|---|---|
| `fw24c56` | 24, 56 | 102.8 | 35,751 / 43,598 | -18.0% | 0.2526 / 0.2666 | -5.2% | 141.5K / 163.5K | -13.5% |
| `fw20c56` | 20, 56 | 115.2 | 35,838 / 43,351 | -17.3% | 0.2437 / 0.2632 | -7.4% | 147.0K / 164.7K | -10.7% |
| `fw16c` | 16, 56 | 144.1 | 37,122 / 41,134 | -9.8% | 0.2451 / 0.2487 | -1.4% | 151.4K / 165.4K | -8.4% |
| `df16on` | 16, 56 | 146.5 | 37,890 / 40,964 | -7.5% | 0.2495 / 0.2476 | +0.8% | 151.9K / 165.4K | -8.2% |
| `fw12c` | 12, 50 | 169.4 | 35,354 / 39,281 | -10.0% | 0.2265 / 0.2368 | -4.3% | 156.1K / 165.9K | -5.9% |
| `df12on` | 12, 50 | 171.6 | 35,571 / 39,070 | -9.0% | 0.2284 / 0.2352 | -2.9% | 155.8K / 166.1K | -6.2% |
| `df10on` | 10, 46 | 186.0 | 33,671 / 37,688 | -10.7% | 0.2091 / 0.2249 | -7.0% | 161.0K / 167.5K | -3.9% |
| `df8on` | 8, 42 | 220.3 | 30,358 / 34,398 | -11.7% | 0.1981 / 0.2005 | -1.2% | 153.2K / 171.6K | -10.7% |
| `df6on` | 6, 36 | 257.0 | 27,338 / 31,954 | -14.4% | 0.1711 / 0.1855 | -7.8% | 159.8K / 172.3K | -7.3% |

Median gap: tok/s per chip -10.7%, requests per chip-second -4.3%, tokens per request -8.2%.

### 23.1 What it shows

- **At its best point (cap 16, p90 144 to 147) P/D serves as many requests per chip-second as the aggregated
  engine: -1.4% and +0.8%**, inside the 3.5% run-to-run spread, at a similar TTFT (mean 7.0 to 7.5 s against 7.9
  to 13.3 s for the two aggregated runs on either side). The 7.5% to 9.8% it is behind in tok/s per chip there is
  prompt size: 151K tokens per request against 165K.
- Over the whole curve the engines account for 1% to 8% (median 4%); the prompt mix for 4% to 14% (median 8%).
- The gap in request rate is largest where one P/D engine is the limit: caps 20 and 24 (the prefill, -5% to -7%)
  and caps 6 and 10 (-7% to -8%).

### 23.2 Why the prompts differ: the lane count, not the engine

- Measured at equal lanes (section 16): at 32 lanes P/D carried 174.6K tokens per request and aggregated 171.9K.
  The aggregated engine at 16 lanes carried 146K to 151K. The mix follows the lane count. (The mechanism given
  here on 2026-12-19 05:25, "a handful of very long sessions early in the order", was incomplete; section 24.2
  has the measured one: each lane starts on a conversation that is already long, every later conversation starts
  from its first turn, and later conversations are shorter.)
- A 4-chip engine is full at 32 lanes, where requests are longest. An 8-chip pair needs 50 to 56. Any 8-chip
  deployment shares the same few long sessions over twice the chips.
- Within P/D the mix also moves with the queue under longest-prompt-first: 141.5K, 147.0K and 151.4K at caps 24,
  20 and 16 on the same 56 lanes.

### 23.3 What follows (inferred, not measured)

- Two aggregated engines on 8 chips would need about 64 lanes and would draw the 56-to-64-lane mix (142K to 152K
  per request). At their measured 0.249 to 0.262 requests per chip-second that is about 35.4K to 39.8K tok/s per
  chip at p90 120 to 145, against P/D's 37.1K to 37.9K at p90 144 to 147. At equal deployment size the two modes
  would be level at this end.
- The scored number still favours the 4-chip aggregated deployment: 43,247 at p90 120.4 stands as measured.
- Against VR200 the same caution applies in the other direction: its runs carry 139K to 150K tokens per request
  (240 lanes and more), so the 4-chip aggregated TPU points (165K to 174K) are flattered by 10% to 20% in tok/s
  and the P/D points (151K) by a few percent. Requests per accelerator-second is the fair column (README 9).
- Confirmation run to make when access is back: two aggregated engines (12, 4, 64) behind session-affine routing,
  8 chips, 64 lanes, one client. Prediction: 36.5K to 39.5K tok/s per chip at p90 125 to 140 with 145K to 152K
  tokens per request. Falsifier: 41K or more per chip, or 160K or more tokens per request (the long prompts would
  then belong to the aggregated engine, not to the lane count).

### 23.4 Against the designated aggregated target (the four `devjain-tp-best` jobs), measured point against measured point

| Target job (lanes) | Target: tok/s per chip at p90; requests per chip-second; tokens per request | Nearest P/D run | P/D | tok/s gap | Request-rate gap |
|---|---|---|---|---|---|
| `j-c4ff0378-70df-4de9-9a9c` (32) | 41,528 at 113.1; 0.2525; 164.5K | `fw20c56` (cap 20, 56 lanes) | 35,838 at 115.2; 0.2437; 147.0K | -13.7% | -3.5% |
| `j-70831c76-1413-4fe6-9bb7` (22) | 29,601 at 221.9; 0.1913; 154.8K | `df8on` (cap 8, 42 lanes) | 30,358 at 220.3; 0.1981; 153.2K | +2.6% | +3.6% |
| `j-a9854b16-951f-4748-8d6c` (16) | 25,462 at 252.8; 0.1693; 150.4K | `df6on` (cap 6, 36 lanes) | 27,338 at 257.0; 0.1711; 159.8K | +7.4% | +1.1% |

- With the draft kernels on, P/D is ahead of the target's own points at p90 222 and 253 (TTFT mean 6.0 and 5.5 s
  against 10.0 and 5.4 s) and 13.7% behind at p90 113, where 3.5 points are request rate and the rest prompt
  size.
- The target has no measured point between p90 113 and 222. P/D's points there (37.1K to 37.9K at 144 to 147,
  35.4K to 35.6K at 169 to 172, 33.7K at 186) lie on the straight line between the two target points (-2.6% to
  +1.3%), but that line understates the aggregated engine: my capped aggregated runs at 32 lanes measured 42,140
  at 129.9 and 39,511 at 167.0 (the table at the top of this section is against those).

## 24. Per-request records: what sets the prompt mix, where a lane's time goes, and the decode step against its floor (2026-12-19, 05:44 UTC)

No new runs (no cluster credentials). Sources: the client's per-request export of finished runs
(`repro/cyc.py`, `repro/depth.py`) and the decode kernel region traces of 2026-12-18.

### 24.1 The client starts each lane on a long conversation; everything after is fresh and short

One-hour gsc runs. Conversations are numbered by first appearance in the run; "requests each" counts the
warmup too.

| Conversations | Aggregated, 32 lanes (`j-f3c00dd2-fd79-4752-9caa`) | P/D cap 6, 32 lanes (`j-2c61977c-6d03-445c-b35d`) | P/D cap 16, 56 lanes (`j-14520485-7d21-41c6-bd7f`) |
|---|---|---|---|
| 1 to 32 | start at turn 46, first prompt 189K; 22.5 requests each | turn 46, 189K; 23.0 | turn 58, 215K; 17.9 |
| 33 to 56 | turn 4, 102K; 15.5 | turn 4, 102K; 17.2 | turn 22, 276K; 28.4 |
| 57 to 100 | turn 0, 39K; 31.2 | turn 0, 39K; 31.6 | turn 5, 76K; 30.2 |
| 101 to 200 | turn 0, 38K; 12.4 | turn 0, 35K; 13.9 | turn 0, 22K; 12.8 |
| 201 to 400 | turn 0, 39K; 8.4 (52 reached) | turn 0, 52K; 8.3 (96 reached) | turn 0, 22K; 7.3 |
| 401 and later | not reached | not reached | turn 0, 22K; 4.1 (548 conversations) |
| Whole run | 252 conversations, 3,787 timed requests, 165.2K tokens per request | 296; 4,369; 175.7K | 948; 7,065; 154.8K |

- The first conversation of every lane begins mid-way (turn 46 to 58, prompt 189K to 276K). Every conversation
  after those begins at turn 0 with 22K to 52K and has fewer turns the later it comes.
- The order is the same across runs with the same lane count: all 252 conversations of the aggregated run are among
  the 296 of the P/D run at 32 lanes.
- So tokens per request depend on how many conversations a run consumes. In the 56-lane P/D run, 43% of the
  requests come from conversations the 32-lane P/D run also reached (237.0K tokens per request) and 57% from
  conversations it never reached (93.8K, 5.6 requests each). Against the aggregated run the split is 39% at 225.8K
  and 61% at 109.6K.
- At equal lanes and duration P/D carried more tokens per request than aggregated (175.7K against 165.2K) while
  serving more requests (1.209 against 1.047 per second). Longest-prompt-first is the likely reason (requests over
  200K are 31.6% of P/D's requests and 27.7% of aggregated's); not isolated by a run.
- Run length adds a little: the same 56-lane setting carried 151.5K in 45 minutes on nap and 154.8K in one hour
  on gsc.

Consequence: tok/s per chip falls with the size of a deployment on this benchmark, whatever the engine, because a
deployment that serves more requests per hour goes deeper into the conversation list (here 1.6 to 1.9 times the
requests and 3.2 to 3.8 times the conversations: 948 against 252 to 296). This is the mechanism behind section 23, and it is why the fair
comparison is at equal chips and lanes (`ag2c64`, prepared, not run).

### 24.2 Where a lane's time goes (`repro/cyc.py`, timed phase)

Gap is the client's own wait between a response and the conversation's next request. Cycle = gap + TTFT +
generation.

| Prompt size | Run | Share of requests | Share of tokens | Gap | TTFT mean / p90 | Generation | Cycle | TTFT share |
|---|---|---|---|---|---|---|---|---|
| under 50K | P/D 56 lanes (`fw16c`, nap) | 23.0% | 4.1% | 14.1 s | 17.6 / 43.0 s | 4.1 s | 35.9 s | 49% |
| | aggregated 32 lanes | 13.7% | 2.6% | 7.1 s | 11.1 / 20.7 s | 2.1 s | 20.2 s | 55% |
| 50K to 100K | P/D | 28.5% | 13.8% | 19.0 s | 5.2 / 10.6 s | 4.5 s | 28.8 s | 18% |
| | aggregated | 28.5% | 12.8% | 12.3 s | 7.6 / 7.2 s | 4.8 s | 24.7 s | 31% |
| 100K to 200K | P/D | 24.4% | 22.2% | 22.5 s | 4.0 / 6.8 s | 7.7 s | 34.2 s | 12% |
| | aggregated | 30.2% | 26.7% | 23.1 s | 6.4 / 6.6 s | 8.2 s | 37.7 s | 17% |
| 200K to 400K | P/D | 15.8% | 28.0% | 29.4 s | 3.7 / 5.6 s | 8.5 s | 41.6 s | 9% |
| | aggregated | 22.3% | 37.0% | 28.6 s | 4.1 / 4.2 s | 9.6 s | 42.2 s | 10% |
| over 400K | P/D | 8.3% | 31.8% | 21.3 s | 5.0 / 7.9 s | 10.0 s | 36.4 s | 14% |
| | aggregated | 5.4% | 20.9% | 33.7 s | 3.9 / 5.5 s | 15.2 s | 52.8 s | 7% |

- 60% to 70% of a lane's cycle is the client's gap, which the server does not control. The server's part is 9 to
  15 s of a 29 to 42 s cycle.
- Requests over 200K are 24% of P/D's requests and 60% of its tokens. They already wait little (TTFT mean 3.7 to
  5.0 s, median 2.0 to 2.9 s, 9% to 14% of their cycle). Bound on giving them still more priority, with the
  decode slot time they take removed from the shortest requests: +2.7% tok/s if every long request had today's
  median TTFT, +6.6% with no wait at all (unreachable). The reachable end is inside the +-3.5% run-to-run spread,
  so this is not worth a run of its own.
- Requests under 50K carry the wait instead (P/D: mean 17.6 s, p90 43 s; one hour on gsc: 23.8 and 58 s). They
  are 4% of the tokens. That is the price of longest-prompt-first, and it is paid by new conversations.
- A faster decode raises throughput twice: more requests per slot, and long conversations come round sooner
  (generation is 20% to 29% of their cycle).

### 24.3 The decode step against its floor (microbench, 8 layers, 4-token verify, device 0)

| Case | Step kernel | Experts | Rest of MoE | Attention |
|---|---|---|---|---|
| 16 sequences, context 150K | 3.35 ms | 2.06 | 0.29 | 0.94 |
| 16 sequences, context 16K | 2.92 | 2.03 | 0.29 | 0.54 |
| 8 sequences, context 150K | 2.25 | 1.52 | 0.21 | 0.51 |

- Each sequence adds 0.14 ms per 8 layers at 150K (1.07 ms over 62 layers; serving fits 0.87 ms per row): 49%
  experts, 39% attention, 12% other. Context adds 0.40 ms per 134K at 16 sequences, all of it in attention.
- **Measured 06:12 UTC with inner regions (`mkreg16d`, 16 sequences, context 16K).** This replaces two earlier
  versions of this paragraph: the first called the paired arm 1.04x of a 3.5 TB/s floor from a derived figure;
  my 05:58 UTC correction then said the fp8 layers read at 5.0 TB/s and the fp4 arms were not shown to be at a
  floor. The second was wrong: an arm region starts after the wait for the expert's weights, so dividing bytes
  by arm time overstates the rate. With the wait named:

| Layers (bench has 2 fp8 + 6 fp4) | Experts region per layer | In arms | Waiting for weights | Other | Per expert visit | Bytes per expert and device | Effective rate |
|---|---|---|---|---|---|---|---|
| fp8 (first, last) | 0.380 ms | 0.257 | 0.111 (29%) | 0.012 | 1.82 us | 6.29 MB | 3.46 TB/s |
| fp4 (six in the bench, 60 of 62 in the model) | 0.212 ms | 0.196 | 0.004 (2%) | 0.013 | 1.01 us | 3.15 MB | 3.11 TB/s |

- The fp8 layers wait on their weight copies 29% of the time, so the copies set their pace: 3.46 TB/s per device
  is the read rate this kernel reaches, measured in the same trace. The README's 0.91 us for one fp4 expert's four
  copies is the same rate.
- The fp4 layers do not wait (2%): the matrix work on each expert takes 0.93 us against 0.91 us for its copies.
  They run at 1.12x of the copy floor (1.01 us against 0.90 us per expert). If the matrix work hid completely
  under the copies, an fp4 layer would save 0.024 ms, 1.4 ms of a 62-layer step at 16 sequences (about 7%).
  That is the ceiling for any work on the expert arms; no mechanism for it is known.
- Two more runs at 06:32 UTC close this. `mkreg16e` (fp4 expert arithmetic replaced by zeros): 0.196 ms per fp4
  layer, so the arithmetic adds 8% to the copies. `mkreg16f` (the same with expert ring depth 7 instead of 5):
  0.197 ms, so more experts in flight do not raise the copy rate. The fp4 expert loop runs at the device's read
  rate (3.4 TB/s) plus 8%; the ceiling for arithmetic work in the arms is 1.0 ms of a 62-layer step (5%).
- What sets the step is the number of distinct experts visited (about 210 of each layer's experts at 16 sequences,
  about 145 at 8): a step at 16 sequences reads about 0.66 GB of expert weights per layer and device.
- The bench's "scaled to 62 layers" figure counts the two fp8 layers 2 of 8 times; the model has 2 of 62. Scaled
  by layer kind (level-1 trace): about 20.4 ms at 16 sequences and 16K context, against 22.6 ms from the plain
  62 / 8 scaling.
- Attention against its read (06:42 UTC). A full-attention layer must read every sequence's K and V once per
  step: 256 bytes per token, layer and device (2 KV heads of 64, K and V, 1 byte each; pages of 256 tokens). At
  150K and 16 sequences that is 0.60 GB per layer and device, 0.176 ms at the copy rate measured above. The
  bench's two full-attention layers: 0.35 ms of reads against a measured context cost of 0.45 ms (0.40 ms per
  134K): 1.27x. The part of attention that does not depend on context is 0.49 ms per 8 layers at 16 sequences.

**The decode step as reads and the rest** (16 sequences, 150K context; bench regions scaled by layer kind to the
model's 60 fp4 + 2 fp8 expert layers and 16 full-attention layers; the split of the context-independent
attention between layer kinds is assumed equal):

| Part of a 62-layer step | ms | Share | What it is bound by |
|---|---|---|---|
| Expert weight copies | 12.5 | 53% | device read rate, 3.4 TB/s (measured: ring depth does not raise it) |
| KV copies, full-attention layers | 2.8 | 12% | the same read rate |
| Attention, context-independent part | 3.8 | 16% | a long tail of small regions (list below); largest single one 3.4% of the step |
| Rest of the MoE (pooler, router, gathers) | 2.3 | 10% | the same: largest single region 3.8% of the step |
| Expert arithmetic above the copies | 1.0 | 4% | |
| Attention above its KV copies | 0.8 | 3% | |
| Other | 0.5 | 2% | |
| Total | about 23.6 | | serving median at 13 to 16 running: 19.4 ms at the run's own context mix |

- The two rows without a floor, opened up (08:14 UTC; `mkreg16d` inner regions for the split, the level-1 trace
  for the totals, because the markers inside the per-sequence loop add 0.23 ms per 8 layers; 16 sequences):

  | Region | ms per 8 layers | In a 62-layer step | Share of the step |
  |---|---|---|---|
  | Attention: per-sequence loop without its context-dependent reads | 0.24 | 1.9 ms | 7.9% |
  | Attention: folding the Q, K, V and gate projections | 0.10 | 0.8 | 3.4% |
  | Attention: output all-reduce over the 8 devices | 0.07 | 0.6 | 2.4% |
  | Attention: output projection and the rest | 0.08 | 0.6 | 2.5% |
  | MoE: pooler and router fold | 0.12 | 0.9 | 3.8% |
  | MoE: all-gathers (two per layer) | 0.07 | 0.5 | 2.2% |
  | MoE: unique experts, combine, permutation, top-k, set-up | 0.10 | 0.8 | 3.3% |

  The largest is the attention's per-sequence loop: 1.9 us per sequence and layer, of which the sliding-window
  read (2,047 tokens, 0.5 MB) is 0.15 us; the rest is per-sequence set-up, own rows, softmax and the two matrix
  products on a few chunks. Handling the 16 sequences' windows in one pass instead of 16 could at best halve it
  (4% of the step). The three collectives per layer together are 1.1 ms (4.6%); they move under 1 MB each, so
  they are bound by link latency, not bandwidth. The cross-core barrier in the trace (0.18 ms) sits between kernel
  calls, not inside the step. No row here is a kernel project on its own: 20% off every row together would be 5%
  of the step.
- Two thirds of a decode step is memory reads at the rate the device delivers. A kernel with no other cost
  would be 1.5 times faster; the identified pieces are far smaller (expert arithmetic 4%, attention excess 3%).
- What moves the first two rows is bytes. The expert weights are already 4-bit. (A packed 4.5-bit KV, which
  this bullet named, is lossy on this model: correction in 24.5.)
- What raises tokens per read is sequences per step and accepted tokens per sequence. The first needs prefill
  supply above 2.0 to 2.2 requests/s (the prefill's limit at 1P:1D); the second is the draft model.

### 24.5 KV storage: 8 bits per element here, a packed 4.5-bit form on the GPU path (code read, 05:56 UTC)

> **Correction (2026-12-19 22:50 UTC): this section's premise is wrong for Muse Spark, and the lever is
> withdrawn.** I wrote below that "the model rounds K/V through 4-bit values with an E4M3 block scale before the
> cache write" and cited `sglang_tpu/qsa_dense.py`. That function (`round_trips_kv_through_fp4`) is true only for
> the Qwen4 model types; Muse Spark's config is `MuseSparkTextConfig`, a different class. Muse Spark's prefill
> writes K (per-head RMS norm, then RoPE) and V (the raw projection) with a plain cast from bf16 to `fp8_e4m3`
> (`megakernels/muse_megakernel/prefill/sptp/program.py:167-168`, `models/muse_spark.py:314-330`): there is no
> 4-bit step. Checked by reading the code and by an offline test on synthetic K/V in the real page layout
> (`tmp/packkv/packkv_exp.py`, 524,288 blocks of 16 elements):
>
> | Stored bytes | Distinct byte values per block (mean) | Blocks bit-identical after a 4-bit + scale pack |
> |---|---|---|
> | Muse Spark as served: fp8 of bf16 | 14.9 | 0.00% |
> | A model that rounds through FP4 first, then fp8 (what I assumed) | 9.2 | 100.00% |
>
> So a packed 4.5-bit KV on this model is a **lossy requantization**: relative RMS error 9.4% on K and 8.6% on V
> against the stored bytes (the fp8 cast itself: 2.7%), and a prefix loaded back from host would differ from
> one that never left the device. Lossless compression of the fp8 bytes gives at most about 1.15 times (order-0
> entropy 6.95 bits per byte on synthetic data; real pages not measured). Other facts found: the host pages live
> in the transfer library's pinned pool (no Python buffer to hook a codec on), and a numpy pack runs at 105 MB/s
> against 75 to 525 MB/s of backups per rank.
> **Submissions:** every Muse Spark recipe in the InferenceX repo (`SemiAnalysisAI/InferenceX` at `29e71af`)
> stores KV in FP8: SGLang on GB300, GB200, B300, B200, H200, H100, MI355X (`kv-cache-dtype: fp8_e4m3`),
> TensorRT-LLM on VR200 and GB300 (`kv_cache_config.dtype: fp8`). NVFP4 KV appears only for MiniMax M3.1 Flash
> ("the checkpoint is QAT-trained for an NVFP4 KV cache") and one DeepSeek V4.1 Flash recipe. The Kimi K3.1 Pro
> precision policy says "KV cache: FP8 allowed. FP4 only if the native checkpoint ships an FP4 KV cache". So the
> GPU reference has no 4-bit KV advantage on this model, and we should not plan on one.
> *Lesson: I read a function's docstring and not its guard. The guard named another model family.*

- The TPU serving configs store K/V as `fp8_e4m3` (`configs/muse_spark/agentx.py`, `agentic.py`). That matches the
  transport's page sizes: 1.00 MiB per 256-token page per rank for the 16 full-attention layers, 32.8 KB per
  token over 8 ranks (one byte per element).
- The model rounds K/V through 4-bit values with an E4M3 block scale before the cache write
  (`sglang_tpu/qsa_dense.py`). The same code base has a pool for GPUs that stores exactly that: packed 4-bit
  payload plus block scales (`--kv-cache-dtype nvfp4`, `mem_cache/minimax_m3_nvfp4_pool.py`). With one 8-bit
  scale per 16 elements that is 4.5 bits per element. Whether the GPU submissions use it was not checked.
- Stored that way the same memory holds 1.78 times the tokens: the 4-chip prefill's full-attention pool would go
  from 6.18M to about 11.0M tokens, above the 8.4M working set of 56 lanes (and of 64; 72 lanes is at the edge).
  It is also exact, where fp8 rounds the 4-bit product a second time.
- What it would be worth, from measurements already made: nothing at cap 16 (the decode limits; the +22.8% pool
  changed nothing there). At cap 24 with 56 lanes the prefill is held by eviction and load-back with a request
  waiting 7.0% to 8.5% of the time (section 20), so removing all of it bounds the gain at about 8% there:
  35.8K toward 38.5K at p90 about 103. The decode's own pool and the transfer would shrink by the same factor;
  their effect is not sized.
- What it needs: a packed pool layout, attention kernels in the prefill and decode megakernels that take the
  packed operand, and the transfer and host tier in the same format. Not started; larger than any change made in
  this work so far. Listed because it is the one remaining route to a prefill pool that covers the working set
  without more chips (the 8-chip prefill of 2026-12-17 was the other).

### 24.6 Lanes, the first conversations and the fixed output rate (per-request exports, 06:35 UTC)

Each lane starts on one conversation that is already long. Timed phase only (`repro/lanes.py`, `repro/firstconv.py`):

| Run | Cap | Lanes | Requests/s | Tokens per request | Total tok/s | First conversations: share of requests | share of tokens | their tokens per request | the others' |
|---|---|---|---|---|---|---|---|---|---|
| `j-f3c00dd2-fd79-4752-9caa` (aggregated, 4 chips) | 12 | 32 | 1.047 | 165.2K | 173K | 12% | 21% | 281K | 149K |
| `j-2c61977c-6d03-445c-b35d` | 6 | 32 | 1.209 | 175.7K | 212K | 11% | 19% | 297K | 160K |
| `fw24c48` | 24 | 48 | 1.806 | 152.1K | 275K | 11% | 26% | 366K | 127K |
| `fw16c` | 16 | 56 | 1.961 | 151.5K | 297K | 17% | 41% | 362K | 108K |
| `df16on` | 16 | 56 | 1.996 | 151.9K | 303K | 16% | 42% | 399K | 105K |
| `j-14520485-7d21-41c6-bd7f` (one hour) | 16 | 56 | 1.946 | 154.8K | 301K | 13% | 37% | 447K | 112K |
| `fw24c56` | 24 | 56 | 2.021 | 141.5K | 286K | 17% | 43% | 354K | 97K |
| `fw24c` | 24 | 64 | 2.025 | 142.8K | 289K | 15% | 44% | 402K | 95K |
| `fw16l72` | 16 | 72 | 1.752 | 168.6K | 295K | 21% | 53% | 425K | 101K |
| `fw24c72` | 24 | 72 | 1.699 | 160.8K | 273K | 20% | 52% | 415K | 96K |
| `fw16l80` | 16 | 80 | 1.781 | 162.0K | 289K | 23% | 54% | 370K | 98K |
| `rp22` (2P:2D, 16 chips) | 16 | 112 | 4.129 | 132.8K | 548K | 14% | 34% | 311K | 103K |

- The first conversations are a seventh of the requests and two fifths to a half of the tokens (350K to 450K per
  request against about 100K for the rest). In the one-hour run half of them have ended by minute 20 and the
  last by the end; a lane that has finished its first conversation serves short ones from then on.
- More lanes put more first conversations in flight: tokens per request rise from 151.5K at 56 lanes to 162K to
  169K at 72 and 80. The request rate falls by the same factor (1.96 to 1.75), so total tokens per second stay
  at 289K to 297K. At 1P:1D with 56 to 80 lanes and caps 16 to 24 the total is 273K to 303K in every run.
- So tokens per request are not a lever on a given deployment. The decode's output rate is set by its step (16
  sequences times about 3 accepted tokens per step of about 23 ms): 2,095 tok/s at 56 lanes, 1,982 at 72 and
  1,965 at 80 (the last two runs were cut at the 120-minute limit). Requests on first conversations also generate
  more (1,228 to 1,418 output tokens against 1,007 to 1,060), so with more of them in flight the request rate
  gives way. This is the same balance as the 2026-12-18 cap and lane table, seen from the client side.
- It also bounds what a comparison at unequal lanes can hide: at equal lanes (32) the P/D run has both more
  requests per second and more tokens per request than the aggregated run, on twice the chips.

### 24.4 What this changes

| Statement | Before | Now |
|---|---|---|
| Gap of 1P:1D to aggregated at p90 113 to 147 | 10% to 14% in tok/s per chip | 1% to 4% in requests per chip-second; the rest is how deep an 8-chip run goes into the conversation list |
| Why 2P:2D on 16 chips reads 5% to 7% under 1P:1D | routing and cache placement | the deeper run: `rp22` serves 4.129 requests/s, 0.258 per chip-second (1P:1D: 0.245 to 0.250) at 132.8K tokens per request; 1,848 conversations, 66% of requests from ones the 1P:1D run never reached (86.2K per request) |
| More priority for long prompts | idea | bounded at +2.7% reachable (24.2); no run |
| Decode expert kernels | at the floor (paired arm) | measured three ways: 8% above copy-only time, copy rate does not rise with ring depth; at most 5% of the step (24.3) |
| Against VR200 | TPU aggregated 0.71x to 0.83x per dollar at p90 about 125 | unchanged as scored; the 4-chip TPU points draw 165K to 172K tokens per request against VR200's 139K to 150K, so at equal depth the ratio would be lower, not higher (inferred) |

Submitted 2026-12-19 05:49 UTC on nap: `ag2c64` (two aggregated engines, 8 chips, 64 lanes), `ag1c32`, and 1P:1D
at cap 16 with 56 and 64 lanes. Results in section 25.

## 25. Equal size and equal run length; why the decode runs short of requests (2026-12-19, 09:07 UTC)

All runs in this section: nap, 2,700 s timed phase, image `main-1f9d9f683c`, tree `muse-main-pd-dflash2`
(`c6c6f97cbe`) unless stated. Scripts: `repro/window.py`, `repro/intv.py`, `repro/agbal.py`, `repro/stalls.py`,
`repro/slotblock.py`, `repro/shortwait.py`.

### 25.1 The comparison at equal size

| Run | Layout | Chips | Lanes | Tok/s per chip at 45 min | at 40.5 min | Requests per chip-second | Tokens per request | Interactivity p90 / p50 | TTFT mean / p90 |
|---|---|---|---|---|---|---|---|---|---|
| `j-f3c00dd2-fd79-4752-9caa` (cdk, one hour: 43,247) | one aggregated engine | 4 | 32 | 41,036 | | 0.262 | 165.2K over the hour | 120.4 over the hour | |
| `ag1c32` | one aggregated engine | 4 | 32 | 39,900 | 39,336 | 0.262 | 152.5K | 132.4 / 161.1 | 9.1 / 10.3 s |
| `ag2c64` | two aggregated engines, session-sticky proxy | 8 | 64 | 35,079 | 34,891 | 0.236 | 148.4K | 129.5 / 157.9 | 12.5 / 16.5 s |
| `fw16c` (2026-12-17) | 1P:1D, cap 16 | 8 | 56 | 37,122 | 36,773 | 0.245 | 151.5K | 144.1 / 161.3 | 7.5 / 14.3 s |
| `p56c16` | 1P:1D, cap 16 | 8 | 56 | 37,432 | 36,756 | 0.246 | 151.9K | 143.7 / 159.6 | 7.3 / 15.2 s |
| `p64c16` (cut at 40.5 min by the run limit) | 1P:1D, cap 16 | 8 | 64 | | 38,177 | 0.249 | 153.6K | 142.4 / 159.5 | 13.5 / 30.8 s |

- **Run length.** The 43,247 target is a one-hour figure. Cut to its first 45 minutes the same run reads 41,036:
  its last 15 minutes carry 215K tokens per request. The nap rerun at 45 minutes reads 39,900 with the same
  request rate (1.047 requests/s). 5.4% of the target is run length, 2.7% cluster and run difference.
- **Size.** A second aggregated engine behind session-count routing costs 12% per chip (39,900 to 35,079): the
  proxy places the same number of sessions on each engine but not the same work. One engine ran at 33.5K per
  chip with a queue of 14, the other at 37.4K.
- **P/D against aggregated on the same 8 chips:** +6.7% at 56 lanes (37,432 against 35,079) and +9.4% at 64
  lanes (38,177 against 34,891 at 40.5 minutes), at a higher p90 interactivity (143.7 and 142.4 against 129.5)
  and with TTFT lower at 56 lanes and level at 64.
- **P/D against one aggregated engine on 4 chips,** the smaller deployment: -6.2% at 56 lanes and -2.9% at 64
  lanes (38,177 against 39,336 at 40.5 minutes). At 64 lanes the request rate per chip-second is 6% lower
  (0.249 against 0.265 at 40.5 minutes) and tokens per request 3.6% higher (153.6K against 148.3K).
- 64 lanes against 56 on P/D: +3.9% at 40.5 minutes, all of it tokens per request (+3.4%); the request rate is
  unchanged, p90 falls 1.3% and TTFT doubles. Cache hit rate 96.5% to 97.0% in every run.

### 25.2 Who waits for the first token (`repro/shortwait.py`; short: at most 16,384 uncached prompt tokens)

| Run | Kind | Requests | TTFT median | mean | p90 | p99 | Share of lane time in TTFT | Of which above the kind's median |
|---|---|---|---|---|---|---|---|---|
| `p56c16` | short | 5,122 | 2.1 s | 6.9 s | 13.5 s | 82.2 s | 23.1% | 17.4% |
| `p56c16` | long | 237 | 7.0 s | 17.6 s | 45.8 s | 144.2 s | 2.7% | 1.9% |
| `p64c16` | short | 4,655 | 3.4 s | 13.0 s | 28.3 s | 157.6 s | 38.3% | 30.7% |
| `p64c16` | long | 243 | 11.6 s | 29.3 s | 89.4 s | 138.0 s | 4.5% | 3.2% |
| `fw16l72` (72 lanes) | short | 4,497 | 4.3 s | 21.0 s | 51.9 s | 275.8 s | 48.2% | 40.9% |
| `ag1c32` | short | 2,713 | 2.0 s | 6.4 s | 7.3 s | 116.5 s | 19.8% | 14.7% |
| `ag1c32` | long | 134 | 45.5 s | 64.7 s | 146.7 s | 185.9 s | 10.0% | 5.3% |
| `ag2c64` | short | 4,917 | 2.5 s | 8.8 s | 12.4 s | 153.3 s | 24.7% | 19.3% |
| `ag2c64` | long | 239 | 74.7 s | 89.2 s | 203.9 s | 322.5 s | 12.2% | 5.3% |

- 96% of requests are short, and half of them get their first token in about 2 s on either engine. The two
  engines differ in who pays: P/D with longest-prompt-first serves a long prompt in 7 s (median) and lets one
  short request in ten wait over 13 s; the aggregated engine makes the long prompts wait 45 s and keeps the
  short p90 at 7 s.
- On P/D the lanes spend 17% of their time in short requests' waits above the 2.1 s median at 56 lanes, 31% at
  64 lanes and 41% at 72. That is the queue the extra lanes join: the request rate does not rise with them.

### 25.3 The cause: transfer slots held through whole prefills

- P/D runs have gaps of 10 to 40 s without one completed request (`repro/stalls.py`): 1 to 5 per run; the
  aggregated runs have none. In the engine logs of such a gap (`fw16c`, 13:51 to 13:52) a wave of new
  conversations is in the prefill (pending tokens 2.3M, single-sequence 8,192-token passes with `cached=0`).
- The decode limits the requests whose KV is in transfer to 12 (`SGLANG_DECODE_MAX_TRANSFER_REQS`, there so
  that incoming KV cannot take the pool from the running batch). It grants the slots longest prompt first, and
  a request holds its slot from pre-allocation until its KV has arrived, which includes its whole prefill. The
  cold prompts take all 12 for tens of seconds. A short turn cannot get a slot, and without one the prefill
  never sees it: it stays in the prefill's bootstrap queue, out of reach of chunk sharing (which is on). The
  decode's running batch drains, to 1 of 16 in the worst seconds.
- Size (`repro/slotblock.py`; seconds in which all 12 slots are held, requests wait for one and the decode is
  below its cap):

  | Run | Lanes | Share of the timed phase | Decode capacity empty in that time | Share of all empty running slots |
  |---|---|---|---|---|
  | `fw16c` | 56 | 12.8% | 7.1% | 35% |
  | `p56c16` | 56 | 13.1% | 7.4% | 38% |
  | `p64c16` | 64 | 12.8% | 6.2% | 37% |
  | `fw16l72` | 72 | 18.1% | 10.6% | 54% |
  | `fw24c56` (cap 24) | 56 | 13.2% | 9.0% | n/a |

- The slot holders are few: 4.4% of requests have more than 16,384 uncached tokens and carry 49% of all uncached
  tokens (5.6% and 62% at 72 lanes).
- This is also why "more lanes at cap 16" closed without a gain on 2026-12-17: more lanes bring more new
  conversations at once, the slots stay blocked half again as long (18% of the phase against 13%), and the request
  rate falls.

### 25.4 The first change (branch `muse-main-pd-slots`, commit `3378af5d4f`): no throughput gain

- Short and long transfers each get the limit's slots to themselves. A request is long when the reusable prefix
  the decode does not hold is above `SGLANG_DECODE_SHORT_TRANSFER_TOKENS` (default 16,384, two prefill passes).
  When one kind's slots are taken the pre-allocation pass goes on to requests of the other kind instead of
  stopping.
- Unchanged: the memory admission. A request that has a slot but does not fit still ends the pass, so a large
  request keeps its place and nothing already cached is evicted for a request that cannot be admitted.
- The kind is found by the same prefix match admission uses and released the same way the not-fits path
  releases it; it is recorded on the waiting request so later passes skip it without a second match, and it is
  counted again from the actual match at admission. With a cache whose match binds recurrent state the request
  is not classified ahead and the limit works as before.
- No on/off switch: it is how the limit works. One tunable (the token bound).
- Tests: 14 new CPU unit tests; the 753 that pass in the wider decode and disaggregation suites include every
  test that passed before the change (21 fail in both trees for want of optional modules).
- **Result (`sl72c16`, 72 lanes, nap, cut at 44.1 minutes) against `fw16l72`:** 37,144 against 37,501 tok/s per
  chip at 40.5 minutes (-1.0%; -1.3% to -0.3% from 30 to 44 minutes). The prediction was 38.8K to 40.8K and its
  falsifier (under 38K) fired. Requests per chip-second 0.229 against 0.228; p90 141.2 against 139.6. What did
  change: no request failed in the timed phase (25 in the control, each after 300 s without a decode slot);
  first-token wait of short turns at p90 17.9 s against 21.0 s; of cold prompts 57.5 s against 37.0 s. The decode
  was below cap with requests waiting 20.9% of the phase against 19.5%: the state the change was built to remove
  is the same size. Cache hit rate 97.4%. The 56- and 64-lane runs of this version were not made.
- Review follow-up, commit `2aeb9e67ff` (2026-12-19): kinds are looked up ahead only where the match of a
  waiting request can be undone safely. Under pipeline parallelism, with host receive and with a cache that binds
  recurrent state every request counts as long and the limit is the single count it was. A request left waiting
  puts the admission budgets back as it found them. 18 unit tests; the wider suites pass 757 with the same 21
  failures as the unchanged tree.

### 25.5 What bounds the decode's output, and the order of the levers (`repro/decout.py`, `repro/pipeline.py`, `repro/devbusy.py`, `repro/cachewait.py`)

The decode's output rate sets the request rate, so its seconds are sorted by what it is doing:

| Run | Lanes | Output mean | At cap: share of the phase, rate | Below cap, requests waiting for a slot: share, rate, gain if at the at-cap rate | Below cap, transfers in flight, none waiting: share, rate, gain | Nothing on the way: share, gain | Always at cap |
|---|---|---|---|---|---|---|---|
| `p56c16` | 56 | 2,117 tok/s | 58.1%, 2,397 | 13.1%, 1,386, +6.3% | 25.7%, 1,877, +6.3% | 3.1%, +0.6% | +13.2% |
| `p64c16` | 64 | 2,151 | 70.3%, 2,407 | 13.5%, 1,595, +5.1% | 13.0%, 1,520, +5.4% | 3.2%, +1.4% | +11.9% |
| `fw16l72` | 72 | 2,036 | 68.0%, 2,375 | 19.5%, 1,278, +10.5% | 10.5%, 1,369, +5.2% | 2.0%, +1.0% | +16.7% |

- The decode's device is busy 96.2% of the phase whatever its state; a batch below cap runs as many steps, each
  with fewer sequences. So output is lost only through empty rows, and the three states above are all of it.
- **Waiting for a slot** is the transfer-slot blocking of 25.3. It is the only state that grows with lanes, which
  is why 72 lanes lost to 56 before the change.
- **Transfers in flight, none waiting** is the prefill's share: the 2.3 to 3.3 requests on the way are in the
  prefill's batch (1.4) or one place behind it; at most 0.2 to 0.7 are in the KV transfer itself. The prefill
  serves one batch at a time, and in those seconds its device is busy 66.5% (64.0% over the phase): its scheduler
  thread is idle 1.7% of the phase, 16.1% in `evict_for_alloc` (15.1% waiting for device-to-host copies of the
  pages it frees) and 6.3% loading prefixes back from host. More lanes shrink this state (25.7% at 56 lanes,
  13.0% at 64, 10.5% at 72) by keeping more requests on the way.
- **Order of the levers at cap 16**, with what each can return:
  1. Slots per kind of transfer: up to +5% to +6% at 56 and 64 lanes, +10.5% at 72 if the waiting state went
     away. As first built (kind by the decode's cache, 25.4) it returned nothing, because the turns that wait are
     not the ones it lets through (25.6). The estimate stands for a version that does let them through.
  2. Lanes, once 1 holds: turns prefill-bound seconds into at-cap seconds. With both, the ceiling is the decode
     always at cap: +12% to +13% over today's 56- and 64-lane points, that is about 42.4K to 42.7K tok/s per
     chip at p90 near 140, against 39.9K (39.3K at 40.5 minutes) for one aggregated engine on 4 chips and 35.1K
     for two on 8.
  3. The prefill's host waits and its forward (section 21: 1.2x to 1.33x identified): they pay only for the
     seconds the decode is below cap with nothing waiting, +5% to +6% at most today, less after 2.
  4. Past that the decode's at-cap rate itself (2,400 tok/s on 4 chips, 150 per sequence) is the bound. A larger
     cap trades interactivity for it, and needs supply the single prefill does not have: at cap 24 and 56 lanes
     the decode was at cap 28.8% of the time (`fw24c56`, log entry of 2026-12-18).
- Against VR200 per dollar (184,472 tok/s per GPU at p90 124.8, $3.61 per GPU-hour against $1.03 per chip-hour;
  hand-computed): today's 37.4K is 0.71x; the cap-16 ceiling of 42.5K would be 0.81x. The rest has to come from
  the engine's rates (decode step, prefill forward) or from a deployment in which the token mix per request
  matches the reference's depth, not from scheduling.

### 25.6 Who waits while the decode runs half empty, and the second change (`repro/whowaits.py`, `repro/ttftstate.py`; 2026-12-19, 13:00 UTC)

Requests waiting for a first token in the seconds the decode is below cap with requests waiting for
pre-allocation, split by the prefill work they need (uncached prompt tokens as the client reports them):

| Run | Lanes | Share of the phase, decode rows running | Warm on the prefill, at most 16,384 uncached (uncached each, prompt each) | Cold on the prefill (uncached each) |
|---|---|---|---|---|
| `p56c16` | 56 | 13.1%, 6.9 of 16 | 24.8 (2.6K, 144K) | 4.6 (62K) |
| `p64c16` | 64 | 13.5%, 8.5 | 35.1 (3.1K, 102K) | 6.1 (90K) |
| `fw16l72` | 72 | 19.5%, 7.1 | 52.6 (2.7K, 105K) | 7.2 (126K) |
| `sl72c16` (first change) | 72 | 20.9%, 8.0 | 40.3 (3.6K, 130K) | 9.7 (84K) |

- 84% to 88% of the waiting requests need about 3K tokens of prefill work. They are turns of conversations the
  prefill has cached. A short turn that starts in this state waits a median of 8.0 s for its first token (10.3 s
  without the first change), against 0.7 s when the decode is only waiting on transfers in flight.
- Why they wait although short and long transfers had separate slots: the first change measured "short" by the
  prefix the *decode* still holds. A burst of cold prompts is pre-allocated on the decode long before the
  prefill reaches it (12 prompts of 183K tokens, a third of the pool, in the worst stretch of `sl72c16`); that
  pushes the idle conversations out of the decode's pool, their next turns miss there, count as long, and queue
  for the long slots behind the cold prompts. In that stretch (80 s, decode at 1 to 6 rows of 16) the prefill's
  queue held 17 requests and 2.8M tokens, all cold: its passes are one sequence of 8,192 new tokens, 38 to 45
  requests wait at its bootstrap for a decode slot, and the few turns the decode does hold ride along with a
  cold chunk as soon as they arrive (passes of two sequences, 182K cached). Chunk sharing on the prefill works;
  it has nothing to share with.
- The time a request holds a slot is set by the prefill's work, which the decode does not know. Second change
  (`0afe990760`, same branch): the decode records every prompt it took a transfer of (the prefill computed it
  and keeps it) as chained hashes of 2,048-token blocks, and a request is short when its length less the longest
  recorded prefix is at most 16,384 tokens. No match or lock in the decode's cache is made for a waiting request
  any more, which removes the special cases of the first version. A separate, smaller limit for long transfers
  (`SGLANG_DECODE_MAX_LONG_TRANSFER_REQS`, 3 in the run) keeps cold prompts from holding decode memory before
  the prefill can serve them: the prefill chunks one at a time.
- In a closed loop this is a reordering, and total prefill work per request is unchanged. It pays because the
  two engines alternate as the limit: the prefill is busy 79% of the blocked seconds and 62% of the at-cap
  seconds, so cold chunks pushed back by warm turns are computed while the decode is full anyway.
- A/B on the default cdk cluster, same hour, same node type: `ps72c16` (`j-93c55310-b54e-4b02-b174`) against
  `ct72c16` (`j-63ab51db-227a-4a0d-b481`), 72 lanes, cap 16. Prediction 38.6K to 40.1K tok/s per chip with the
  blocked share under 10%; falsifier under 38.0K or a blocked share above 15%. **Result: falsified, 25.7.**

### 25.7 The second change lost 8.7%: what fills the short lane, and the third change (2026-12-19, 15:10 UTC)

| Metric (45-minute timed phase, 72 lanes, cap 16) | `ps72c16` second change | `ct72c16` control | Gain |
|---|---|---|---|
| tok/s per chip | 33,438 | 36,614 | -8.7% |
| Requests completed (failed) | 4,426 (0) | 4,858 (0) | -8.9% |
| Interactivity p90 / p50 (tok/s) | 145.3 / 163.7 | 143.8 / 157.6 | +1.0% / +3.9% |
| First-token wait mean / p90 (s) | 24.9 / 61.7 | 23.7 / 60.3 | +5.1% / +2.3% |
| Cache read, measured | 96.2% | 96.4% | -0.2 pt |
| Decode at cap | 48.6% | 64.0% | -15.4 pt |
| Decode below cap, requests waiting for a slot | 41.1% | 24.5% | +16.6 pt |
| In transfer, mean (long, short) | 9.7 (1.8, 7.9) | 6.2 | +56% |
| Prefill time in `evict_for_alloc`, s per minute | 16.9 | 12.9 | +31% |

In the change the decode is short of requests with both lanes full for 30.4% of the phase. The control's own
numbers give the size of the prize: below cap with requests waiting for 24.5% of the phase at 1,258 output tok/s
against 2,392 at cap, which is +13.9% output if that time ran at the at-cap rate.

**The stalls come in waves, and a wave is one or two very long recomputes.** Every 8 to 10 minutes the decode
falls to 3 to 6 rows for 2 to 4 minutes, in both runs. In the control's wave at minute 18 the prefill computed
684,059 tokens of a 686,363-token prompt whose full KV was cached for 652,544 tokens: the prompt leaves a cached
prompt part-way, and a match can only end where a sliding window was kept (the missing-window loss of LESSONS.md
section J, still there after the two fixes that are on). 84 passes, 55 s with one cold sequence per pass. Behind it in
the prefill's queue, each holding a decode slot: two more cold prompts (232K, 200K) and five requests with 7,214
to 16,689 new tokens that waited 93 to 120 s.

**Three kinds of request hold a slot through someone else's prefill** (first 25 minutes, `repro/slotsec.py`,
`repro/lostwin.py`, `repro/recordfit.py`):

| Kind | Requests a minute | Share of the slot-seconds spent waiting in the prefill's queue | What the decode's guess says |
|---|---|---|---|
| Long: nothing cached, or a long new part | 5.0 to 5.6 | 41% to 43% | long (right) |
| Long: full KV cached, no usable window (16% of the prefill's logged work) | 0.5 to 0.6 | 9% to 12% | **short** (the prompt was served before) |
| Medium: 7,168 to 16,384 new tokens. Chunk sharing admits beside a chunked prompt only what fits in 8,192 less the 1,024 the chunked prompt keeps | 6.4 to 6.7 | 36% | **short** (under the 16,384 bound) |
| Fits beside a chunk: 4,096 to 7,168 | 9.8 to 10.1 | 11% to 12% | short (right) |

Over the whole phase 61 requests (1.4%) were called short by the record and computed long by the prefill: 7.3M
tokens, 26% of the prefill's work, 36 of them a whole prompt. 23 had been served under 5 minutes earlier, so no
size or age limit on the record separates them. With those and the medium requests in it, the short lane fills
(11.5 to 11.8 of 12 in every wave) and stops like the single lane did, with three more requests on a prefill
that is short of memory.

**Third change (`60cfb40a8e`, same branch, local).** The decode cannot see the prefill's cache, but it sees the
outcome: transfers that took their slot later arrive earlier. A short transfer that as many later transfers have
passed as there are short slots is counted as long from then on, and its short slot is free. The rule needs no
clock, so every rank of the decode decides alike. Long transfers can then be more than their slots, so the sum
of both limits is also a limit. Known gap: if every short slot holds a stuck request, nothing passes anything.
Unit tests 97 of 100 in the touched modules (the three failures are the base's); wide run 1,960 pass, the base's
127 failures and 25 collection errors. The accuracy stress of the commit before it (`6d5ce44c18`, limit 3, long
limit 1) passes: no failed request, 114 right of 144 fresh and 115 / 116 / 114 from cache, the unchanged tree's
band being 110 to 120.

`prefill_complete` (the decode allocates once the prefill has finished) would remove the guess altogether. It
needs Mooncake, attention TP 1, a full-attention or DSA pool and no decode host buffering; none holds on this
stack, so it is closed as a lever here.

Runs in flight (default cdk cluster, same hour, 72 lanes, cap 16, limit 12, long limit 3, 45 minutes):

| Run | Job | Setting | Question |
|---|---|---|---|
| `ov72b7` | `j-5ec865ed-2eff-4ca1-9bf2` | third change, short bound 7,168 | the full fix |
| `ov72b16` | `j-cb353c5f-7dad-4f63-afac` | third change, short bound 16,384 | the passing rule alone |
| `ct72c16b` | `j-94c8e012-e70f-40f2-8e39` | unchanged tree | the control's spread on this cluster |
| `ov72c7` | `j-5bc4bd6a-5748-4da5-84ed` | third change with the review fix (`fea0f99a9f`), short bound 7,168 | does the fix cost anything |
| `ov80c7` | `j-610aa452-209e-4422-a0d2` | the same at 80 lanes | do more lanes pay once the slots are fixed |
| `ov96c24` | `j-d1a1de70-43a3-42e3-ac83` | the same at 96 lanes, decode cap 24 | cap 24 was slot-starved before (same output rate as cap 16); does it pay once slots turn over |
| `kvps8` | `j-43061866-caa7-4066-905c` | accuracy stress, every prompt taken for short | answers stay right when transfers outlast their slots |

Review fix (`fea0f99a9f`, 15:20 UTC): an independent review of the third change found that a transfer re-counted
as long used up a long slot although it had come in through the short lane, so a prompt known to be long could be
kept waiting without bound by turns the prefill recomputes. A transfer that outlasted its short slot now holds no
slot of either kind (the sum of both limits still bounds what is in transfer), and only transfers of its own
prefill worker count as passing it. Unit tests: 117 pass in the touched modules, the failing set of the wide run
is the base's. Accuracy stress runs of both commits are in flight (`j-14f65ded-16fd-44bc-a2b7`,
`j-30286e7b-7414-473f-9aa8`).

Prediction for `ov72b7`: 39.0K to 42.0K tok/s per chip (+6% to +14%), decode above 12 rows through a wave, the
long count above 3 in waves, first-token wait of cold and medium requests up. Falsifiers: under 37.5K; the
short lane still full in waves with the long count at 3; or the prefill's `evict_for_alloc` past 20 s a minute.

### 25.8 The third change is a gain: +10.1% against the same-hour control (2026-12-19, 17:07 UTC)

`ov72b7` (`j-5ec865ed-2eff-4ca1-9bf2`, commit `60cfb40a8e`, short bound 7,168, 12 short and 3 long slots) against
`ct72c16b` (`j-94c8e012-e70f-40f2-8e39`, unchanged tree), default cdk cluster, same pool, same hour (timed phases
16:12 to 16:58 UTC), 1P:1D on 8 chips, 72 lanes, cap 16, 45 minutes:

| Metric | `ct72c16b` (control) | `ov72b7` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 34,276 | 37,735 | +10.1% |
| Requests completed | 4,527 | 5,150 | +13.8% |
| Tokens per request (K) | 165.4 | 160.0 | -3.3% |
| Interactivity p90 (tok/s) | 141.8 | 139.7 | -1.5% |
| Interactivity p50 (tok/s) | 158.4 | 154.4 | -2.5% |
| First-token wait, mean (s) | 27.1 | 19.5 | -28.0% |
| First-token wait, p90 (s) | 82.6 | 45.2 | -45.3% |
| Short requests: p90 (s) | 75.4 | 33.9 | -55.0% |
| Long requests: p90 (s) | 124.0 | 144.8 | +16.8% |
| Decode at cap (share of the phase) | 55.3% | 74.3% | +19.0 pt |
| Decode below cap with requests waiting for a slot | 33.4% | 15.9% | -17.5 pt |
| Decode rows running (mean) | 11.3 | 13.7 | +21.2% |
| Completion gaps of 10 s or more (s) | 236 | 92 | -61.0% |
| Measured cache read | 96.07% | 96.31% | +0.24 pt |
| Uncached prompt tokens per request | 6,452 | 5,859 | -9.2% |
| Failed requests | 1 | 0 | |
| Prefill time in `evict_for_alloc`, s per minute | 13.9 | 12.4 | -10.8% |

The gain is in requests (+13.8%); tokens per request fall 3.3% because the requests let through are turns and
the giant recomputes complete later. Cache read is up, not down, and the prefill computes 9% fewer new tokens
per request. First-token wait fell although it had been offered up: short requests no longer wait behind a
giant (their p90 fell from 75 s to 34 s), and the long ones pay 17% to 31%.

Per 2 minutes, the decode's rows running (status lines):

| Minutes | 0-8 (cold first turns) | 8-10 | 10-18 | 18-20 | 20-24 | 24-28 |
|---|---|---|---|---|---|---|
| `ov72b7` | 3.1 to 4.9 | 15.9 | 15.9 to 16.0 | 16.0 | 14.6 to 15.9 | 15.3 to 15.7 |
| `ct72c16b` | 2.6 to 5.5 | 9.6 | 12.9 to 16.0 | 5.1 | 13.3 to 14.5 | 8.0 to 9.5 |

The same hour's control of 13:00 UTC read 36,614 and this one 34,276 (6.8% apart on equal settings), so the
earlier absolute prediction (39.0K to 42.0K) was against the wrong base; the predicted gain (+6% to +14%) held.

**What is left, and what is in flight.** In `ov72b7` the decode is below cap with requests waiting for a slot
15.9% of the phase (worth +7.4% output). One fifth of those empty slots is with the sum of both limits reached:
in the first wave the log reads `#transfer-req: 15, #long-transfer-req: 11`, the prefill runs one prompt alone
at 8,192 tokens a pass (1.01 sequences a pass) and 50 requests wait in its bootstrap queue for the decode. The
fourth change (`10e3767612`) gives the transfers that outlasted their slots a bound of their own (as many as
there are short slots), so short transfers keep going beside the backlog: `ov72d7` (`j-4c3d9289-a155-4209-b899`)
with its control `ct72c16c` (`j-a57020c8-a106-47a7-b44f`).

**The next limit is the decode itself.** Its output by rows running: 8 rows 1,942 tok/s, 12 rows 2,190, 14 rows
2,376, 16 rows 2,414. Above about 14 rows the step time grows with the batch, so the decode tops out near 2,400
to 2,500 output tok/s whatever the cap: 2.2 requests a second, about 45K tok/s per chip on 8 chips, against
37.7K measured over a phase that begins with eight minutes of cold first turns. Cap 20 and cap 24 runs on the
fixed tree are in flight (`ov72d20` `j-081980d7-c907-461d-b517`, `ov96c24` `j-d1a1de70-43a3-42e3-ac83`) to place
the P/D line against the target's highest point (41,528 at p90 113.1; the P/D point there was 35,838 at 115.2),
and cap 12 (`ov64d12` `j-4a0f77d5-b046-4168-90de`) for the middle of the curve.

Accuracy: four stress runs over the three commits, the last forcing every prompt through the new path, have no
failed request and no run whose cached rounds stay under its fresh round (right of 144: fresh 107 to 116, cached
107 to 125). One benchmark run of the hour (`ov72b16`) was lost to a native segmentation fault on the decode
(`std::thread::detach` in the image's binaries); nothing ties it to the change, and it is a watch item.

### 25.9 What the waves are: the prefill's cache runs out, and the decode guesses from a record four times too long (2026-12-19, 18:20 UTC)

**The stuck transfers are evictions.** Of the requests the decode takes for a short transfer and the prefill
computes long (129 in `ov72b7`, 109 in its control), three quarters by count and 86% to 91% by tokens have **no
full KV left on the prefill at all** (4.9M and 6.0M tokens in 45 minutes, 16% to 20% of the prefill's work); the
missing sliding window, which earlier sections chased, is 0.5M to 0.6M (`repro/wrongkinds.py`). The first wave of
every run is the same eight conversations: they resume together at minute 5.0 of the timed phase after 11 to 12
idle minutes, 2.4M tokens of prompt, three of them 543K to 604K tokens, all gone from the prefill.

**The cache cannot be made larger.** The prefill holds 6.2M tokens on the device and 12.3M on host per rank
(50.4 GB; with the window pools 76.7 GB a rank); its pod uses 796 GiB of a 945 GiB node. Replaying the export
against a cache of a given size (`repro/reuse.py`; sizes in per-conversation tokens, about a quarter above the
tree's, which shares prefixes):

| Cache (M tokens) | Least recently used: M tokens recomputed in 45 min | If conversations that are over were dropped at once |
|---|---|---|
| 16 | 43.6 | 3.1 |
| 18.5 | 17.1 | 0.7 |
| 22 | 6.7 | 0 |
| 25 | 4.3 | 0 |
| 31 | 2.8 | 0 |

The live set is 15.5M tokens at the median (17.5M at most). Least-recently-used needs about twice that, because
a finished conversation is the youngest entry and a live one may be idle for minutes (a parent waits for its
sub-agents: gap between own turns p90 182 s, p99 959 s). No order the server can compute from what it sees does
better in the replay (idle time weighed by size or by turns seen; recency of the root conversation is three
times worse, `repro/evictorder.py`). Knowing that a conversation is over would be worth nearly the whole loss;
the replay does not say. **So on this hardware the giants come back cold a few times an hour whatever the cache
does, and the lever is more distinct tokens in the memory there is, or fewer lanes.** (This sentence named a
packed 4.5-bit KV; that is lossy on this model, correction in 24.5. What is open instead: how much of the three
pools holds the same tokens twice, 25.11.)

**More room for wrong guesses moves the wall to the decode's memory.** The fourth change (`10e3767612`) lets up
to 27 transfers be in flight. In its first wave all 27 are long work, each holding its whole room on the decode
while it waits in the prefill's queue: the decode's pool is 96% to 100% used (pre-allocated usage 0.85 to 0.88),
the short turns cannot be pre-allocated, the decode runs 1 to 5 rows. Against its same-hour control it is +35%
at 10 minutes and +3% at 20 (`ov72d7`, `ct72c16c`; result to follow). The review-fix commit before it kept
+2.5% (`ov72c7`): there the sum of both limits was reached 21.9% of the phase against 6.0% in the third change.
Both say the same thing: the third change gained because short turns kept slots, and any rule that lets long
work, known or found out, take the short turns' slots or the decode's memory gives the gain back.

**The guess is wrong because the record is too long.** The decode calls a request short when the prefix it has
served before leaves at most 7,168 tokens to compute. Its record of served prefixes is a least-recently-used
list with a budget of 64M tokens, chosen "several times what the prefill holds" so that no cached turn would be
called long. The prefill holds about 18M. Everything it evicted within the last 64M tokens of traffic still
counts as served. Sized like the prefill's cache, the record forgets what the prefill forgets, in the same
order, and those prompts are long before they are admitted: three at a time, the others un-admitted and holding
nothing. From the exports (`repro/recordsize.py`, per-conversation units): a record of 16M forgets 80% to 91% of
the mis-guessed tokens and 3% to 4% of the true short turns (which then take a long slot for one pass); 18.5M
forgets 69% to 80% and under 1%; 21M 60% and 0.2%. Runs at 12M and 16M of the record's own units, with a
same-hour control, are in flight (`rc72e12` `j-9eb58892-309a-4a04-9c41`, `rc72e16` `j-6355ff0a-b730-490f-a045`,
`ct72c16e` `j-196e5eff-fc2b-45c2-ae35`), beside a second same-hour pair of the third change and the third
change at 64 and 56 lanes.

### 25.10 The slot change is worth 5%; the best point is 64 lanes at cap 16, on the aggregated line; what is left (2026-12-19, 21:14 UTC)

**The size of the change.** One pair is one control and one changed run on the same pool in the same hour, 45
minutes timed, 8 chips. Changed runs are the third change (`60cfb40a8e`), the fourth (`10e3767612`) and its
follow-up `21ab5ea3bb` (same behavior at these settings), two of them with a smaller record of served prefixes.

| Pair (UTC) | Lanes, cap | Control | Changed | Gain | First-token wait, mean | Cache read |
|---|---|---|---|---|---|---|
| 16:00 `ct72c16b` / `ov72b7` | 72, 16 | 34,276 | 37,735 | +10.1% | 27.1 to 19.5 s | 96.07% to 96.31% |
| 17:55 `ct72c16c` / `ov72d7` | 72, 16 | 32,696 | 36,207 | +10.7% | 25.2 to 21.7 s | 96.03% to 96.17% |
| 18:35 `ct72c16d` / `ov72b7r` | 72, 16 | 34,919 | 35,774 | +2.4% | 25.6 to 21.7 s | 95.97% to 95.99% |
| 19:05 `ct72c16e` / `rc72e12` | 72, 16 | 35,073 | 37,716 | +7.5% | 24.5 to 19.8 s | 96.29% to 95.94% |
| 19:05 `ct72c16e` / `rc72e16` | 72, 16 | 35,073 | 35,168 | +0.3% | 24.5 to 20.9 s | 96.29% to 96.04% |
| 20:20 `ct64c16` / `ov64f16b` | 64, 16 | 36,556 | 38,308 | +4.8% | 15.2 to 13.4 s | 96.51% to 96.53% |
| 20:18 `ct64c20` / `ov64f20` | 64, 20 | 34,395 | 36,809 | +7.0% | 14.8 to 12.4 s | 96.28% to 96.40% |
| 20:52 `ct64c20b` / `ov64f20b` | 64, 20 | 35,601 | 35,432 | -0.5% | 14.0 to 12.4 s | 96.48% to 96.20% |
| **Mean of eight** | | | | **+5.3%** (standard error 1.5) | -11% to -28% | -0.04 pt |

By load: +6.2% over the five pairs at 72 lanes, +3.8% over the three at 64 lanes (unpaired means at 64 lanes:
+2.6% at cap 16 from three changed runs and two controls, +3.2% at cap 20 from two and two). The change is worth
more where the engine is overloaded. A single run has a standard deviation of about 3%, so single pairs read
between -1% and +11%. Section 25.8 called
the first pair "+10.1%, a gain"; the sign was right and the size was a third too high. Completion gaps of 10 s or
more fall by 85% to 100% in every pair: the change removes the stalls, and what a stall costs depends on how
deep that hour's waves are.

**The operating point.** 64 lanes, same evening and pool (the line is the four `devjain-tp-best` jobs):

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|
| cap 16, head (19:53) `j-b904b56f-8400-4da8-a9eb` | 37,228 | 140.8 | 157.5 | 13.9 / 28.8 | 5,302 | 68.3% | 13.3 of 16 | 38,491 | -3.3% |
| cap 16, head (20:17) `j-6f5fbd8b-ec5a-4390-b360` | 38,308 | 142.8 | 158.3 | 13.4 / 29.4 | 5,469 | 70.1% | 13.6 of 16 | 38,272 | +0.1% |
| cap 16, third change (18:40) `j-08ce4226-53f3-4839-ac43` | 38,083 | 142.5 | 157.7 | 13.8 / 29.2 | 5,449 | 73.7% | 13.7 of 16 | 38,305 | -0.6% |
| cap 16, control (20:22) `j-519149b6-7fd6-41e4-82c3` | 36,556 | 145.2 | 159.3 | 15.2 / 33.3 | 5,144 | 66.3% | 12.8 of 16 | 38,009 | -3.8% |
| cap 16, control (21:02) `j-3397a2ab-3b07-4f0a-a6da` | 37,301 | 144.4 | 159.5 | 14.8 / 33.9 | 5,269 | 64.8% | 13.0 of 16 | 38,097 | -2.1% |
| cap 20, head (20:17) `j-ce39b4b6-7fa1-4362-a897` | 36,809 | 111.5 | 124.2 | 12.4 / 25.6 | 5,373 | 61.4% | 16.5 of 20 | 41,528 (last point) | -11.4% |
| cap 20, head (20:51) `j-d11cd9cb-736f-4683-b2c3` | 35,432 | 113.1 | 124.5 | 12.4 / 26.8 | 5,301 | 61.7% | 16.3 of 20 | 41,528 | -14.7% |
| cap 20, control (20:18) `j-97dfd3df-07cc-428e-9c41` | 34,395 | 113.2 | 125.0 | 14.8 / 42.1 | 5,085 | 60.5% | 15.5 of 20 | 41,517 | -17.2% |
| cap 20, control (20:52) `j-ea9e6058-6367-4677-8529` | 35,601 | 114.3 | 126.4 | 14.0 / 31.3 | 5,121 | 57.8% | 15.5 of 20 | 41,396 | -14.0% |
| cap 24, head (20:17) `j-f8aa37ae-1efa-4a7e-8a7a` | 36,971 | 99.8 | 112.1 | 9.5 / 19.2 | 5,665 | 48.1% | 18.9 of 24 | 41,528 (last point) | -11.0% |
| cap 24, head (20:52) `j-d1db8af4-ab1d-4d2c-be5b` | 37,383 | 99.4 | 110.6 | 9.8 / 22.4 | 5,833 | 54.3% | 19.6 of 24 | 41,528 (last point) | -10.0% |

- With 72 lanes the same commits read 35.2K to 37.7K. At 64 lanes the tokens recomputed after an eviction are
  2.9M to 3.8M in 45 minutes against 6.0M to 7.4M, cache read is 96.4% to 96.65% against 95.9% to 96.3%, and
  first-token wait is 13 to 14 s against 20 to 22 s. At 56 lanes the decode starves 22% of the phase (37,375).
  This morning's unchanged tree on nap already had 64 lanes ahead of 56 (25.1); tonight adds the cause.
- A larger cap does not raise throughput: output while the decode is at its cap is 2,388 tok/s at 16 rows, 2,331
  at 20 and 2,465 at 24. A decode step's time is proportional to its rows (24.3 fits 0.87 ms a row: 49% experts,
  39% attention, 12% other) with almost no fixed part, so from 14 rows up the engine has one output, about
  2,400 tok/s. Cap 20 gives 35.4K and 36.8K at p90 111 to 113 and cap 24 37.0K and 37.4K at p90 99 to 100: 10%
  to 15% under the line. (The 2,632 tok/s at 20 rows that sent me there came from a run whose rows were young
  conversations; and "cap above 16" had been closed on 2026-12-10.)
- The line is made of one-hour runs; a 45-minute window of the same engine reads about 5% lower (25.1). So "on
  the line" at 45 minutes is a few percent above it at equal run length. I do not claim that margin until a
  one-hour P/D run at 64 lanes exists.

**What did not work today, with the reason.**

| Idea | Result | Why |
|---|---|---|
| Review fix to the third change (stuck transfers take no long slot, total still 15) | +2.5%, one run | known-long prompts took the freed long slots; the sum of both limits was reached 21.9% of the phase |
| Fourth change: more transfers in flight (27) | level with the third change within the spread | in a wave all 27 are long work and fill the decode's pool (pre-allocated usage 0.88) |
| Record of served prefixes sized like the prefill's cache (12M, 16M tokens) | +7.5%, +0.3%; the stuck bound still fills in the first wave | the wave's conversations are 11 minutes old, at the record's edge; and cached turns are slow in a wave too |
| A record that learns from the prefill's report | replay only: mislabels 8% of cached turns | one miss on a young conversation empties it |
| Cap 20, cap 24 | -2.5% and -2.1% tok/s per chip at 22% and 30% lower p90 | the decode's output does not rise with rows |
| Another eviction order on the prefill | replay only: none beats least-recently-used | the server cannot tell a finished conversation from an idle one |

**What is left, in the order I would do it.**

1. ~~Smaller caps at 64 and 56 lanes.~~ **Done, no gain**: cap 14 reads 36,986 at p90 152.8 (-0.5% against the
   line), cap 12 35,452 at p90 166.8 (-0.5%) with 64 lanes and 35,852 at p90 167.4 (+0.8%) with 56 lanes. From
   p90 143 to 167 the P/D curve lies on the aggregated line with the line's own slope. A smaller cap picks the
   interactivity; with it the better load is fewer lanes (56 at cap 12: 42% less first-token wait, cache read
   96.96%).
2. **A one-hour run of the best point** on a reserved pool, to compare with the line at its own length.
3. ~~Twice the KV per GB on host (packed 4.5-bit KV).~~ **Withdrawn**: lossy on this model (correction in 24.5).
   In its place: **the tokens the pools hold twice** (25.11). The three pools add up to 31.7M tokens and the
   measured recomputes are those of one cache of 18M to 20M.
4. **The decode step** (24.3): its cost per row (0.87 ms: 49% experts, 39% attention, 12% other) is the ceiling
   of every curve in this report. The fp4 expert loop is within 8% of its copy time. Nothing found today.
5. **The prefill forward** (section 21): 1.2x to 1.33x identified, worth 2% to 4% at 1P:1D.
6. **A "conversation over" signal from the client**: the replay says it removes nearly all recomputes at today's
   cache size. Not ours to add to the benchmark; worth raising for production serving.

### 25.11 Do the pools hold the same KV twice? (2026-12-19, 23:28 UTC; code read and counters, the measurement is next)

The three caches of full KV are the prefill's chips (6.18M tokens), the prefill's host (12.30M) and the decode's
host (13.23M): 31.7M tokens. If each token were held once, the replay of 25.9 says recomputes after an eviction
would nearly vanish at 64 lanes (0.2M tokens in 45 minutes at 31M). We measure 3.8M, which is what one cache of
about 18M distinct tokens gives: the size of the prefill's own two pools.

The offload avoids duplicates in seven places:

| # | Where (file under `sglang_tpu/disaggregation/decode_dram_offload/` unless named) | What it avoids |
|---|---|---|
| 1 | write-back policy on both engines (`unified_tree_core.py`, `evict_device_leaf`) | KV gets a host copy only when it leaves the chips; copy-ahead is 32,768 tokens on the prefill, 16,384 on the decode |
| 2 | `drive_host_eviction` (`unified_tree_core.py:2416`) | under host pressure, host copies of KV still on the chips are freed before any sole copy |
| 3 | `_under_host_pressure`, `_pick_coldest_host_leaf`, `_pushed_len` (`prefill_dram_victim_pusher.py`) | a push starts only with under 65,536 free host tokens, takes the coldest host-held session, at most 4 at once, never the same length twice, never a session that is on the chips only |
| 4 | `_held_by`, `_held_prefix_pages` (tail push) | the prefill remembers what each decode holds and sends only the part beyond it |
| 5 | `mark_next_victim` (`radix_host_ops.py:393`) | after a stored push the prefill's own copy is first in every eviction order |
| 6 | `_drop_covered_offer`, `host_backed_prefix`, the free branch of `adopt_received_backups` (`prefill_dram_prefix_puller.py`, `radix_host_ops.py`) | an offer no longer than the prefill's own chips-plus-host match is dropped; a pull starts after the prefill's host-held prefix; pages for nodes already backed are freed at insert |
| 7 | `reused` in `decode_dram_victim_receiver.py` | the decode lands only the tail of a tail push and reuses the pages it holds |

and leaves four open:

| # | Where | What happens | Known size | Cost I expect |
|---|---|---|---|---|
| G1 | `_propose_pull` (`prefill_dram_prefix_puller.py:286`) | a pull starts at the end of the *host-held* prefix; a prefix that is on the chips only (the normal state under write-back) is read from the decode again and adopted as a second, host copy (`adopt_received_backups`: a host-only branch may not hang under a chips-only node) | 47% to 61% of pulled tokens: 18M to 34M per 45 minutes | transfer time of a recall (first-token wait) and host room for a moment; rule 2 frees these copies first, so probably little capacity |
| G2 | `offer_host_prefix` (`decode_dram_prefix_offerer.py:47`) and the decode's `_make_host_room` | the decode keeps a session after the prefill took it back, and the offer's prefix match refreshes its recency (`_match_prefix_helper` stamps the whole path); the decode evicts by recency alone | not known | the decode keeps the sessions the prefill just recovered and evicts older ones that only it holds |
| G3 | `_under_host_pressure` | at steady state the host pool is always nearly full, so pushes run all the time and the prefill keeps its copy until it is evicted | not known | tokens in both hosts at once |
| G4 | the decode's own write-back | the decode's host pool also takes the decode's own evicted KV (its cache of served conversations, which keeps transfers short) | not known | room the pushed sessions do not get |

Flows over the timed phase (45 minutes, `repro/offloadflow.py`):

| Run (lanes, cap) | Pulled back by the prefill (M tokens) | of which still on its chips | Recovered (M) | Offers dropped as covered / considered | Pushes stored | New tokens landed on the decode (M) | Left out of pushes, the decode held them (M) |
|---|---|---|---|---|---|---|---|
| `ov64f16b` (64, 16) | 52.0 | 29.6 (57%) | 22.4 | 1,155 / 258 | 804 | 27.0 | 21.8 |
| `ov64b7r` (64, 16) | 52.7 | 32.1 (61%) | 20.6 | 1,031 / 255 | 754 | 27.7 | 25.7 |
| `ct64c16` (64, 16, control) | 52.9 | 31.0 (59%) | 21.9 | 1,301 / 312 | 810 | 27.5 | 30.0 |
| `ov64f14` (64, 14) | 46.9 | 26.7 (57%) | 20.2 | 1,249 / 235 | 771 | 27.7 | 30.1 |
| `ov64f12` (64, 12) | 44.8 | 26.0 (58%) | 18.8 | 1,206 / 258 | 811 | 26.3 | 33.4 |
| `ov56f12` (56, 12) | 33.3 | 19.7 (59%) | 13.6 | 1,550 / 234 | 795 | 25.2 | 32.4 |
| `ov72b7r` (72, 16) | 59.5 | 33.5 (56%) | 26.0 | 1,397 / 302 | 694 | 30.7 | 28.8 |
| `ct72c16d` (72, 16, control) | 37.9 | 17.9 (47%) | 20.0 | 1,186 / 242 | 801 | 34.9 | 40.0 |

A recall recovers 14M to 26M tokens per run that the prefill no longer had, so the decode's pool is not idle. But
half of what it sends back is already on the prefill's chips, the same tokens leave it several times, and nothing
on the decode prefers a copy the prefill also holds when it must evict. How many tokens that is at any moment is
not in these counters. A log-only counter now prints, per engine and minute, the tokens on chips only, host only
and both, and every fifth minute a one-in-128 sample of page hashes that are equal on both engines, so that the
overlap of prefill and decode is measured page by page (branch `muse-main-pd-stockdiag`). The predictions are in
the log (`MAIN_PORT.md`, same time): 50% to 70% of the decode's host pages are also held by the prefill; under
25% would refute it.

### 25.12 What cache capacity and KV traffic are worth, from the runs we have (2026-12-20, 01:52 UTC; the measurement runs are queued)

Everything here is read from finished runs of 2026-12-19 unless marked as a model. The page-by-page overlap of
25.11 is still not measured: a spot reclaim at 00:55 UTC took the first four runs before their timed phase.

**1. The ceiling of any capacity gain.** The client's own bound for the trace at 64 lanes is a 96.9% cache read.
Measured: 96.53% (`ov64f16b`), 96.64% (`ov64f12`), 96.96% (`ov56f12`, 56 lanes), 95.99% (`ov72b7r`, 72 lanes). The
prompt tokens that were recomputed because their full KV was gone from every pool (`repro/wrongkinds.py`):

| Run | Lanes | Uncached prompt tokens (M) | Recomputed, KV gone (M) | Share of the uncached |
|---|---|---|---|---|
| `ov56f12` | 56 | 23.6 | 1.62 | 6.9% |
| `ov64f16b` | 64 | 28.8 | 3.83 | 13.3% |
| `ov72b7r` | 72 | 31.1 | 6.35 | 20.4% |
| `ov80c7` | 80 | 31.9 | 5.70 | 17.9% |
| `ov96c24` | 96 | 30.8 | 8.51 | 27.6% |

At 64 lanes a perfect cache returns at most 13% of the prefill's compute; at 72 lanes and above about a fifth to
a quarter. Capacity pays by carrying more lanes, not at the best point of today.

**2. How large the cache behaves** (`repro/capsim.py`: the request stream replayed through one LRU cache of whole
conversations; a model). Tokens recomputed after an eviction, by cache size:

| Cache (M conversation tokens) | 14 | 16 | 18 | 20 | 22 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|
| 56 lanes | 21.8 | 6.2 | 3.7 | 3.0 | 2.2 | 1.7 | 0.02 | |
| 64 lanes | 43.9 | 25.9 | 7.2 | 4.5 | 3.2 | 2.6 | 2.0 | 0.2 |
| 72 lanes | 64.9 | 36.6 | 20.2 | 10.0 | 5.6 | 4.5 | 2.3 | 2.3 |

The measured 3.83M (64 lanes) and 6.35M (72 lanes) sit at 20.2M and 21.7M. The four pools add up to 38.3M tokens
(prefill chips 6.18M and host 12.30M, decode chips 6.61M and host 13.23M), so they behave like about one engine's
worth. The knee moves with the lanes: 15M to 16M at 56, 17M to 18M at 64, 20M to 21M at 72. **The cache decides
how many lanes fit**, and we sit just past the knee at 64 and on it at 72.

**3. Eviction order of each pool, and the duplicates kept on purpose** (code read; worktree at `7d3c65d378`):

| Pool | What leaves first | Where it goes | Duplicate kept? |
|---|---|---|---|
| Prefill chips (6.18M) | least recently used leaf | written to the prefill's host (write-back, 32,768 tokens ahead) | no: the host copy is dropped first under host pressure (25.11 rule 2) |
| Prefill host (12.30M) | copies of KV still on the chips, then sessions already pushed (`mark_next_victim`), then least recently used | pushed to the decode's host when under 65,536 free tokens (coldest session, 4 at once, only the tail the decode lacks) | until evicted |
| Decode chips (6.61M) | least recently used | written to the decode's host (16,384 ahead) | **yes, on purpose**: `keeps_full_host_duplicates = True` (`sglang_tpu/pd_decode_swa_hicache.py:514`), because the prefill can recall host pages only |
| Decode host (13.23M) | least recently used, own conversations and pushed ones alike | dropped | |

Two things I checked because they would have been holes and are not: a push that lands, or that finds its
prefix already on the decode, refreshes the path's stamp (`match_prefix`), so a pushed session is the most recent
on the decode when the prefill lets go of it; and every tail push is verified by the decode (the prefill always
sends at least one page; a missing prefix makes the next push a whole one). What is open is G2 of 25.11: the
decode's order does not know which of its pages the prefill still holds.

**4. KV traffic at 64 lanes** (`ov64f16b`, timed phase 2,724 s, rank 0 of each engine):

| Flow | M tokens | Against the 32.4M the prefill computed |
|---|---|---|
| Prefill chips to host (write-back) | 274.8 (+31.6 sliding window) | 8.5 times |
| Prefill host to chips (load-back) | 244.1 | 7.5 times |
| Decode host to chips | 201.4 | 6.2 times |
| Decode chips to host or dropped | 203.9 | 6.3 times |
| Recalled from the decode | 52.0 (22.4 not on the prefill's chips) | 1.6 times |
| Pushed to the decode, new there | 27.0 | 0.8 times |

The prefill moves eight times more KV between its chips and its host than it computes. In its scheduler loop
that is `evict_for_alloc` 20.5%, `ack_wait` 18.8%, `sync_wait` 12.7% and `load_back` 8.8% of the time at 64 lanes
(log, 2026-12-19).

**5. Where a request waits** (same run, mean per request): prefill queue 1.66 s; decode queue 6.5 s, of which
waiting for the decode to pre-allocate 5.1 s; KV on the wire 0.67 s. The wire is a tenth of the decode wait: the
transfer time to cut is the wait for room and for a slot (25.3 to 25.10), not the copy.

**6. Host memory that is free.** Both pods have a 900 GiB limit. Over `ov64f16b` the decode pod used 681 to 689
GiB and the prefill pod 795 to 798 GiB, flat from engine start (Cloud Monitoring). The decode's host pool can go
from its default of 63.9 GB per rank to 80 (13.23M to 16.57M tokens, +25.2%, read from the empty tree of `dh72`)
or 88 (18.22M, +37.7%, about 869 GiB in the pod), the prefill's from 72 to 80 (12.30M to 13.7M, +11%).

**7. A two-engine model** (`repro/pdsim.py`: the prefill's LRU pushes to the decode's LRU; fitted to the four
flows of `ov64f16b` with pools of 16M and 20M). Checked on the runs it was not fitted on, it overstates the
recomputes by 35% (72 lanes) to 73% (96 lanes) and misses the recall traffic at 56 lanes by a factor of four, so
only its directions are used: the decode's pool sets what is recomputed, the prefill's pool sets the push and
recall traffic, and a decode that evicts first what the prefill still holds trades recomputes for whole-context
transfers (300 to 500 of 5,469 requests in the model, against 265 long transfers measured), which hold the three
long slots.

**8. Queued (default cluster, spot nodes; cap 16, limits 12 and 3, 2,700 s; counter on):**

| Order | Run | Job | Lanes | Change | Predicted against its same-hour control |
|---|---|---|---|---|---|
| 1 | `sd72b` | `j-f0650ee1-1401-450b-883e` | 72 | none (control and the overlap measurement) | 50% to 70% of the decode's host pages also on the prefill |
| 2 | `dh72` | `j-53b0f4b6-b6f7-4086-b4e4` | 72 | decode pool 80 GB per rank | recomputes -25% to -45%, cache read +0.2 to +0.4 points, throughput 0% to +4% |
| 3 | `sd64b` | `j-5b749122-08fa-4483-8122` | 64 | none | as `sd72b` |
| 4 | `dh64` | `j-33eb34ec-f2d9-426e-810a` | 64 | decode pool 80 GB per rank | recomputes -10% to -30%, throughput within noise |
| 5 | `bp72` | `j-dcc89803-2743-469b-baa7` | 72 | prefill pool 80, decode pool 88 GB per rank | recomputes -35% to -60%, pushes -5% to -20%, throughput +1% to +6% |
| 6 | `bp64` | `j-efbb8264-3472-4edf-9cc8` | 64 | prefill pool 80, decode pool 88 GB per rank | recomputes -20% to -45%, recalled tokens -30% to -55% |
| 7 | `kd64` | `j-0e2ae69b-25e4-45b7-b7c9` | 64 | prefill keeps its host copies (`SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`), decode pool 88 | prefill host writes from about 275M to under 120M, `evict_for_alloc` 20% to under 10%, cache read 0.2 to 0.6 points lower |

Falsifier of "the decode's pool is the capacity": recomputes within 10% of the control at both lane counts. If
the pools pay, the next runs are 80 lanes with both pools larger; if the page samples show the decode's host
mostly repeating the prefill's, the decode's eviction order is the next change (unit tests and the synthetic
128K/256K check first). One pair gives a sign; a size needs four.

### 25.13 The duplicates measured: where each comes from, which can go, and what larger pools are worth (2026-12-20, 08:23 UTC)

All runs: default cluster spot nodes, 1P:1D on 8 chips, cap 16, transfer limits 12 and 3, 2,700 s, slot change
in, stock counter on (branch `muse-main-pd-stockdiag`, `bc26eb8cae`). The questions of 25.11 and 25.12 are
answered by measurement here.

**1. The same tokens are held up to four times; three of the four kinds are structural.** Control at 72 lanes
(`j-f0650ee1-1401-450b-883e`), whole-run means, M tokens: 20.2M distinct tokens in the two engines, 13.0M of
them held more than once.

| Kind of duplicate | Tokens (M) | Where it comes from (code) | Can it go? | Price of removing it |
| --- | --- | --- | --- | --- |
| Conversations in flight, on the prefill and on the decode | about 11.9 (72 lanes x 165K) | each engine needs the context it works on | no | sending about 165K tokens a request instead of the tail |
| Decode chips and decode host | 4.2 to 4.5 | a transfer lands in host memory and is loaded to the chips; `keeps_full_host_duplicates` | not worth it | every chip eviction would need a write: 100M to 204M tokens a run, 13% to 26% of the decode loop, for at most +4% (arithmetic from the mirror test below, not run) |
| Prefill chips and prefill host | 0.9 to 1.2 | load-back; reclaimed first under host pressure | already minimal | keeping them instead (mirror test `j-0e2ae69b-25e4-45b7-b7c9`): host writes -88%, but distinct prefill KV 18.5M to 12.5M, pushes and recalls doubled, throughput level |
| Pushed sessions the prefill still holds | 1.2 to 2.2 (9% to 16% of its host pool) | host pressure reclaims copies of chip KV before it reaches the stamped victims | **yes** | a pushed session that returns within 100 s to 166 s needs a recall (1.8 s) |

The last row is the removable one. The change (branch `muse-main-pd-victims-first`, `9f7ee51b9d`, local): under
host pressure the prefill gives up the sessions a decode stores first, then copies of chip KV, then the oldest
host-only sessions. 8 unit tests; static stress pair and AgentX pair are running, verdict in 25.14.

**2. Larger host pools are a gain, replicated.** Prefill 72 to 80 GB a rank, decode default (63.9) to 88 (the
ceiling of a 900 GiB pod: 861 and 876 GiB used).

| Comparison | Control tok/s per chip | Pools 80 / 88 | Gain | Recomputed tokens | Cache read | p90 interactivity | First-token wait p90 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 72 lanes, other hour (`j-f0650ee1-1401-450b-883e` / `j-dcc89803-2743-469b-baa7`) | 35,101 | 37,620 | +7.2% | -52.1% | +0.47 pt | -0.5% | |
| 64 lanes, same hour (`j-03ff5554-03a3-49ee-bfbc` / `j-e0c28f94-4c66-4f74-8562`) | 37,040 | 38,731 | +4.6% | -39.1% | +0.20 pt | -1.6% | -22.8% |
| 72 lanes, same hour (`j-c41e2bff-127f-40f5-b7c1` / `j-06a90958-5d70-43d1-ad5e`) | 36,418 | 38,373 | +5.4% | -52.7% | +0.35 pt | -1.8% | -20.4% |
| decode pool 80 only, 72 lanes, same hour (`j-53b0f4b6-b6f7-4086-b4e4`) | 35,101 | 36,376 | +3.6% | -35.9% | +0.25 pt | -1.3% | |
| decode pool 80 only, 64 lanes, same hour (`j-605a580d-6b0e-44d6-a781`) | 37,040 | 38,496 | +3.9% | -18.7% | +0.13 pt | -3.1% | -29.2% |

Now the launcher default. The cache hit rate did not fall in any run. With these pools recomputes are 2.0M to
2.2M tokens a run, 8% of what the prefill computes, so at 64 to 72 lanes capacity is no longer the first limit.

**3. What the decode's host pool holds (the user's question on the extension).** Its working set (lanes x about
165K tokens) is the young end of its one eviction order; the sessions the prefill pushed are the old end.

| Run | Lanes | Decode pool (M tokens) | Working set and pushed sessions the prefill still holds | Sole copies (the extension) | Sole share of the decode's coldest tenth |
| --- | --- | --- | --- | --- | --- |
| `j-03ff5554-03a3-49ee-bfbc` | 64 | 13.2 (default) | 11.34 (83%) | 2.26 | 58% |
| `j-e0c28f94-4c66-4f74-8562` | 64 | 18.2 (88 GB) | 12.18 (69%) | 5.34 | 83% |
| `j-c41e2bff-127f-40f5-b7c1` | 72 | 13.2 (default) | 10.68 (85%) | 1.83 | 55% |
| `j-06a90958-5d70-43d1-ad5e` | 72 | 18.2 (88 GB) | 14.18 (76%) | 4.39 | 85% |

The offload is not a separate pool today: pushes land in the decode's HiCache host pool and tree and leave by
its order. The working set squeezes the extension at the default size and less at 88 GB. A floor for the
extension would come out of the working set: an evicted conversation costs a whole-context transfer (1 to 2 s
for 165K tokens) where the prefill still holds it, against about 13 s of prefill time for a recompute.

**4. Transfer times.** Recall 1.8 s (1.2 s of it the read), landing read 0.4 s, push 9.1 s to 12.3 s from offer
to settled: the decode acts on offers once every 16 scheduler iterations (`_CADENCE`), so the pusher sits at its
limit of 4 in flight (3.4 to 3.95 on average, about 0.35 pushes a second). A stamped stock of 1.2M to 2.2M
tokens is always waiting on the prefill, so pushes still keep ahead of eviction; the cadence costs push time,
not recomputes. Per request the wire is 0.67 s against 5.1 s of waiting for the decode to pre-allocate (25.12).

**5. Where the prefill's loop goes at 80 / 88 (64 lanes).** `evict_pool_shortfalls` 20.7%, `ack_wait` 19.1%,
`sync_wait` 14.8%, `load_back` 10.1%; 270M tokens written to host a run (181M of them synchronous), against
26.6M tokens computed. The write-back churn is now the prefill's largest cost; the change of item 1 lets it keep
1.2M to 2.2M more copies of chip KV, which is what avoids a write.

**6. Memory per rank.** Decode 110.4 GB = 88.0 pools + 12.0 transfer staging + 10.4 runtime; prefill 106.6 GB =
85.2 pools + 12.0 staging + 9.4 runtime. Halving the staging would give each pool 6 GB a rank (+7%), at the cost
of transfer slots; not tried.

**7. High interactivity (pools 72 / default, same tree).**

| Point | Chips | tok/s per chip | p90 interactivity | First-token wait mean (s) | `devjain-tp-best` line | Other aggregated sheets | My capped aggregated line |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1P:1D, 32 lanes, cap 4 (`j-9a0cb3b9-60da-4f1d-a214`) | 8 | 24,036 | 324.4 | 8.3 | +23.6% | +19.4% | -14.2% |
| 1P:2D, 56 lanes, cap 5 (`j-b6d3f53c-082d-4e5a-aa0d`) | 12 | 28,319 | 275.5 | 7.2 | +20.2% | +8.5% | -9.4% |
| 1P:1D, 64 lanes, cap 16, pools 80 / 88 (`j-e0c28f94-4c66-4f74-8562`) | 8 | 38,731 | 140.4 | 13.3 | +0.5% | +7.2% | -6.4% |

Above p90 270 the P/D points are above every aggregated sheet on the dashes and 9% to 14% under my own capped
aggregated runs of 2026-12-13. What limits them: at 1P:1D cap 4 the decode is short of arrivals 26% of the time
and the prefill is 60% busy; at 1P:2D cap 5 the prefill binds (2.2 requests/s) and the decodes run 3.5 of 5
rows. A cap-4 decode serves about 1.37 requests/s and a prefill 2.0 to 2.2, so 3 decodes for 2 prefills keeps
both sides busy: 2P:3D at cap 4 with 112 lanes is running (prediction 28.5K to 31.5K at p90 300 to 320, which
would be level with or above the capped aggregated line), with 1P:1D at 40 lanes beside it.

### 25.14 The eviction-order change is rejected end to end; two decodes per prefill put the high-interactivity points above the `exos-muse-spark-agg-knobs` sheet (2026-12-20, 11:59 UTC)

All runs: default cluster spot nodes, 2,700 s, slot change in. P/D numbers here are measured, one run each unless
a pair is named; every "against" figure compares with a reference read off a straight line between that
reference's two nearest measured points.

**1. The eviction-order change of 25.13 does not survive the replay.** Branch `muse-main-pd-victims-first`,
`9f7ee51b9d`. Checks before the replay: 8 unit tests; 239 unit files compared with the base, identical apart from
the 8 new tests; static stress over two pairs (0 failed requests, cached rounds served from cache, right answers
73.4% against 74.2% of 864, push and recall times within 5%). Same-hour AgentX pair, 1P:1D, 64 lanes, cap 16, pools
80 / 88: control `j-2667de84-3381-466e-8c5c`, change `j-24916d20-5216-4bad-8d79`.

| Metric | Control | Change | Gain |
| --- | --- | --- | --- |
| tok/s per chip | 38,103 | 37,656 | -1.2% |
| Requests per second | 1.997 | 1.882 | -5.8% |
| Interactivity p90 | 141.5 | 130.9 | -7.5% |
| Cache read | 96.79% | 96.92% | +0.13 pt |
| Recomputed tokens (M) | 2.10 | 2.51 | +19.5% |
| Recalled from the decode (M) | 48.5 | 66.2 | +36.5% |
| Pushes stored | 1,052 | 2,091 | +98.8% |
| Pushed tokens already on the decode (M) | 25.3 | 258.7 | +922.5% |
| Stamped stock on the prefill host | 1.52M | 3.38M | +122% |
| Host copies of chip KV on the prefill | 1.00M | 5.31M | +431% |
| Distinct KV on the prefill | 18.65M | 13.97M | -25.1% |
| Tokens written to the prefill's host (M) | 264.1 | 32.5 | -87.7% |
| Prefill cache waits (share of its loop) | 51.0% | 23.2% | -27.8 pt |

The stock the change was written to remove doubled. Taking stored sessions first means the reclaim of host copies
of chip KV is never reached, because the pusher refills the stock as soon as the host is short. The copies stay,
the prefill holds a quarter less distinct KV, and sessions shuttle: evicted, recalled at their next turn, pushed
again. That is the "keep copies" mirror of 25.13 reached from the other side. The prefill's cache waits halve and
its host writes fall 88%, but the decode pays for twice the landings and loses 7.5% of its p90 interactivity.
**Closed: the duplicate is removable in code and not worth removing.** The stock is the pusher's lead over
eviction.

**2. What the eviction counter says about the default.** Of 27.2M tokens the control's prefill evicted from host,
1.44M (5.3%) were sessions no decode held: lost for good, and up to two thirds of the 2.10M recomputed tokens. The
rest of the recomputes are sessions a decode stored and evicted later (20.2M tokens left the decode's host). A
push takes 9.02 s from offer to answer for a read of 0.35 s, because the decode acts on offers once per 16
scheduler iterations, and the prefill allows four pushes in flight. Next change (branch
`muse-main-pd-push-cadence`, `713c9a8fdf`, 5 unit tests): every 4 iterations. Static check
`j-dabd9fba-a141-4a2f-9bf7` is running; the replay pair follows.

**3. High interactivity: what one engine can do, measured.**

| Quantity | Value | From |
| --- | --- | --- |
| Prefill chip busy at 1.20 / 2.20 / 2.37 / 2.57 requests/s | 36% / 77% / 76% / 85% | `j-9a0cb3b9-60da-4f1d-a214`, `j-c30d9782-2a89-4f4a-921f`, `j-efbe1744-493d-43c3-8fad`, `j-ce73e1b8-752f-4ef4-803c` |
| One decode at cap 4, alone with a prefill / as one of two | 1.26 / 1.10 requests/s | `j-e9af3b02-0b50-4ad2-9a9a`, `j-c30d9782-2a89-4f4a-921f` |
| One decode at cap 5, alone | 1.27 requests/s | `j-7553851f-c06d-4288-8df3` |
| One decode at cap 6, alone / as one of two (prefill 85% busy) | 1.41 / 1.29 requests/s | `j-1251ba59-1ab8-44bc-9686`, `j-ce73e1b8-752f-4ef4-803c` |
| Megakernel step by requests in it (device log, mean) | 1: 4.5 ms, 2: 5.5, 4: 7.7, 6: 10.0, 8: 12.1, 16: 18.8 | `repro/stepvar.py`, item 5 |

- Cap 5 serves like cap 4 (1.27 requests/s against 1.26, and 1.41 at cap 6) at nearly the step of cap 6 (9.3 to
  9.5 ms against 10.0 to 10.4; item 5). Use caps 4, 6, 8, 12, 16.
- One prefill for one decode leaves the prefill's chips under half busy at caps 4 to 6; one for two brings them to
  76% to 85%. Three decodes hold the same 16 chips as two decodes and the filler pod of an odd layout, but a
  third decode at caps 4 to 6 would only find a full prefill.
- A lane that is not waiting in the server offers about 0.045 requests/s. Cap 4 at 80 lanes kept 40 requests
  waiting for a slot and bought first-token wait only; about 60 lanes is enough.

**4. The points and the three references.**

The user's target named `exos-muse-spark-agg-knobs` is a recipe; its sheet
`kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c` is on dash `d-98daa381-510e-4d1f-8641`: 42,507 at p90 106.6,
39,173 at 155.9, 26,791 at 260.9, 15,213 at 451.9, 9,140 at 554.9, 7,366 at 561.0 (4 chips; 32, 32, 16, 8, 4 and 1
lanes; first-token wait 6.4, 13.7, 3.3, 1.9, 1.5 and 0.8 s; measured 2026-12-16, 3,600 s). "Capped aggregated" is
my own runs of 2026-12-13 on gsc: the aggregated engine at 32 lanes with a small running cap and a long decode
interval, first-token wait 24 to 57 s.

| P/D point | Chips | tok/s per chip | p90 | First-token wait mean (s) | Against the sheet | Against `devjain-tp-best` | Against capped aggregated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1P:2D, cap 4, 80 lanes (`j-c30d9782-2a89-4f4a-921f`) | 12 | 30,283 | 304.8 | 27.1 | +25.5% | +43.6% | +3.7% |
| 1P:2D, cap 5, 68 lanes (`j-efbe1744-493d-43c3-8fad`) | 12 | 31,598 | 270.0 | 11.5 | +20.4% | +31.6% | +0.5% |
| 1P:2D, cap 6, 80 lanes (`j-ce73e1b8-752f-4ef4-803c`) | 12 | 33,275 | 246.2 | 18.6 | +16.7% | +26.3% | +2.6% |
| 1P:1D, cap 4, 32 lanes (`j-9a0cb3b9-60da-4f1d-a214`) | 8 | 24,036 | 324.4 | 8.3 | +4.8% | +23.6% | -14.2% |
| 1P:1D, cap 16, 64 lanes (`j-e0c28f94-4c66-4f74-8562`) | 8 | 38,731 | 140.4 | 13.7 | -3.7% | +0.5% | -6.4% |

- From p90 246 to 305 the 1P:2D points are 17% to 25% above the sheet, far outside the 3% run noise, and level
  with my capped aggregated runs (+0.5% to +3.7%, which is inside the noise and across clusters and a week, so it
  is "level", not "ahead").
- The price is the first-token wait: 11.5 to 27 s against the sheet's 3.3 s at its 16-lane point. The capped
  aggregated runs pay 24 to 57 s.
- At p90 140 the cap-16 point is 3.7% under the sheet.
- The cache hit rate: 96.82% to 96.90% at caps 4 and 5, 96.60% at cap 6 (-0.30 point, recomputes +29%: more
  sessions through one prefill).

**5. The far end, above p90 412, where the sheet has three points and P/D none.** The megakernel step per
request count, read from the device log of today's decodes (`repro/stepvar.py`; 4-token verify): 4.5 ms with one
request, 5.5 with two, 6.9 with three, 7.7 with four, 9.3 with five, 10.0 with six, 12.1 with eight, 15.5 with
twelve, 18.8 with sixteen; about 3.4 ms plus 1.0 ms a request up to eight. Around it at cap 4: fused draft step
0.62 ms, verify and commit 0.07 ms, device empty 1.07 ms a step. (An earlier version of this paragraph claimed a
floor near 10 ms below 16 rows from 2026-12-13 interactivity figures; those runs were on an older tree and short
of lanes. The device log is the measurement.) So one or two requests a decode should run at p50 450 to 525 with
4-token verify, more with 8-token verify (4.05 accepted tokens against 3.06). With 8-token verify the P/D decode
does not use the fused draft kernels (the profile enables them for 4-token verify only; the kernel supports blocks
of 8 for up to 8 requests), and at a 5 ms step the draft path weighs most. Running: a static accuracy pair with
the kernels off and on (`j-7300fd3a-8c88-4791-8b98`, `j-3e2f1d7e-755f-4715-996e`) and 1P:3D at cap 2 with 8-token
verify and 64 lanes (`j-a59565c8-ea03-4aa8-ab5c`); cap 1 is next.

**6. Open.** Replicates of the three 1P:2D points (each is one run); cap 8 (`j-4770e570-8072-463c-9dac`, where
the prefill should bind); the push-cadence replay pair; the draft kernels at 8-token verify; the separation of
the decode's pool into its own cache and the prefill's extension (the user's principle, 25.13 item 3).

### 25.15 The far end: caps 1 and 2 on three decodes with 8-token verify and the fused draft kernels; cap 8; refused pushes block the push places (2026-12-20, 15:01 UTC)

All runs: default cluster spot nodes, 2,700 s, slot change in, pools 80 / 88. P/D numbers are measured, one run each
unless a pair is named. "Against" figures compare with a reference read off a straight line between that
reference's two nearest measured points, except where a row says "measured points".

**1. The curve as measured today.**

| P/D point | Layout, lanes, cap, verify | tok/s per chip | p90 / p50 | First-token wait mean (s) | Against the `exos-muse-spark-agg-knobs` sheet | Against my capped aggregated runs | Against `devjain-tp-best` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `j-fc71c2a2-4221-47f7-b110` | 1P:1D, 64, cap 16, 4-token | 39,184 | 139.3 / 154.7 | 11.9 | -2.8% | -5.5% | +1.4% |
| `j-4770e570-8072-463c-9dac` | 1P:2D, 84, cap 8, 4-token | 34,071 | 214.1 / 244.1 | 16.7 | +5.5% | -2.5% | +11.9% |
| `j-ce73e1b8-752f-4ef4-803c` | 1P:2D, 80, cap 6, 4-token | 33,275 | 246.2 / 278.9 | 18.6 | +16.7% | +2.6% | +26.3% |
| `j-efbe1744-493d-43c3-8fad` | 1P:2D, 68, cap 5, 4-token | 31,598 | 270.0 / 306.6 | 11.5 | +20.4% | +0.5% | +31.6% |
| `j-c30d9782-2a89-4f4a-921f` | 1P:2D, 80, cap 4, 4-token | 30,283 | 304.8 / 352.1 | 27.1 | +25.5% | +3.7% | +43.6% |
| `j-49625bd5-7d71-4245-8c93` | 1P:3D, 88, cap 3, 8-token, kernels on | 24,950 | 338.1 / 394.6 | 22.7 | +12.8% | -8.8% | +36.4% |
| `j-a59565c8-ea03-4aa8-ab5c` | 1P:3D, 64, cap 2, 8-token, kernels off | 20,678 | 392.0 / 453.7 | 17.1 | +9.7% | -16.9% | no point there |
| `j-d5f5d189-46f0-41ec-ac3e` | 1P:3D, 64, cap 2, 8-token, kernels on | 22,079 | 433.1 / 512.9 | 13.0 | +35.0% | -5.4% | no point there |
| `j-448607f7-235c-43ab-8d63` | 1P:3D, 40, cap 1, 8-token, kernels on | 14,930 | 567.9 / 677.9 | 9.3 | +63.3% and +102.7% (measured points, see below) | -1.2% | no point there |

The cap-1 point lies beyond the sheet's last point, so no line is used: the sheet's two far points are 9,140 at
p90 554.9 (`j-0eaae7c2-789f-4045-95c0`, 4 lanes, first-token wait 1.5 s) and 7,366 at p90 561.0
(`j-6e2c9b9f-04b6-4f3f-9335`, 1 lane, 0.8 s), and the P/D point is above both on both axes. The sheet's runs
are on 4 chips with a first-token wait of 0.8 to 14 s; the P/D points are on 8 to 16 chips with 9 to 27 s. The two
rows marked "kernels on" use a setting whose accuracy at 256K is not settled (item 3). Zero failed requests in
every run; cache read 96.60% to 97.16%.

So P/D is above the sheet from p90 214 to p90 568 (+5.5% to +35%, and far more at the end where the aggregated
engine runs one to four lanes), 2.8% under it at p90 139, and against my own capped aggregated runs level from
p90 214 to 305 and at 568, and 5% to 17% under between.

**2. The decode step by request count, and what the fused draft kernels buy at 8-token verify.** Device log,
megakernel program per request count (`repro/stepvar.py`), 4-token verify: 4.5 ms at one request, 5.5 at two, 7.7
at four, 10.0 at six, 12.1 at eight, 15.5 at twelve, 18.8 at sixteen. At 8-token verify: 5.46 ms at one, 7.46 to
8.25 at two. Without the fused kernels the 8-token draft path launches a second megakernel program (0.9 to 1.3
ms) and five small ones, 7 launches a step; with them the draft is one program of 0.54 to 0.61 ms and the verify
one of 0.07 ms. At cap 2 on three decodes (two runs 100 minutes apart, not a same-hour pair): tok/s per chip
20,678 to 22,079 (+6.8%), requests/s +9.6%, p90 392.0 to 433.1 (+10.5%), with the decodes less full (64 lanes no
longer feed them: at cap 86.6% to 72.9%). At cap 1 the step is 6.34 ms wall for 4.05 tokens; the same decode
with 4-token verify would take about 5.4 to 5.6 ms for 3.06 tokens, so 8-token verify with the kernels is worth
about 13% to 16% there (estimate from measured step times, not run).

**3. Accuracy of the kernels at 8-token verify: not settled.** The check is two rounds of long prompts with
known answers at temperature 0, real acceptance; it is deterministic (a rerun returned the same answers), so the
sample is the number of prompts. 128K, 24 prompts, three cached rounds: 343 right of 432 with the kernels on
against 308 with them off (+8.1 points). 256K, 24 prompts: round 1 100 against 102 of 144, round 2 (cached) 89
against 102 of 144 (-9.0 points), both rounds 189 against 204 of 288 (-5.2 points); wrong among stated answers
22.5% against 21.2%. That pair meets the rule I wrote before it (within 6 points over both rounds), and its
cached round alone is 1.6 standard deviations low. The two draft paths lead the model down different text (the
draft decides which tokens are verified together); neither is shown better, and the 256K cached round is not
shown safe. A further 24 prompts are running (`j-0e5e2131-c1d2-4e0f-a423`, `j-bd5bab66-842f-45db-9202`) with a
rule on them alone. The profile is unchanged: 8-token verify keeps the unfused path.

*Update, 16:19 UTC.* The 24 new prompts are in: right answers 193 against 201 of 288 over both rounds (-2.8
points) and 94 against 97 of 144 in the cached round (-2.1 points), inside the rule written before the run (6
and 8 points). Over all 48 prompts at 256K: 382 against 402 of 576 (-3.5 points, 1.3 standard deviations). The
same data hold a control for the method: with the kernels off and nothing changed, two runs differ in 2 of 24
cached-round texts (99 right against 102), so a gap of a few answers is inside what the check resolves. A 128K
stress pair at cap 8 (`j-da194691-977a-4d6d-a335`, `j-0c080321-6bdf-4dc6-bbd6`): 335 against 320 right of 432,
output per request +19.0%; it ran at most five requests at once, so 40 rows of 8-token blocks is the largest
batch validated. All answers measured at 8-token verify, kernels on against off: 1,060 against 1,030 of 1,440.
No loss is shown. The profile change is committed locally (`17aba80adb`, branch `muse-main-pd-draft-q8`): the
kernels are on at 8-token verify for caps 1 to 5, and a larger cap keeps the unfused path.

**4. Decodes per prefill, by cap.** Prefill chip busy: 1P:2D 76.7% at cap 4, 75.8% at cap 5, 85.1% at cap 6,
90.4% at cap 8 (there the decodes run 5.7 of 8 rows and a second decode adds 2.4% tokens over cap 6: the prefill
binds); 1P:3D 63.0% to 67.2% at cap 2 and 45.9% at cap 1, where the decodes are at cap 97.5% of the phase. So
the far end wants more decodes per prefill: 1P:5D at cap 1 is running (`j-e687af02-7be9-4b45-a886`, 24 chips;
estimate +11% per chip). 1P:3D at cap 3 (`j-49625bd5-7d71-4245-8c93`, added to the table after this section was
written) gave 24,950 at p90 338.1, 4% under my predicted range: the megakernel step follows rows (requests times
verify width: 5.5 ms at 8 rows, 7.8 at 16, 10.3 at 24), so cap 3 at 8-token verify pays the step of cap 6 at
4-token verify, and with three such decodes the prefill is at its limit (2.58 requests/s, 94% busy while the
decodes wait). It lies 11% under a line between its measured neighbours (30,283 at 304.8 and 22,079 at 433.1):
8-token verify is the tool above p90 400, where the rows are few.

**5. The push cadence is neutral; refused pushes hold the prefill's push places.** Acting on pushed sessions
every 4 decode iterations instead of 16 (`713c9a8fdf`) passed its static check and did nothing in the replay
(same-hour pair `j-fc71c2a2-4221-47f7-b110` and `j-ccc33f81-9bb8-4bd5-8dbe`: tok/s per chip 39,184 to 38,719,
-1.2%; requests/s +0.6%; push time 8.2 to 8.1 s): not adopted, and my statement in 25.13 that the cadence makes
a push take 9 s was wrong. The counters of both engines (`repro/pushdead.py`, three runs) show where the time
is: of the four pushes the prefill allows in flight, 2.5 to 2.7 are pushes the decode has already refused (a tail
push whose prefix it dropped, 7% of pushes); the decode reads nothing of them, so the prefill's source
registration ends only at a native deadline about 100 s later, and the push keeps its place until then. All four
places are held that way in 29% to 36% of the samples, when no push can start; a stored push takes 2 to 3 s. Fix
`c9be7577fb` (branch `muse-main-pd-push-places`, local): a push every rank knows as refused leaves the count at
once and keeps its pins until the registration drains; eight unit tests. Its static check
(`j-47decee3-cb40-462c-84ff`) is running; the replay pair follows.

**6. Open.** The 48-prompt accuracy pair; 1P:3D at cap 3 and 1P:5D at cap 1; cap 2 with about 80 lanes; the
replay pair of the push-places fix; replicates of the frontier points (each is one run); the separation of the
decode's pool into its own cache and the prefill's extension (25.13 item 3, waiting for a choice of design).

### 25.16 More lanes park under the strict longest-prompt-first order; the sheet read in requests; a bound on overtaking (2026-12-20, 21:08 UTC)

Every number below is measured on the default cdk cluster (spot nodes, 45-minute timed phase, one run unless two
ids are given), 0 failed requests; reference lines are interpolated at the run's p90. "Capped aggregated" is my
own aggregated runs with a small running cap (gsc, 2026-12-13); "the sheet" is the six runs of recipe
`exos-muse-spark-agg-knobs`.

#### Points since 25.15 (all on the strict order)

| Run | Layout, cap, verify | Lanes | tok/s per chip | p90 / p50 | Requests per chip-second | Input a request | First-token wait median / mean / longest (s) | Lanes held by waits over 60 s | Against capped aggregated | Against the sheet |
|---|---|---|---|---|---|---|---|---|---|---|
| `j-6796fd31-43e0-463e-99cc` | 1P:1D, 16, 4 | 64 | 37,938 | 139.3 / 155.2 | 0.2460 | 153.1K | 3.6 / 13.9 / 586 | 14.9 (23%) | -8.5% | -5.9% (three controls today: -4.2%) |
| `j-f7b06a85-9268-40e8-bfaa` | 1P:1D, 12, 4 | 56 | 36,576 | 164.9 / 183.6 | 0.2266 | 160.3K | 3.0 / 10.9 / 331 | 9.8 (18%) | -7.8% | -4.0% |
| `j-ce73e1b8-752f-4ef4-803c`, `j-defff6b0-24ed-4af1-908f` | 1P:2D, 6, 4 | 80 | 33,275; 32,452 | 246.2; 245.2 | 0.2143; 0.2047 | 154.2K; 157.4K | 4.1 / 18.6 / 1,663; 3.9 / 20.3 / 1,473 | 38%; 43% | +1.3% (mean) | +15.0% (mean) |
| `j-9fe87ed9-805d-42a7-a277` | 1P:2D, 3, 4 | 60 | 27,050 | 346.9 / 385.9 | 0.1563 | 172.0K | 4.5 / 16.7 / 773 | 17.6 (29%) | +0.3% | +25.4% |
| `j-49625bd5-7d71-4245-8c93` | 1P:3D, 3, 8 | 88 | 24,950 | 338.1 / 394.6 | 0.1614 | 153.5K | 4.4 / 22.7 / 2,302 | 39.8 (45%) | -8.8% | +12.8% |
| `j-d5f5d189-46f0-41ec-ac3e` | 1P:3D, 2, 8 | 64 | 22,079 | 433.1 / 512.9 | 0.1382 | 158.6K | 4.1 / 13.0 / 754 | 12.9 (20%) | -5.4% | +35.0% |
| `j-88286878-250a-4f97-a919` | 1P:3D, 2, 8 | 84 | 24,038 | 422.3 / 494.2 | 0.1439 | 165.9K | 4.8 / 26.3 / 2,320 | 42.7 (51%) | +1.2% | +41.3% |
| `j-448607f7-235c-43ab-8d63` | 1P:3D, 1, 8 | 40 | 14,930 | 567.9 / 677.9 | 0.0937 | 158.3K | 3.1 / 9.3 / 629 | 4.5 (11%) | -1.2% | +102.7% |
| `j-e66f45be-26ba-46f3-978f` | 1P:3D, 1, 8 | 56 | 16,688 | 534.0 / 620.1 | 0.0958 | 173.2K | 4.6 / 23.7 / 1,973 | 25.0 (45%) | -5.8% | +60.9% |
| `j-e687af02-7be9-4b45-a886` | 1P:5D, 1, 8 | 68 | 15,078 | 554.6 / 660.8 | 0.0945 | 158.4K | 4.1 / 15.0 / 1,686 | 17.8 (26%) | -6.6% | +64.6% |

Cache read is 96.6% to 97.35% on all of them. The cap 6 point repeats within 2.5% in tok/s per chip (4.5% in
requests). The cap 12 decode compiles its own megakernel variants (the cap 16 archive is keyed on 64 rows): with
the decode pool at 88 GB a rank that cold compile took the pod to its 900 GiB limit and the first attempt was
killed; run at 84 with the archive saved for later runs.

#### What more lanes did, and what they did not

25.15 ended on "the decodes sit without a request 9% to 11% of the phase at caps 1 and 2, so the lever is lanes".
The two lane runs:

| Step | tok/s per chip | Requests | Input a request | Decode empty for lack of a request | Lanes held by waits over 60 s |
|---|---|---|---|---|---|
| cap 2, 64 -> 84 lanes | +8.9% | +4.1% | +4.6% | 8.9% -> 1.8% of the phase | 12.9 -> 42.7 |
| cap 1, 40 -> 56 lanes | +11.8% | +2.2% | +9.4% | 11.0% -> 9.9% to 11.4% | 4.5 -> 25.0 |

Half or more of each tok/s gain is the size of the requests served, and the added lanes are matched by lanes that
stopped: 20 lanes added at cap 2 with 30 more parked, 16 added at cap 1 with 20 more parked. Five decodes for one
prefill (1P:5D at cap 1) served no more requests a chip-second than three (0.0945 against 0.0937).

#### Why they park

Both engines run `schedule_policy lpf`: longest prompt first, which I added on 2026-12-14 (section 18) and which
orders the prefill's queue and the decode's pre-allocation and slot queues by prompt length. Nothing in it ages a
waiting request, so a short prompt waits for as long as longer ones keep arriving. In the cap 1 run at 56 lanes
137 requests (3.3%) waited over two minutes and account for 59% of all first-token waiting; 93 of them are a
conversation's first turn; the longest was a 603-token prompt with a 23-token answer that waited 1,973 s. The
median wait stays near 4 s in every run while the mean is 9 to 26 s: the tail is the tell. By prompt size at cap 2
with 84 lanes: under 30K, 126 s mean and 279 s at p90; 100K or more, 7 to 8 s mean.

Section 18 already said that this policy's tok/s gain at cap 16 is "the size of the requests served" (+12.4% tok/s
at +0.3% requests) and that it "needs aging before any further use"; I then ran every point since on it without
aging. With 16 slots the parked group drains every few minutes (0 to 25 lanes of 64); with one to three slots a
decode and 80 lanes or more it stays at 30 to 54 lanes for most of the phase.

Consequence for what this report has claimed: the far-end points carry both a third to a half of their lanes
parked and a selection of long prompts. Their tok/s per chip is what was measured, but it is not what the same
engines would sustain while serving every lane.

#### The sheet in requests

| Sheet run | Lanes (4 chips) | tok/s per chip | p90 | Requests per chip-second | Input a request | First-token wait mean |
|---|---|---|---|---|---|---|
| `j-b74eb8f5-2721-4bda-a7ac` | 32 | 42,507 | 106.6 | 0.2581 | 163.7K | 6.4 s |
| `j-6b763906-cc40-40b4-aa48` | 32 | 39,173 | 155.9 | 0.2363 | 164.8K | 13.7 s |
| `j-61f293c0-bccb-4dcd-b3eb` | 16 | 26,791 | 260.9 | 0.1743 | 152.7K | 3.3 s |
| `j-c6252b0d-9f82-4e97-8d0b` | 8 | 15,213 | 451.9 | 0.0957 | 157.8K | 1.9 s |
| `j-0eaae7c2-789f-4045-95c0` | 4 | 9,140 | 554.9 | 0.0480 | 189.2K | 1.5 s |
| `j-6e2c9b9f-04b6-4f3f-9335` | 1 | 7,366 | 561.0 | 0.0226 | 324.5K | 0.8 s |

- **Above p90 260 the sheet is a light-load line** (1 to 8 lanes on 4 chips, first token in under 2 s): it shows
  the interactivity of a nearly idle engine, not the most an aggregated engine serves at that interactivity. P/D at
  +41% to +103% over it is a comparison with idle capacity. The bar at that end is the capped aggregated line,
  against which P/D is between -8.8% and +3.7% (and those P/D points wait 9 to 26 s for a first token).
- **At the high-throughput end P/D serves as many requests a chip-second as the sheet** (sheet interpolated):
  cap 16 at p90 139.3, 0.2460 against 0.2436 (+1.0%); cap 12 at p90 164.9, 0.2266 against 0.2310 (-1.9%). The 4%
  to 6% deficit in tok/s per chip is request size: the sheet's 32 lanes replay requests of 164K input tokens, our
  56 to 64 lanes 153K to 160K (section 16: a larger setup gets shorter requests), and that is with the strict order
  already lifting ours.

#### A bound on overtaking

Branch `muse-main-pd-lpf-yield`, commit `162ba5de31` (local): a prompt runs ahead of an earlier arrival only if it
is longer by more than `lpf_yield_tokens_per_arrival` tokens (a server argument, default 4096; 0 is the strict
order) for each request that arrived in between. A prompt of n tokens is then passed only by requests among the
next (longest prompt - n) / yield arrivals. The rank is `arrival_seq * yield - prompt length`, with `arrival_seq`
stamped once at the scheduler's intake and kept through a retraction: no clock and no cache state, so the ranks of a
TP group still order a shared queue the same. Unit tests: six new ones (they fail on the unchanged source); the two
scheduler test files and the server-argument tests fail only where the unchanged tree fails.

Runs in flight (predictions in MAIN_PORT.md, 20:17 and 20:38 UTC): cap 16 at 64 lanes with the bound and its
same-hour strict control on the same tree (`j-b28a2421-90d8-4838-84de`, `j-2de5070e-3d7e-48ad-a919`); cap 2 on three
decodes at 84 lanes with the bound and with first come first served (`j-66054d4c-d011-4f38-8c25`,
`j-814766f0-1204-4561-af11`). Results follow in 25.17.

#### Refused pushes: closed

25.15 left open whether freeing the push places that refused pushes hold would help. Measured: a same-hour AgentX
pair at 1P:1D cap 16 (`j-6796fd31-43e0-463e-99cc` against `j-cc60e5ec-2dd9-446d-83d7`) gave 37,938 against 37,947
tok/s per chip (+0.0%), requests -0.6%, recomputed tokens +17.5% (my falsifier). The blocked places cost nothing
because nothing left the prefill's host without the decode holding it (0.00M tokens in the control). Not adopted;
the push path is closed as a throughput lever at this layout.

### 25.17 A faster decode kernel with the shipped draft; what caps throughput at 1P:1D; the PP8 prefill with the decode-DRAM offload (2026-12-21, 16:45 UTC)

Measured on three clusters, named with each table: nap (`n*`, `h*` runs), the bookings on `bodaborg-tpu7x-gsc-phx` (`w1*` to `w3*`) and the
default cdk cluster (job ids). 45-minute timed phase unless said, 0 failed requests unless said. Numbers are not compared across clusters
except where the text says "rough". "The sheet" is the six runs of `exos-muse-spark-agg-knobs` (42,507 at p90 106.6, 39,173 at 155.9, 26,791 at
260.9, 15,213 at 451.9; 4 chips, fp8 draft), interpolated at the run's p90. From this section on every run uses the draft at its shipped
precision (bf16), which the InferenceX rule requires (`CONTRIBUTING.md`, "Draft-model precision"); our fused draft kernels need an fp8 draft,
so the draft runs unfused here.

#### Decode kernel: PR 3020 up to commit 16 is the choice

| Kernel | Speed at 1P:1D cap 16, 64 lanes (two same-hour pairs, phx) | 130K-prompt check, right of 576 | GSM8K |
|---|---|---|---|
| Ours (`162ba5de31`) | 36,119 tok/s per chip, 0.2408 requests per chip-s, p90 131.9 (`w3sa0`, `w3sa0b`) | 84.4%, 85.9% | 97.42% |
| PR 3020 up to `8801f9dbf9` (`910da546cb`) | 38,025, 0.2557, 141.6 (`w3k16`, `w3k16b`): **+5.3%, +6.2%, +7.4%** | 80.9%, 82.1%, 81.8% | 97.58% at 1,200 (8 tokens) |
| PR 3020 head (`e5ba3844df`) | 39,397 at 146.5 on nap against 36,200 at 133.9: +8.8%, +9.4% | **67.9%, 68.8%, 65.6%** | 97.57% |

- The head answers long prompts wrong (paired t -5.5 to -6.1; the gap is there before anything is cached); GSM8K cannot see it. It is out. One
  head run also stopped decoding with 16 running (`w2tp16`).
- Commit 16 is about 3 points under ours on the long-prompt check in three runs, inside the 5-point rule; replicates of the speed pair agree
  within 0.6%.

#### Points with the shipped draft and commit 16

| Run | Cluster | Layout, cap, lanes, verify | tok/s per chip | Requests per chip-s | p90 / p50 | First-token wait (s) | Against the sheet |
|---|---|---|---|---|---|---|---|
| `h5c32l64` | nap | 1P:1D, 32, 64, 4 | 38,119 | 0.2843 | 88.4 / 100.9 | 6.4 | below the sheet's range (42,507 at 106.6) |
| `h5c24l64` | nap | 1P:1D, 24, 64, 4 | 38,369 | 0.2735 | 107.5 / 122.0 | 8.8 | -9.6% |
| `h5c20l64` | nap | 1P:1D, 20, 64, 4 | 37,783 | 0.2611 | 117.4 / 133.2 | 10.6 | -9.6% |
| `w3k16`, `w3k16b` | phx | 1P:1D, 16, 64, 4 | 38,056; 37,993 | 0.2564; 0.2549 | 141.9; 141.2 | 12.4; 12.8 | -5.3% |
| `j-2b1d28d3-58dd-46a3-8c5c` | default | 1P:1D, 16, 64, 4 | 37,359 | 0.2520 | 141.5 / 160.6 | 13.0 | -6.9% |
| `w2kc14` | phx | 1P:1D, 14, 60, 4 | 36,855 | 0.2365 | 150.1 / 169.2 | 12.4 | -6.8% |
| `j-6e6805e0-75ca-444b-8896` | default | 1P:1D, 12, 56, 4 | 36,746 | 0.2348 | 171.8 / 188.9 | 9.9 | -1.5% |
| `w2kc12` | phx | 1P:1D, 12, 56, 4 | 36,022 | 0.2309 | 169.9 / 188.1 | 10.1 | -4.0% |
| `w2kp2d3` | phx | 2P:3D, 16, 144, 4 (20 chips) | 32,077 | 0.2498 | 157.2 / 210.4 | 12.2 | -17.9% in tokens; requests equal 1P:1D |
| `w3kd8`; `w2kd8` | phx | 1P:2D, 8, 84, 4 | 29,159; 25,971 | 0.2058; 0.1833 | 207.2; 209.7 | 24.5; 26.6 | -12.0%; -21% |
| `w2kd6b` | phx | 1P:2D, 6, 68, 4 | 31,336 | 0.2109 | 242.5 / 271.2 | 12.1 | +8.2% |
| `w2kd4`; `w3kd4q8` | phx | 1P:2D, 4, 64, 4; 8 | 28,543; 27,655 | 0.1738; 0.1698 | 274.6; 282.7 | 15.0; 16.3 | +9.9%; +8.6% |
| `w3kd2q8` | phx | 1P:3D, 2, 64, 8 | 21,876 | 0.1328 | 403.5 / 462.4 | 13.3 | +20.5% |

- Against yesterday's points with the fp8 draft and its fused kernels, same cluster: cap 16 -0.6% tok/s, +1.7% p90 (`j-b28a2421-90d8-4838-84de`);
  cap 12 +0.5%, +4.2% (`j-f7b06a85-9268-40e8-bfaa`). The kernel pays for the slower draft; the curve stays where it was, with a compliant draft.
- 1P:2D at cap 8 with 84 lanes is too noisy to place (25,971 and 29,159 from the same setting): 84 lanes is past what one prefill carries.
- Caps 1 and 2 lose most without the fused draft: cap 1 measured p90 471 on the head kernel against 568 with the fp8 fused kernels.

#### What caps throughput at 1P:1D: the prefill passes about 300K prompt tokens a second

| Run (nap, same hour) | Cap | Requests per chip-s | Input a request | Input tok/s through the prefill | Decode running, at cap | Prefill idle |
|---|---|---|---|---|---|---|
| `h5c16l64` | 16 | 0.2557 | 147.6K | 302K | 12.8 of 16, 63% | 1.0 s a minute |
| `h5c20l64` | 20 | 0.2611 (+2.1%) | 143.6K | 300K | 14.3 of 20, 48% | 0.8 |
| `h5c24l64` | 24 | 0.2735 (+7.0%) | 139.3K | 305K | | |
| `h5c32l64` | 32 | 0.2843 (+11.2%) | 133.1K | 303K | 18.3 of 32, 16% | 0.9 |

- A larger cap buys requests, not tokens: the added requests are shorter, and the product stays at 300K to 305K. I predicted 39K to 41K tok/s per
  chip for caps 20 and 24 twice and was wrong twice.
- More lanes do not help: 72 lanes gave 36,475 and 37,495, and once locked up (`w2k16l72`: the decode's chip pool 99% full, 80% of it reserved
  for requests in transfer, 3 running, transfers timing out for nine minutes). 56 lanes at cap 32 gave 36,660 at p90 96.0 with a 2.8 s wait.
- Of the prefill loop at 64 lanes, 14 s a minute wait to free chip memory and 7 s load back: 64 lanes hold 9.5M tokens, its chips 6.18M, and
  41% of reused tokens come from host. Removing that is worth at most the device's idle share, about +19% (estimate, from the 84% busy measured
  on 2026-12-20). Beyond it only a faster prefill forward moves the ceiling.
- So against the sheet the gap is at the high-throughput end (-10% at p90 107 to 117, -5% to -7% at 140 to 150), and its cause is on the
  prefill side. From p90 240 up, P/D is above the sheet (+8% to +20%).

#### Ruled out today

| Idea | Result | Verdict |
|---|---|---|
| 8-token verify at cap 16 (`nsa1q8` against `nsa1`) | requests -5.2%, p90 -9.0% | 4 tokens at high caps |
| Host-overhead PRs #2878, #2945 on the decode kernel (`h2c16ha`, `h2c16hb` against `h2c16a`, `h2c16b`) | -0.8% tok/s, +0.7% p90 | no gain at cap 16; #2763 was already in |
| Keeping one sliding window every 32K tokens of a path (`fcf4094153`) | targeted test: recompute -18%, reuse 2.2x, accuracy level; AgentX: +0.5% tok/s at 1P:1D, -1.0% (requests -5.0%) at 1P:2D | correct, no AgentX gain shown; not adopted |
| The decode computing short follow-up turns itself | queue model: loses to a larger cap at every setting | not built |
| Caps 20 to 32, 72 to 84 lanes | above | closed for tokens |

#### PP8 prefill with the decode-DRAM offload

The offload refused a pipeline prefill on this tree. Ported from the November branch (`muse-main-pd-pp-offload` @ `137f1df334`, local): stages vote
through the pipeline's consensus store, the decode keeps one host store per prefill stage apart from its own HiCache, the draft's pools move with
the stage that runs the draft, a branch is pushed at its final length with one window every 32K, a recall slower than the modelled recompute is
not waited for. Four faults showed only on devices, each a test stand-in that differed from the real object: an empty consensus arrives as a
list; the store-setup message left out the draft's window pool, so every push was declined; the decode's queues iterate requests, not entries;
the recompute estimate priced a prefix by its last chunk.

| Check | Run | Result |
|---|---|---|
| Stored and recalled | `nppoffkv7` (24 x 130K, 4 rounds, prefill memory capped) | 24 of 24 pushes stored; 72 of 72 offers pulled; 9,381,888 tokens used (100%); pull 285 ms mean; cached rounds 4 s a prompt against 26 s |
| Accuracy | `nppoffkv6`, `nppoffkv7` | 81.8%, 79.2% right against 80.9% to 82.1% for the same kernel on the SP+EP prefill; cached rounds 5 to 6 points under round 1 in both (byte check `nppoffbyte` pending) |
| GSM8K | `nppoffgsm3` | 97.50% |
| AgentX, 1P:2D cap 8, 84 lanes, same hour | `w3ppd8` against `w3kd8` | 7,891 against 29,159 tok/s per chip (-73%); first-token wait 134.9 s against 24.5 s; 2,419 pushes stored, 332 recalls of 84.7M tokens, 98% used |
| Same layout with nothing stored | `npp8c8`, `h5ppd8` | never finished warm-up |

- The offload works under load and is what lets this layout run at all. PP8 is slow for another reason: it found 86.6% of its prompt tokens
  (SP+EP: 96.6%), and 80% of what it computed came from 89 requests that missed more than 50K tokens each, the largest fully cold at 600K to
  780K. Its reach is about 31M tokens (2.8M on chips, 10.6M host, 8.9M in each decode's store) against 55M; 381M tokens were pushed through the
  stores, which keep what came last. While a giant is computed, every pipeline step carries it alone and the turns behind it wait.
- Next for PP8: the chip pool (2.8M against 6.18M tokens for the same KV per core), what the store keeps, and a bound on how long one prompt
  holds the pipeline. Runs need about 135 minutes, so not on nap.

#### In progress

- Fused draft kernels on the bf16 draft (`muse-main-pd-draft-bf16` @ `d8e228c05f`): GSM8K 97.73%, accept length unchanged, draft device time
  1.05 ms a step against 1.73 ms unfused at 16 running (same load), long-prompt check 85.9% right. About 3% of a step at cap 16 and more at
  small caps (estimate). A parity question on a 4-token request is open.
- Dash: sheet `alisachen-muse-tpu7x-pd-k16-bf16draft` on `d-98daa381-510e-4d1f-8641` holds the two default-cluster points; phx and nap runs are
  not in the cdk database.

### 25.18 The shipped draft runs fused: P/D is above the sheet from p90 180 up; the prefill is not the limit at 64 lanes (2026-12-22, 00:40 UTC)

Same conventions as 25.17. Every run here: commit-16 decode kernel (`910da546cb`), draft at its shipped precision (bf16), SP+EP prefill with the
decode-DRAM offload. "Fused" adds the DFlash2 draft kernels reading bf16 weights (`muse-main-pd-draft-bf16` @ `d8e228c05f`, local): the same
fused programs as before with bf16 tiles, chosen by the draft's dtype, no new switch, no change to the draft's weights.

#### Two statements of 25.17 are withdrawn

| Statement in 25.17 | What the measurement says |
|---|---|
| "Commit 16 is about 3 points under ours on the long-prompt check" | Those runs used the fp8 fused draft (the check passed no draft setting). With the bf16 draft in every arm commit 16 is level with ours: 81.9%, 84.0% against 80.4%, 82.5% (576 answers a run). |
| "What caps throughput at 1P:1D: the prefill passes about 300K prompt tokens a second"; "more lanes do not help" | The prefill is not backlogged at 64 lanes (below). The 300K is what 64 lanes ask for, not what the prefill can pass. The lane runs that lost were at caps 16 to 24 and on other kernels. |

#### Long-prompt accuracy with the shipped draft (nap, 24 prompts of 130K edited part-way, 4 rounds, paired by prompt)

| Decode kernel | Draft | Right of 576 | Wrong of stated | Difference of 6 against the reference (t) |
|---|---|---|---|---|
| Ours | bf16, unfused | 80.4%, 82.5% | 9.0%, 10.9% | -0.24 (-1.2), -0.11 (-0.7) |
| Commit 16 | bf16, unfused | 81.9%, 84.0% | 10.1%, 9.4% | -0.15 (-0.9), -0.02 (-0.2) |
| Commit 16 | bf16, fused | 86.5%, 85.9% | 9.3%, 9.7% | +0.12 (+1.3), +0.09 (+0.8) |
| PR 3020 head | bf16, unfused | 67.7% | 18.1% | -1.00 (-5.3) |

GSM8K with the fused bf16 draft: 97.73% at 4-token verify, 97.57% at 8. The head's error is the kernel's, not the draft's.

#### Fused against unfused, same hour (nap, 45 minutes, measured)

| Layout, cap, lanes, verify | Unfused: tok/s per chip, p90 | Fused: tok/s per chip, p90 | Gain: tok/s, requests, p90 | Fused against the sheet at its p90 (interpolated) |
|---|---|---|---|---|
| 1P:1D, 16, 64, 4 (30 min) | 37,701, 143.1 (`d16u`) | 38,750, 151.0 (`d16fa`, `d16fb`) | +2.8%, +4.4%, +5.5% | -1.9% |
| 1P:1D, 12, 56, 4 | 36,264, 169.8 (`d12u`) | 38,341, 180.0 (`d12f`) | +5.7%, +6.7%, +6.0% | +5.5% |
| 1P:2D, 8, 72, 4 | no control | 33,589, 227.5 (`d8f`) | | +9.3% |
| 1P:2D, 6, 68, 4 | 31,668, 242.9 (`d6u`) | 33,390, 259.9 (`d6f`) | +5.4%, +4.6%, +7.0% | +24.1% |
| 1P:2D, 4, 64, 4 | 27,361; 28,201, 279.6; 280.6 (`d4u`, `d4ub`) | 30,746; 30,606, 318.4; 322.7 (`d4f`, `d4fb`) | +10.4%, +14.0%, +14.4% (two pairs) | +32.8% |
| 1P:3D, 2, 64, 8 | 21,950, 406.5 (`d2u8b`) | 23,116, 456.5 (`d2f8`) | +5.3%, +9.2%, +12.3% | +54.7% |
| 1P:3D, 1, 40, 8 | 13,041, 473.5 (`d1u8b`) | 14,504, 579.3 (`d1f8`) | +11.2%, +14.7%, +22.3% | past the sheet's last point (7,366 at 561.0); 14,504 is twice that |

- One pair a setting except cap 4 (two): the sign is the same on all three metrics in every pair; sizes are single-pair estimates.
- On the default cdk cluster (recorded, on the dash): `j-471b8079-9af7-4fc3-aac7`, 1P:1D cap 16, 64 lanes, fused: **39,070 tok/s per chip**, 0.2644
  requests per chip-s, p90 / p50 148.7 / 167.9, first-token wait 11.8 s. Against the best earlier dash point at this cap (`j-b28a2421-90d8-4838-84de`,
  fp8 draft): +3.9% tok/s, +6.8% p90. Against the sheet at 148.7: -1.5%.
- Where P/D stands against the sheet with a compliant draft: above from p90 180 up (+5% to +55%), 1.5% to 1.9% under at 149 to 151, and without a
  measured fused point below p90 140, where 25.17's unfused runs were 10% under.

#### Where the 64 lanes are (`repro/pfgaps.py`, `repro/lanebudget.py`; one run each, measured from batch lines and device events)

| Time-weighted lanes | Cap 16 (`j-471b8079-9af7-4fc3-aac7`) | Cap 32 (`h5c32l64`) |
|---|---|---|
| Between requests, on the client | 26.2 | 27.6 |
| Prefill waiting queue | 4.1 | 3.4 |
| Waiting for the decode's pre-allocation | 5.0 | 5.0 |
| Transfer in flight | 2.3 | 2.1 |
| Decode queue | 11.3 | 1.6 |
| Streaming | 13.0 | 21.9 |

| Prefill's first chip | Cap 16 | Cap 32 |
|---|---|---|
| Forward running | 64.3% | 66.1% |
| Idle with a request waiting, next batch loads from host | 8.8% | 7.3% |
| Idle with a request waiting, no host load | 0.3% | 0.4% |
| Idle with nothing known waiting | 26.1% | 23.7% |
| Waiting queue empty | 52% of the time | 51% |

- The prefill's device runs two thirds of the time and has nothing waiting half the time. Eviction for new pages does not idle it. The one wait with
  a request queued is the load from host of the batch that was picked: removing it is worth about 2% (estimate), and deferring such loads lost 3% on
  2026-12-13. No prefill change follows.
- At cap 32 nothing server-side is full: 22 of 32 decode rows run, 5 lanes wait for pre-allocation, 28 are on the client between turns. The setting
  not yet measured is cap 24 to 32 with more lanes and more transfer slots on this kernel and draft; it is running (`n32l64`, `n32l72`, `n32l80`,
  `n32l64m20`, `n32l72m20`, `n24l72` on nap; recorded caps 20, 24, 32 on `bodaborg-tpu7x-cdk`).
- Bound with today's engines (estimate): a decode at cap 32 passes about 94K tok/s per chip of its own and a prefill about 75K when fed; balanced,
  that is about 41.7K per chip against 39.1K measured at 1:1 and the sheet's best 42,507.

#### PP8 prefill with the decode-DRAM offload: why it missed, and the change under test

| Evidence from `w3ppd8` (25.17's AgentX run) | |
|---|---|
| Tokens the stores were offered that the prefill still held | 108.5M of 154.6M (70%): the stores mostly held copies |
| Admissions missing more than 50K tokens | 93, with 80% of what was computed; 69 of them stored and evicted from the store before the session returned |
| Stores at the end | all 272 window slots used at 71% of the pages: the windows, not the pages, were the limit |
| Steps carrying one sequence | 96% of 25,930 |

Changes on `muse-main-pd-pp-reach` @ `6b4983d2c0` (local): only the cold end of the prefill's host pool is pushed; a request takes its branch back
and the store evicts that first; one window a 32K stretch; short turns join the step of a prompt prefilled in chunks.

| Check | Result |
|---|---|
| Replay of `w3ppd8`'s arrivals through the real store classes (`repro/reach_sim.py`) | found 85.8% (run: 86.6%) to 94.8%; requests missing more than 50K: 149 to 42 (prediction, not a run) |
| Forced recall, `rkv2n` | 70 of 70 pushes stored, 8.3M recalled tokens all used; 8 of 72 cached requests computed again |
| Forced recall after the lead went to half the pool, `rkv4n` | 89 of 89 pushes stored, 72 of 72 offers pulled, 9.4M recalled tokens used, none computed again; answers not scored (credentials expired before the client log was read) |
| AgentX pair, 1P:1D cap 16, 64 lanes | running: `j-48bb30e9-a5b9-4884-8e7d` (new) against `j-e6d06fbe-c007-482e-b648` (before the changes) |

Predictions for the pair, written before it: found 94% or more against about 90%; tok/s per chip +15% or more. Falsifiers: found within 1 point, or
throughput within 3%. Even at +15% the PP8 prefill stays far under the SP+EP prefill in AgentX (25.17: a quarter); it needs reach (per-stage host
budget, a layer partition that frees stage 7's chip memory) before its faster forward counts.

### 25.19 The recorded frontier with the shipped draft fused; the PP8 prefill gives half, and why: giant recomputes, a decode without its draft kernels, and an offload that holds the wrong sessions (2026-12-22, 07:10 UTC)

**The SP+EP frontier as recorded.** One run a point, all measured, commit-16 decode kernel with the fused draft kernels on the shipped bf16
draft, SP+EP prefill with the decode-DRAM offload. "Sheet" is the aggregated sheet `kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c`
interpolated between its two neighbouring points at the same p90 (an interpolation, not a run). The cap 16 point ran on the default cluster,
the others on us-west8: the points are not a same-cluster comparison with each other.

| Layout | Cap | Job | Tok/s per chip | p90 interactivity | Sheet at that p90 | P/D against the sheet |
|---|---|---|---|---|---|---|
| 1P:1D | 32 | `j-950b928a-5763-4ccb-9fcf` | 37,983 | 88.5 | outside the sheet (below its lowest p90, 106.6) | n/a |
| 1P:1D | 24 | `j-cd30f37c-71c0-4c16-92f5` | 38,662 | 106.8 | 42,493 | -9.0% |
| 1P:1D | 20 | `j-efe2a7fe-0e1e-42b7-8636` | 38,192 | 119.2 | 41,655 | -8.3% |
| 1P:1D | 16 | `j-471b8079-9af7-4fc3-aac7` | 39,070 | 148.7 | 39,660 | -1.5% |
| 1P:1D | 12 | `j-f2cacc68-614b-4543-9c8b` | 37,859 | 180.6 | 36,260 | +4.4% |
| 1P:2D | 8 | `j-030bf46f-19c5-4633-bb2c` | 33,927 | 226.4 | 30,859 | +9.9% |
| 1P:2D | 6 | `j-a6004413-ebed-4137-8a17` | 32,949 | 259.8 | 26,921 | +22.4% |
| 1P:2D | 4 | `j-7623f97a-087f-4e71-adff` | 30,048 | 317.1 | 23,384 | +28.5% |
| 1P:3D | 2 | `j-cc141baa-de18-4a47-9531` | 23,151 | 453.4 | 15,125 | +53.1% |
| 1P:3D | 1 | `j-01b05a13-f7ae-4a80-9605` | 13,916 | 566.7 | outside the sheet (above its highest, 561.0) | n/a |

P/D is under the sheet below p90 150, level with it at 150 and above it from 180 up, by more the further right. Dash
`d-98daa381-510e-4d1f-8641` now shows P/D as two sheets, by prefill kind: `alisachen-muse-tpu7x-pd-frontier-spep-prefill` and
`alisachen-muse-tpu7x-pd-frontier-pp8-prefill`.

**A limit on long transfers at cap 32** (us-west8, same hour, one pair: sign only). The launcher never set the decode's limit on long
transfers, so long prompts could take all 12 transfer slots. With the limit at 3 (`j-7ba7c85e-960b-429d-afb2` against
`j-a1212756-7c0d-4836-9bd3`): tok/s per chip 37,587 to 38,758 (+3.1%), requests 5,999 to 6,316 (+5.3%), TTFT mean 7.6 to 5.2 s, rows running
21.6 to 23.1. The predicted mechanism (pool-full time 17% to under 8%) did not show (18.6% to 16.9%), so the gain is not explained yet; a second
pair is running.

**The PP8 prefill gives half: 19,479 tok/s per chip against 38K to 39K at 1P:1D, cap 16, 64 lanes** (`j-800d0436-cc0f-4c98-9454`, us-west8).

| | PP8 prefill | SP+EP prefill | Kind |
|---|---|---|---|
| Kernel alone, new tokens/s at context 0 | 88.4K | about 37K | measured (`j-b7f35e1b-8e34-4971-ad4b`; SP+EP from section 14.4) |
| Kernel alone, 4,096 rows behind 150K cached | 25.5K | 19.8K | measured / interpolated |
| In the run: devices with a forward in flight | 89.0% | 62.8% to 78.2% | measured (`repro/ppbusy.py`) |
| In the run: new tokens per busy second | 19.6K | 16.9K to 19.1K | measured |
| In the run: new tokens computed per request | 16.0K | 5.1K to 5.6K | measured |
| Requests missing more than 50K tokens | 4.3% of requests, 199K tokens each | 1.4% to 1.5%, 105K each | measured (client counts) |
| Prompt tokens found | 88.7% | 96.3% to 96.7% | measured |

The kernel's 1.3x to 2.3x becomes 1.03x to 1.15x in the run because the work shifts to recomputing whole long prompts at deep context, and it
computes 3.1 times the tokens a request. Each giant recompute takes 8.5 s of the whole pipeline; a regular turn 0.12 s. Capacity (estimate,
from a kernel fit that reproduces the run's forward time within 4 points): requests/s = 0.76 / (0.12 + g x 8.5), g = giants per admission:
1.2 at the measured 6.2 per 100 (run: 1.09), 2.0 to 2.4 at 2.3 to 3.0 per 100, 3.1 at SP+EP's 1.45, 3.7 at 1.0. The SP+EP prefill saturates at
an estimated 3.2 to 3.4 and is never the limit at one or two decodes today.

**Why PP8 misses: the offload behind it holds the wrong sessions** (audit of the same run, prefill and decode traces joined by push,
session and request; `repro/offaudit.py`; measured).

| | |
|---|---|
| Pushes begun / stored | 1,867 / 1,807 (58 failed to register, 2 declined) |
| Store | 7.48M tokens, full all phase; 192.6M tokens written into it (4.1 times what the prefill computed); rewritten every 106 s |
| Host drops on the prefill | 50.6M tokens; the store still held a copy of 38% at the drop |
| The prefill's own record at those drops | "stored" for 912 of 927: it is never told what the store evicts |
| Offers to 2,967 returning requests | 1,263, of which 1,243 added nothing (the prefill still held as much) |
| Pulls | 20, all found at admission, 2.0 s each |
| Requests missing more than 50K | 183 (37.5M tokens): 143 pushed, stored and evicted by the store before the return (89% of the tokens); 33 new prompts; 5 pages held without their window; 2 other |

Bytes and mechanics are right (byte check of the fix tree `j-bf32f86d-5edb-44c1-bede`: 26,367 pages verified, 0 mismatched; recalled rounds
80.6% to 82.6% right against 74.3% computed). The policy is wrong: every finished turn was pushed 13 s after it ended, so the store was a
rolling copy of the host and evicted a session (93 s after its push) before the host did (113 s); the session returned at 309 s.

**Two more causes, on the decode.** Behind a PP8 prefill the decode ran without the fused draft kernels, because the recipe applied them
only when the prefill was not PP (the draft KV pool is bf16 there): 128.5 tok/s a row at 16 rows against 158.2 behind SP+EP, 256 against 409
at 1 to 4 rows; its device was empty 33.5% of the time against 4.3%. And the PP runs gave the decode 24 transfer slots: requests in transfer
held 53.9% of its chip pool (16.8% behind SP+EP).

**State of the fixes.** A: push only what is about to leave the host (`muse-main-pd-pp-budget` @ 240c24ee9b); replay 93.8% to 94.6% found at
the default, 95.3% to 95.5% with a shorter lead and a 57 GB store (predictions); live trio `j-122c1705-c700-485c-ae12` (control),
`j-e3507635-00ba-4475-8d64`, `j-65bbe02d-aa29-4905-839f` and a forced recall without the byte check `j-a4952523-51f3-4b5a-9cfa` are queued.
B: fused draft kernels reading the bf16 pool (`muse-main-pd-pp-draftk` @ a217153ba9), unit tests pass, device and accuracy gates next.
C: configuration (slots, lanes, caps, chunk target) after A and B.

**Where PP8 can pass SP+EP (estimate).** At 1P:1D the decode is the limit for SP+EP, so a fixed PP8 can tie there. A point above the curve
needs a layout where the prefill is the limit, 1P:2D at caps 8 to 16 with 84 to 120 lanes, and about 3.6 requests/s from the prefill: giants at
or under 1 per 100 admissions. The replay gives PP8 about 95% found at 72 to 84 lanes with two decodes against SP+EP's 96.7%: it meets that
point, and passes it only with more reach (the host budget by stage, the store's share of the decode's RAM) or cheaper giants.
