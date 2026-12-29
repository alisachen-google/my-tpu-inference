# PP8 P/D against the single-host target on Dec 29

**Start with [the full-hour measurements](#dec-29--full-hour-pp80-against-the-traced-single-host-run) and [where each output token spends chip time](#dec-29--chip-time-per-generated-token).** In the traced Exos comparison PP generates 273.96 vs 313.12 output tok/s/chip. Draft and time outside recorded TPU programs account for 336.49 of the extra 456.61 chip µs per output token. [Equal-work prefill launches](#equal-length-prefill-work-on-the-same-clock) show lower PP device time alongside longer end-to-end batch latency.

## What we can compare

The observations below identify experiments. They do not estimate causal effects across clusters, hours or concurrency settings. Each throughput uses the serving chips, including the prefill chips. The client reports input including cached input, plus generated tokens. The pipeline and unified server use different queue stages.

| AgentX client | Identity | Chips | Duration including drain, s | Total / chip | Output / chip | P90 interactivity | Mean TTFT, s |
|---|---|---:|---:|---:|---:|---:|---:|
| PP8, 1P2D, 80 clients, cap 14 | j-89b83116-a44b-480e-b89b | 12 | 3,629.14 | 38,747.35 | 305.84 | 181.12 | 6.41 |
| Unified, 48 clients, primary | j-f3678411-667c-4393-a297 | 4 | 3,613.16 | 51,970.24 | 319.33 | 156.09 | 16.81 |
| Unified, 48 clients, trace replicate | j-b2de89f9-1503-44e2-88e9 | 4 | 3,625.84 | 51,863.31 | 317.26 | 155.35 | 17.09 |

The two unified runs used 47f8f89f53 and each dropped one request. PP8 used b541bcecd9 with no dropped requests. Differences include client implementation, precision of the draft, prefix cache and session handling. PP8 had 648 multi-token responses with no speed measurement vs six for the primary. Assigning all such responses the lowest speeds still gives PP8 173.57 and the primary 155.98.

The total throughput difference of 13,223 decomposes arithmetically into 8,834 from substituting the mean request length first and 4,389 from completions per chip. The rate at comparable length would need to rise from 0.2886 to 0.3152 requests/s/chip. Changing the mix would itself change service cost. On 2,257 common turns with measurable speeds, mean input was 205,017 vs 205,018, output was 1,138, new input was 4,344 vs 4,319, TTFT was 5.15 vs 16.71 s and P90 was 182.83 vs 154.39.

## Cache tier and transfer volume

The table uses rank zero only. Server-side P/D counters are differences between the first and last in-window scrapes, covering 3,609 s. Unified counters use one-second slices whose midpoints fell in the 3,613.16 s interval. Denominators are 12,562 P and 4,555 unified streaming completions counted by the servers. They differ slightly from the client windows.

| Server measurement | PP8 prefill | Unified primary |
|---|---:|---:|
| Device / host / fresh input, % of effective tokens | 26.21 / 69.60 / 4.19 | 62.33 / 34.86 / 2.81 |
| Full KV host loads per request, tokens | 91,929 | 51,290 |
| Full KV device-to-host backups per request, tokens | 99,331 | 5,116 |
| Full KV evictions per request, tokens | 97,294 | 56,736 |
| Mean host tokens occupied, millions | 13.57 | 18.20 |

The backup counter increments on acknowledged transfers to the **local host**. It is distinct from pushes to another decoder's DRAM, SWA windows, and bytes on the wire. These logical counts cannot establish a transfer bandwidth or a stall duration. One likely mechanism is the trade between freeing host duplicates to make room and paying to write the same device prefix again. A prior dual-change experiment at 56 clients kept duplicates and enlarged P from 72 to 80 GB. Writes fell 87% and throughput rose only 2.8%. Test this independently on a fixed memory budget.

On the client the difference in mean new tokens over all turns was 5,486 vs 4,570. Among **175 common returns idle for at least 120 s**, 12,037 vs 8,204. Long returns concentrate several large losses. These are a subset of a different matched cohort from the 2,257 rated turns. Short Exos pilots have a different warmup and traffic distribution.

## Scheduling and occupancy

| Measurement | PP8 | Unified primary |
|---|---:|---:|
| Running on D or unified, sampled gauge | 9.43 + 8.07 | 7.31 |
| Mean post-first-token client streams per serving chip | 1.322 | 1.787 |
| Output tokens per client stream-second | 231.35 | 178.66 |
| Server queue time, seconds per observation | P 1.68, D 0.56 | 15.35 |
| Queue length, sampled gauge | P 5.37, D 1.17 + 0.78 | 20.05 |

These queue scopes overlap with other work. Mean D transfer queue depth was 8.15 + 9.05, which can include waiting for P. The per-stream calculation includes client delivery. More output per active stream coexists with fewer active streams per serving chip. The 15.86 PP8 client streams give 1.983 per D chip when excluding P, higher than 1.787 on unified. Holding that stream rate fixed requires 16.56 client streams to equal the reference's **output** per chip, or 21.28 to equal **total** per chip at PP8's mix.

The eight-stage trace joined 17,486 of 18,056 forwards. Mean time through the pipeline was 1,619 ms per batch, including 1,060 ms of service, 79 ms in the stage-zero queue, 238 ms behind the stage's own device work and 242 ms of late host launch. Among 12,295 launches eligible for an unbroken depth reconstruction, 514 had a pending tail at depth 12 and the observed tail wait summed to 65.89 s. About 1.8% of elapsed time is accounted for by those events. Missing intervals preclude a bound on all stalls. The pipeline measurements overlap across batches.

## Decode programs

The primary's 174-byte compressed Perfetto file contains only the client envelope. Use the trace replicate for these **program** timings. First TPU execution track per worker. Verify width four and 3.06 average acceptance. Keep seconds with at least two load observations, one running batch size, one target split, at least 30 target events and 15 draft events. Require the observed split to agree with running rows. Drop seconds intersecting unified prefill. Estimate active full context from used tokens less preallocated share using rounded log ratios. Balance by the smaller count per joint bucket of running rows and 262,144 active tokens.

| Program time, ms | PP8 D | Unified replicate | P/D excess |
|---|---:|---:|---:|
| Main model | 11.709 | 10.236 | 1.473 |
| Draft program | 0.875 | 0.639 | 0.236 |
| Target start to next target start | 12.977 | 10.995 | 1.982 |

The 21 common buckets carry 44 seconds of weight per side, averaging 7.52 rows and 1.805 vs 1.808 million estimated active tokens. The remaining 0.273 ms includes other work and gaps. The estimate is conditional on continuous decode. Using 131,072 or 524,288 token bins gives a 1.97 or 1.90 ms cycle difference. Relaxing purity gives 94 seconds of weight and a 2.04 ms difference. Including seconds with prefill changes the matched sample to 134 seconds, 6.43 rows and a 0.32 ms cycle difference. This explains why the isolated ordering need not hold at the client. None of the differences isolates draft precision.

The serving build's decode program directory is 4fe6d2ac vs d071003a for 47f8f89f53 and #3020 at 105addf06d. At eight running requests and four verification positions, the latter uses 16-row tiles in place of an untiled 32-row program. This is one of several planner changes. The new static study holds PP, the router and BF16 draft fixed at cap 14 to expose this range.

## Reproduction

Inputs remain in the original restricted archives. Use [target_mix.py](repro/pp-handoff/perreq/target_mix.py) and [paired_recency.py](repro/pp-handoff/perreq/paired_recency.py) on the client exports. For the server comparison run [scheduler_profile.py](repro/pp-handoff/perreq/scheduler_profile.py) with kind, path and the two epoch times. Requires orjson.

| Kind | Input | Start | End |
|---|---|---:|---:|
| pd | engine_metrics.txt.gz | 1798494434.9820218 | 1798498064.1237648 |
| agg | server_metrics_export.json | 1798420660.2367475 | 1798424273.3968902 |
| Unified trace replicate | trace.json.gz | 1798436680.0643466 | 1798440305.9008255 |

For each trace run [first_track.py](repro/pp-handoff/perreq/first_track.py) with trace path, start, end and unused output prefix. Run [load_programs.py](repro/pp-handoff/perreq/load_programs.py) with role, first-track file, worker log and output path. Use unified with server_phase2.log for the replicate, decode and decode2 with their respective compressed server logs for PP8. Run [matched_programs.py](repro/pp-handoff/perreq/matched_programs.py) with unified seconds followed by the two D files. Verify the printed associations whenever the tested build changes.

## Updated single-host reference, 07:51 UTC

The new unified run has a usable TPU trace from the same job as its reported rates. These samples span different clusters and caps. The 54.5 minutes of overlapping wall time help identify mechanisms. Use same-cluster, same-recipe trials to measure a change.

| AgentX client | Identity | Time UTC including drain | Completed / dropped | Total / chip | Output / chip | P90 interactivity | Mean TTFT, s |
|---|---|---|---:|---:|---:|---:|---:|
| West8 PP8 1P2D CC76 cap six | j-a16e3e03-d3e2-45db-b4bd | 07:57:12–08:57:38 | 10,315 / 0 | 34,253.77 | 252.20 | 255.50 | 16.13 |
| Exos unified CC48 | j-65c7a86f-a81f-4654-99d2 | 07:51:20–08:51:43 | 4,493 / 1 | 50,933.76 | 313.125 | 152.58 | 17.76 |

West8 uses 12 serving chips, unified four. Both simulate 3.06 accepted tokens with verify width four. Unified enables FP8 draft, PP keeps BF16. Unified is a diagnostic reference. The earlier high-throughput PP8 run in the first table is from another hour.

| Accounting at the updated reference | PP76 | Earlier PP80 | Unified |
|---|---:|---:|---:|
| Requests/s/chip | 0.2371 | 0.2886 | 0.3101 |
| Active generation streams/chip | 0.8871 | 1.3219 | 1.7824 |
| Output per stream-second | 284.29 | 231.35 | 175.68 |
| Total gap from request composition, tokens/s/chip | 4,683 | 8,656 | 0 |
| Remaining gap from request rate, tokens/s/chip | 11,996 | 3,531 | 0 |

Substitute mean tokens per request first. The resulting rate terms depend on the order. On PP76, 264 multi-token responses had no measured speed. Even assigning those the slowest speeds gives 252.05. On the 2,404 shared turns with measured speed the P90 is 259.54 vs 151.86. Resampling the 188 conversation groups gives a 95% interval of +68.83% to +73.44% for this difference in rates, conditional on the observed runs.

At the PP76 mix and output rate, matching the updated reference on generated tokens needs 13.22 streams for the 12 serving chips. Matching on total tokens needs 15.83. The two decoders together are capped at 12. Mean observed client generation concurrency is 10.65, with time-weighted 10th, 50th and 90th percentiles of 7, 12 and 12. Filling all slots at that rate projects 38,613 total tokens/s/chip. The six VR200 points available on Dec 29 at 09:01 UTC, normalized by 1.03 / 3.61, give a linearly interpolated target of 40,613 at 255.50 and 50,395 at 152.58. This is an interpolation and a cost assumption. Even full occupancy needs about 5.2% more stream speed at unchanged mix for the first target.

### Where the prefix goes

| Rank-zero server measurement | PP76 P | Unified |
|---|---:|---:|
| Streaming completions in the server counters | 10,130 | 4,493 |
| Device / host / fresh share of effective input, % | 22.0 / 74.5 / 3.5 | 60.2 / 37.0 / 2.8 |
| Full KV backed up per completion, tokens | 114,533 | 5,147 |
| Full KV loaded per completion, tokens | 107,105 | 55,205 |
| Queue time per observed admission, s | 0.55 | 16.27 |

These are local HiCache token counts. They cannot be converted directly to network bytes. PP76 has 3,545 s of scrape coverage. The unified full-page compression line at 08:51:26 shows 70.54 GiB logical, 59.40 GiB encoded, 1.188×. Between 07:51:22 and 08:51:32, lookahead logged 110 additional starts covering 24,266,752 tokens. Synchronous admissions increased by 836 with 92.04 s of gate waits. Some counters run concurrently. Fewer repeated backups and higher device reuse are much larger differences in logical traffic than a 1.188× size ratio alone could explain.

On the 2,516 common turns with client timing, PP76 computed 410,192 more tokens. Of these turns 188 had at least 120 s since the preceding turn on both sides. That group alone contributed 995,847 extra tokens, with means of 13,370 vs 8,072. Nine vs four had over 65,536 uncached tokens. On 2,186 recent turns PP76 computed 215,489 fewer. The comparison isolates a useful workload slice for retention tests, without identifying which cache lost the prefix.

### Scheduling and device time

The two PP76 D workers run 5.49 and 5.51 of six rows on average. The queue gauges average 6.71 and 5.46, the preallocation queues 16.64 and 7.51 and transfer queues 4.25 and 4.71. Mean D queue latency is 4.21 s. Unified averages 7.30 running and 20.47 queued. Do not sum queue, allocation and bootstrap waits. The first PP stage spent 54.1% of time in matched service. In 18,250 launches with a usable depth reconstruction, 587 had a positive gap at depth 12. They account for 79.31 s of known wait. Of 1,644.64 s in launch gaps, 1,539.17 s were assigned by launch second to a sampled queue averaging fewer than five. A larger in-flight cap alone would leave the main source of gaps unresolved.

Use [paired_cycles.py](repro/pp-handoff/perreq/paired_cycles.py) to allow mid-second prefill while separating interrupted target cycles. Each adjacent pair must have the same target split, one draft and both starts in the same second. Default to at least two load samples, one split and one observed batch size per second. Balance by row count and estimated active context in 262,144 token bins. The six-row comparison has just 11 seconds of weight on each side and the high-throughput comparison 98. In this table **continuous** removes cycles containing a prefill program. **All** keeps them. All values are ms.

| Load | Worker | Main | Draft | Continuous cycle | Mean prefill per cycle, all | All cycles |
|---|---|---:|---:|---:|---:|---:|
| 6 rows, 1.80M tokens | PP76 D | 9.924 | 0.919 | 11.068 | 0 | 11.068 |
| 6 rows, 1.80M tokens | Unified | 9.842 | 0.664 | 10.679 | 2.816 | 13.746 |
| 6–10 rows, mean 7.73, about 1.62M tokens | PP80 D | 11.632 | 0.860 | 12.848 | 0 | 12.848 |
| 6–10 rows, mean 7.73, about 1.62M tokens | Unified | 10.132 | 0.653 | 11.036 | 0.972 | 12.150 |

At six rows only 0.83% of eligible unified cycles contained a prefill program. This can raise the mean substantially. Relaxing the load-sample minimum to one gives 56 seconds of weight, continuous 10.99 vs 10.72 ms and all 10.99 vs 13.93. Restricting to whole seconds free of unified prefill leaves inadequate six-row support. For the high-throughput run the earlier whole-second method with the updated reference gives 29 seconds of weight at 7.41 rows. The target gap is 1.488 ms, draft 0.246 ms and cycle 1.961 ms. Multiple program and serving differences remain. A D-only target swap with unchanged BF16 draft tests one contributor.

Use window 1798531032.1240659 to 1798534658.0114777 for PP76 and 1798530680.5754166 to 1798534302.6919272 for the updated unified reference. For the Exos unified worker, strip the log transport prefix before the bracketed UTC timestamp. Use the archived sglang-server.log.gz in place of the truncated service export. Pass alternating first-track and one-second files for unified, decode, decode2. Use default six rows, then --high 10 with the earlier PP80 input.

### Same-cluster check of the main program

Both short PP8 windows below fall inside the updated unified profile on Exos. Keep only seconds with a full second inside the corresponding PP client window on the unified side. Use the same matching procedure and continuous cycles above, 6–10 rows, two observations, 262,144-token buckets. Each comparison has 12 seconds of weight, and the two windows share much of the unified reference. These are sensitivity checks with small samples and different concurrency settings.

| PP8 window UTC and identity | Rows | Active M, PP vs unified | Main ms, PP vs unified | Draft ms, PP vs unified | Cycle ms, PP vs unified |
|---|---:|---:|---:|---:|---:|
| 08:24:40–08:39:49 j-cb2d5f5d-94a7-4863-ae7c | 7.75 | 1.47 vs 1.58 | 11.632 vs 10.089 | 0.954 vs 0.648 | 12.862 vs 10.959 |
| 08:23:40–08:38:48 j-cf82b502-ba0a-4038-910c | 7.92 | 1.59 vs 1.65 | 11.659 vs 10.229 | 0.864 vs 0.642 | 12.882 vs 11.094 |

Reducing the D copy cap from 32 to 24 MiB left a main-model gap of 1.43 ms. The same trend appears in the earlier West8 profiles. These program times include synchronization. Both P/D settings still use the old TP8 target implementation.

## Diagnostic PP8 changes from the unified stack's author

These two Exos jobs ran at different hours. Both were 1P2D CC96 with 12 chips and six running requests per decoder. Both had one incomplete response. They are separate from the four-chip unified reference. The following are observations of two stacks under different traffic, unsuitable for measuring any one change.

| Client | Earlier | Later |
|---|---:|---:|
| Job | j-21f8bd77-0b30-4715-bf26 | j-f9d7e527-1b27-4235-932b |
| Dec 29 UTC | 01:58:30–02:19:00 | 08:55:42–09:16:12 |
| Completed | 3,039 | 3,349 |
| Total per serving chip | 26,222.34 | 29,085.76 |
| Output per serving chip | 217.63 | 240.69 |
| P90 interactivity | 251.17 | 256.17 |
| P host GiB per rank and SWA fraction | 80 and 0.14 | 80 and 0.21 |
| D host GiB per rank and SWA fraction | 82 and 0.28 | 106 and 0.40 |
| D full host pool tokens | 14,414,080 | 15,527,424 |
| SGLANG_TPU_DECODE_DEFER_PREALLOC in D config | Absent | 1 |

Inspection of the later job's submitted scheduler confirms a TPU hook for the last option. It uses the existing overlap loop to preallocate after launch and explicitly accounts for the launched forward at the KV fence. The submitted source differs from the earlier stack in nine Python files within the scheduler, TPU and Muse recipe paths examined. The later configuration sets the option and selects Raiden on single-stage decode. There is no dedicated per-call counter to quantify actual activation. Our original PP tree lacks that TPU hook. The existing default enables the delayed path only under a separate runtime optimization. PP8 here uses the unified tree's decode HiCache implementation. Our stage store splits a single budget between full pages and checkpoints and has a separate small decode HiCache.

Use [paired_streams.py](repro/pp-handoff/perreq/paired_streams.py) with both client exports. The 2,981 common turns with matching output length and measurable speed had 9.56 vs 10.44 concurrent decode streams on average, 8,324 vs 5,977 newly computed tokens, mean TTFT 17.67 vs 13.98 s and P90 251.16 vs 256.56. The client median speed was 304.23 vs 299.27.

Using [paired_recency.py](repro/pp-handoff/perreq/paired_recency.py), the 2,987 turns with matching length and client timing had a difference of 6,994,154 newly computed tokens. Of these, the 206 with a common predecessor and at least 120 s between turns in both runs contributed 6,312,443 tokens (90.3%). The number of those returns above 65,536 new tokens was 38 vs 12. For a sensitivity check [reuse_pressure29.py](repro/pp-handoff/perreq/reuse_pressure29.py) requires the intervening period to fit inside both profiles. At most 10% difference in elapsed idle and in number of intervening starts leaves 62 turns, mean active history gaps 232.72 and 232.25 s, 58,757 vs 14,609 new tokens. Intervening new-token demand differs, 5.20M vs 3.98M. This leaves considerable potential for workload feedback.

Run [reuse_push29.py](repro/pp-handoff/perreq/reuse_push29.py) on each client profile and its prefill log. From first to last counter sample within the window, recalls increased from 142 per 2,936 completions to 253 per 3,312. Tokens reused from D per completion increased from 8,073 to 12,373. Successful writes were 1,768 per 2,938 vs 2,025 per 3,312. The counter for declined writes due to missing prefix rose by eight on the earlier job and was absent on the later job. The different push and recall sample times explain the slightly different denominators.

### Stage-store pressure under the short PP8 profiles

On j-cb2d5f5d-94a7-4863-ae7c and j-cf82b502-ba0a-4038-910c, each decoder used 47,520 full pages and 495 checkpoints of eight pages. A replay on the first 900 s of both profiles uses [storesize.py](repro/pp-handoff/perreq/storesize.py), the b9836dfa27 stage store, 32,768 stride and WINDOW_MIB=7. Use the PP0 and TP0 event logs, the client export and the AgentX block index. Set SIZES to 60:12h,60:10h,60:8h,60:14h,60:16h,65:12h,70:12h,75:12h,80:12h. Budget per rank, full pages per window page and host-balanced packing are encoded in each entry.

* At baseline, the simulated number of resumable pages matched the observed number within one page for 95% of 2,701 offers and 93% of 2,787. Replay total resumable tokens were 134M vs 132M actual and 155M vs 148M actual. The request history only approximates the retained bytes.
* Directly in the logs, 0.34M of 18.0M tokens computed in the 32 MiB control and 0.37M of 16.7M in the 24 MiB arm had full pages at the requested D but no usable window. Increasing the window share from 12 to 10 full pages per window page gave 0.0% and +1.3% computed tokens respectively. Increasing stage size from 60 to 70 GiB at ratio 12 gave −1.2% and 0.0%. Small shifts on a limited sample. The replay assumes unchanged events and no scheduling response. Revisit on long runs before changing the default.

### West8 CC76 with matched D load

| Full profiles | PP8 | SP+EP |
|---|---:|---:|
| Job | j-a16e3e03-d3e2-45db-b4bd | j-b7d53feb-4667-462e-bf88 |
| Client UTC | 07:57:12–08:57:38 | 08:45:43–09:46:13 |
| Successful / dropped | 10,315 / 0 | 10,122 / 0 |
| Total tokens/s/chip | 34,253.77 | 34,263.85 |
| Generated tokens/s/chip | 252.20 | 245.87 |
| P90 interactivity | 255.50 | 265.65 |
| Mean TTFT, s | 16.13 | 17.51 |

The SP retry used 1,200 s queue timeout to accommodate warmup after the first SP attempt failed. Both ran the b9836dfa27 tree with BF16 draft, cap six, 1P2D and a 12-chip denominator. D-side PP stage store 75 GiB per rank plus 6 GiB local HiCache, SP D HiCache 84 GiB per rank. These are different offload implementations. Only 714 full seconds overlap. Use the full-profile figures as descriptive results. In 9,927 common equal-length turns PP computed 1,603,950 extra tokens. The 566 returns after at least 120 s contributed 1,882,247 extra. On 6,565 shared turns with similar generation occupancy, mean concurrency 11.50 on each side, P90 was 255.68 vs 264.41.

Use [compare_decodes.py](repro/pp-handoff/perreq/compare_decodes.py) with --shared 31544 32258 and the two D event, one-second, server log triplets for PP followed by the two SP triplets. First generate each triplet as in the program analysis above, using epoch window 1798533943.1638107 through 1798537573.010009 for SP. Match six rows, estimated active context in 262,144 token bins and rounded mean transfer queue. Weights are the smaller number of worker seconds per bin.

| Window | Weight | PP / SP target ms | Draft ms | Cycle ms | Cycles ≥12 ms |
|---|---:|---:|---:|---:|---:|
| Both profiles | 966 | 10.007 / 9.937 | 0.895 / 0.784 | 11.107 / 10.984 | 10.22% / 7.36% |
| Shared clock only | 129 | 10.063 / 10.083 | 0.892 / 0.775 | 11.184 / 11.181 | 10.83% / 6.00% |
| Shared clock, also balance preallocated fraction by tenths | 105 | 10.083 / 10.128 | 0.872 / 0.775 | 11.159 / 11.244 | 8.39% / 6.40% |

The average difference is sensitive to the window and balance criteria. Slower draft and a higher incidence of long cycles persist across these cuts. Decode application code and draft precision are the same. The transfer queue counts outstanding requests and provides no direct measure of concurrent bytes. The first-track cycle breakdown is descriptive and cannot assign a per-request speed to a program.

The complete SP native logs contain 1,968 await_pull deadline messages. Group victim registration keys by base and sequence. All 82 unique sequences have exactly 24 lines, one per rank for each of full, SWA and draft. 81 sequences first logged in the measured interval. The last server snapshot has 2,797 backup starts, 2,715 stored, 82 declined and 82 missing prefixes. In prefill_dram_victim_pusher.py, a decoder may decline a tail whose prefix is gone. The next write sends the full prefix. Already posted registrations drain. These optional backups are separate from completed client responses. The PP logs had no such deadlines.

### Scheduling experiment on Raiden

In the CC76 runs, [decode_fences29.py](repro/pp-handoff/perreq/decode_fences29.py) reads disjoint TP0 log intervals inside the client window. PP8 D formed 37,555 out of 648,181 forwards after the previous forward had finished (5.79%), covering 3,540 s per worker. SP+EP D formed 45,777 out of 670,485 late (6.83%). A late forward need not lose the entire step. Time in device synchronizations summed across both workers was 997.5 ms for PP8 and 1,783.4 ms for SP+EP. Relative to the job duration this is small. The peer's log omits the formed and late counters, so the rate there is unknown.

[Draft #42](https://github.com/alisachen-google/sglang-torchtpu/pull/42) tests hiding host admission work with the ongoing D step. It first registers the new forward with the KV fence and leaves transfer completion and polling cadence alone. Measure preallocation delay, late launches, P90, throughput and TTFT. Other causes of late forwards include loop processing, transfer arrivals and result retirement.

I also compared the TP8 kernel in both peer jobs' archived sources against 476759ddb2. All eight Python files under decode/tp match the single-host 48-client job and later PP8 96-client job. Of 21 common modules, 20 match exactly. The backport retains one extra helper in packing.py. The prefill implementations still differ. This establishes source coverage for a D-only test, not equivalent schedules or device performance.

### Six-row decode during transfers

[step_parts29.py](repro/pp-handoff/perreq/step_parts29.py) takes the four triplets of the West8 CC76 comparison. Both arms use the same target and BF16 draft. Require at least 28 adjacent same-split cycles in each second. Within each subset match the context bucket and rounded mean number of requests on the transfer queue. Values are PP8 followed by SP+EP. Columns show means of worker seconds, weighted as in the CC76 comparison.

| Mean transfers queued | Matched weight, s | Target ms | Draft ms | Full cycle ms | Cycles ≥12 ms |
|---|---:|---:|---:|---:|---:|
| Zero | 149 | 10.042 / 10.110 | 0.798 / 0.765 | 10.982 / 11.097 | 8.19% / 10.90% |
| Positive | 814 | 10.003 / 9.909 | 0.913 / 0.788 | 11.132 / 10.969 | 10.61% / 6.76% |
| At least four | 292 | 9.966 / 9.822 | 0.954 / 0.793 | 11.158 / 10.871 | 11.90% / 5.84% |

A small positive queue can round to zero, so matching before splitting can change the total weight. Pending work can include requests waiting for P. Context estimates, admission timing and the current mix of requests can affect the relationship.

[rank_landing.py](repro/pp-handoff/perreq/rank_landing.py) with --seconds 3600 examines all ranks of both D workers. Among 662,435 aligned PP8 draft steps, 8,517 (1.286%) took over 4 ms on the first trace rank. For SP+EP, 1,439 out of 681,722 (0.211%). The sum of the start spreads capped at each slow step duration was 27.65 vs 5.34 s across both D workers. Some ranks were still running the prior target. The overlap measure was 15.35 vs 0.58 s. These durations can overlap each other.

For PP8 the landing counters in 118 complete worker minutes recorded 998,383 pages, 37,443 calls, 10,169 rooms and zero local restores. Splitting by pages into two equal groups, slow draft share rose from 0.843% to 1.762%, with average pages 5,512 vs 11,410. Page counts correlated with mean start skew (0.901) much more than room counts did (0.034). SP+EP lacks the same landing counters. This supports testing rank interference during large transfers. It does not measure the benefit of removing transfers or the fraction of the unified score gap that can be recovered.

### High interactivity with two rows per D

Exos, 1P2D, 12 chips, CC52, b9836dfa27, eight verification positions and simulated 4.05 acceptance. These short pilots have no dashboard tags.

| Arm | Job | Timed UTC | Success / errors | Total per chip | Output per chip | P90 | TTFT s | Active streams |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PP8 | j-ab6e133b-0b6a-4267-8d05 | 09:53:12–10:08:34 | 1,474 / 0 | 17,900.95 | 122.48 | 459.80 | 11.08 | 2.77 |
| SP+EP | j-e05d03f3-9218-4bfc-8059 | 09:52:02–10:07:19 | 1,488 / 0 | 18,609.14 | 124.29 | 450.43 | 10.26 | 2.82 |

PP totals were 3.81% lower despite a 2.08% higher headline P90. On 1,288 common measured turns P90 was 458.37 vs 453.05. There were 100 vs 42 multi-token responses with no positive span. Assigning extreme rates to those responses gives ranges of 426.84–462.20 vs 434.80–451.43. The ordering is uncertain. PP computed 210,052 fewer new tokens on 1,414 common timed turns. The normalized VR200 reference at 459.80 is about 28,000 tokens/s/chip. Compare a width-four control before attributing an advantage to the wider verification program.

### Where the PP decoder actually stores KV

On the current PP8 stack, the 6 GiB per rank local decode pool is allocated. In dram_offload_hooks.py, _stage_decode_extension clears the write-back window and _evict_device_leaf drops the served device leaf. The 75 GiB per rank stage store on West8 is independent. It offers pages back to P in the PP layout. A returning request on D can use a surviving device prefix, but the stage store alone cannot supply the D radix match.

| CC76, both D workers combined except occupancy | PP8 | SP+EP |
|---|---:|---:|
| Seconds covered per worker | 3,545 | 3,605 |
| Streaming completions | 10,099 | 10,099 |
| Evicted tokens | 258,814,208 | 121,783,296 |
| Mean local host tokens occupied per worker | 0 | 16,578,142 |
| Full KV restores | 0 landing calls | 128,635,392 tokens |

The SP+EP cache also receives prefill backups. Its restore volume is evidence of a path that can save a second remote transfer. It cannot be treated as the exact avoidable PP traffic. See [draft #43](https://github.com/alisachen-google/sglang-torchtpu/pull/43#issuecomment-8182816072) for the proposed separate write-back path.

[local_reuse29.py](repro/pp-handoff/perreq/local_reuse29.py) uses the AgentX profile, MiniLB router log and annotated offload events from turn_eviction.py, and the trusted public trace index from kvcauses.py. Each routed request touches the pages of the prompt on its assigned D. Use the most recently touched prefix pages, retain common ancestors before the ends of paths, enforce an eight-page tail and start with the measured 6,614,784 device tokens. In this model a 1,465,088-token private pool with 262,144 overlapping tokens gives another 1,202,944 unique tokens. All four inputs are **pre-change** Exos pilots.

| Client and policy | Landed pages per room | LRU model, no local host | Estimated remote pages avoided | Model evictions per avoided page |
|---|---:|---:|---:|---:|
| 80 reference | 110.35 | 96.3 | 13.09% | 7.48 |
| 80 copy 24 MiB | 98.74 | 91.0 | 12.38% | 7.90 |
| 80 join budget | 106.24 | 91.9 | 10.03% | 9.76 |
| 52 cap two | 74.69 | 55.9 | 34.87% | 2.61 |

The baseline model understates remote pages. The actual counters are sampled by minute. Trace order, exact tokens, joint prompt and generation allocation, locks and queue depth are approximate or absent. Ordering by offer time or client completion and reducing available device memory to 5.77M or 4.72M gives 10.0–18.2% fewer modeled pages at 80 and 19.6–34.9% at 52. The traffic ratio favors testing the cap-two setting if real page verification succeeds. Extra writes and critical-path waits could outweigh savings.

### Updated seven-row PP diagnostic

The same author's new 1P2D pilot j-a669a499-d713-4967-bee4 ran 10:02:48–10:23:17 UTC on Exos. The last attempt's configurations match the preceding j-f9d7e527-1b27-4235-932b on the examined serving settings, except for max running requests per D (six to seven) and the matching compile shapes. They are 96-client PP diagnostics. Both use a different recipe from the production BF16 comparisons. One incomplete record each.

| Maximum rows | Completed | Total/chip | Output/chip | P90 | Active streams on 3,306 common rated turns |
|---|---:|---:|---:|---:|---:|
| Six | 3,349 | 29,085.76 | 240.69 | 256.17 | 10.36 |
| Seven | 3,570 | 30,528.37 | 252.56 | 241.88 | 11.59 |

There is no clock overlap. In the 3,313 shared timed turns seven rows computed 1,607,119 more tokens, of which 932,924 were on 224 long returns. This motivates testing a higher admission cap and keeping the cache analysis separate from row occupancy.

### Time lost behind larger PP steps

[trip29.py](repro/pp-handoff/perreq/trip29.py) aligns all eight forwards using suffix order, bucket, recorded duration and ordered ends. The timer starts at PP0 program enqueue and ends at PP7 completion. Program starts are the PJRT FIFO lower bounds. For each next stage, "busy" is the time until the previous forward there finishes, if it finishes later than the current upstream result. "Late" is the additional time until enqueue when both results are already available. Intervening device programs, handoff and other work can contribute. These intervals overlap across steps. They cannot be summed as request latency or saved wall time.

The 18,353 steps in the West8 76-client hour all aligned. Mean trip 1,323.8 ms included 821.0 ms in the eight forward programs, 73.6 ms before PP0 start, 327.7 ms busy, 85.3 ms late and 16.3 ms other device waits. The ratio depends heavily on neighboring step sizes.

[matched_trip29.py](repro/pp-handoff/perreq/matched_trip29.py) compares single-sequence 1,024-bucket steps preceded by seven 1,024-bucket steps (left) versus at least one bucket of 4,096 or more in those seven (right). Match first hit or inferred continuation, 128-token bands of new work and 8,192-token bands of cached context. Weight each common bin by the smaller count. The strict sensitivity check adds queue nonempty, host load nonzero and 50 ms bands of summed forward service, which may itself depend on prior work.

| Within-run comparison | Weight | Trip ms | Service ms | Busy ms | Late ms |
|---|---:|---:|---:|---:|---:|
| West8 CC76, basic | 405 | 580 → 1,142 | 390 → 392 | 86 → 430 | 68 → 280 |
| West8 CC76, strict | 286 | 562 → 1,019 | 372 → 373 | 85 → 364 | 73 → 248 |
| West8 CC80, strict | 145 | 495 → 995 | 348 → 350 | 60 → 380 | 56 → 234 |
| Exos CC80 j-cb2d5f5d, strict | 26 | 443 → 971 | 359 → 367 | 39 → 324 | 16 → 248 |

The two full hours are j-a16e3e03-d3e2-45db-b4bd and j-89b83116-a44b-480e-b89b. On the first hour, strict matching gives 877 versus 874 fresh tokens and 122,157 versus 121,828 prefix tokens. The extra half second is a repeatable association with neighboring work. Reducing large steps can also increase launch count and repeated KV reads. A paired end-to-end test is needed.

### Which vacant slots can rerouting fill?

[client_idle29.py](repro/pp-handoff/perreq/client_idle29.py) integrates client intervals from the first token through completion. It calls requests pending from client start until the first token and assigns them to their eventual D. Active streams differ from device residency. The movable column assumes pending requests can instantly move to spare slots after all local pending work has first claim, irrespective of actual availability or cache affinity. It bounds immediate improvements in this accounting at fixed arrivals.

| Run | Routed | Max rows | Active | Vacant | Vacant with local outstanding | Movable |
|---|---:|---:|---:|---:|---:|---:|
| West8 CC76 | 10,315/10,315 | 12 | 10.645 | 1.355 | 0.996 | 0.044 |
| Exos CC52 cap two | 1,473/1,474 | 4 | 2.768 | 1.232 | 0.857 | 0.085 |
| Exos CC48 cap one | 1,311/1,311 | 3 | 1.881 | 1.119 | 0.753 | 0.251 |

For CC52, 0.817 rows coincided with a D offer and 0.779 were past bootstrap. Just 0.230 were past the first P checkpoint. The difference of 0.549 ranged from 0.433 to 0.549 under three timestamp positions in the logged second. This window can include queueing, load-back and compute. The checkpoint follows scheduling. West8 has router decisions only.

For West8 CC76 the [local cache replay](repro/pp-handoff/perreq/local_reuse29.py) at 6,614,784 device tokens estimates 936,253 remote pages by client start order. Of those 187,482 (20.0%) fit an extra 1,202,944-token LRU. The completion-order estimate is 19.3%. This idealized replay has no copy costs or bandwidth contention and gives no throughput prediction.

### Which requests can safely share D with prefill?

Junyan's Exos 1P2D CC96 pilot j-ba509eb9-4e06-470c-9f34 had a six-row cap. From 10:23:12 to 10:43:38 UTC it measured 29,146.60 total and 240.92 output tokens/s/chip, P90 224.51, 3,362 complete and one incomplete. Its hybrid router reported 3,566 requests including work outside the timed export. It sent 2,427 straight to P, completed 827 warm extensions on D and fell back on 312 D attempts. The router alone declined 711 attempts under its busy rule.

The 824 local forwards in the timed window match the TP0 prefill count on each D. In 609 of them the D log already showed five running requests. All 609 had at most 1,024 new tokens. Only nine of the 824 had zero running requests. A small token threshold leaves most of these interruptions in place.

[hybrid_timing29.py](repro/pp-handoff/perreq/hybrid_timing29.py) measures gaps between consecutive target completions on TC0. The two local program IDs matched the per-worker log counts for 1,024 and 2,048 token buckets. Six intervals contained multiple local calls. This is a device interval analysis. Calls can have other host and device dependencies, and service time cannot be summed across workers as wall time saved.

| Timed interval in this job | Count | Mean gap ms | Median ms | Mean local program interval ms |
|---|---:|---:|---:|---:|
| No local call, six rows at both ends | 155,080 | 10.97 | 9.87 | 0 |
| Exactly one 1,024 bucket | 745 | 191.98 | 179.69 | 172.89 |
| Exactly one 2,048 bucket | 66 | 336.75 | 309.65 | 309.46 |
| One or more local calls, all row counts | 817 | 206.03 | 182.43 | 185.38 |

As an independent reference, the earlier pure P/D j-f9d7e527-1b27-4235-932b measured 29,085.76 total and 240.69 output tokens/s/chip and P90 256.17. There is no clock overlap. It also differs in preallocation timing, source and compilation. On the 3,215 common rated turns mean concurrent streams over each turn averaged 10.42 and 10.98 respectively for pure and hybrid, with P90 256.09 and 225.21. On clean six-row cycles with at least two six-row samples in the second, weighting by smaller count in each 262,144-token full-context band gives 114,811 effective cycles. Average main intervals were 9.577 and 9.614 ms, draft 0.606 and 0.620 ms and total 10.656 and 10.818 ms. Avoid inferring a hybrid treatment effect. The observed interruption cost favors limiting local execution to idle workers, or using a separate path that can run without blocking current streams.

### Waits inside the PP handoff trace

In the 76-client hour, the P side of Perfetto has 3,114.37 aggregate device seconds attributed to tt_jit_mul. The _to_wire and _from_wire methods in pp_buffered.py materialize a reshaped tensor by multiplying by one, ensuring safe ownership and layout. This interval can include time waiting on the tensor.

[wire_intervals29.py](repro/pp-handoff/perreq/wire_intervals29.py) checks for two outgoing operations after a forward and two incoming operations before the next one, with only the relevant pair at either end of the pipeline. All timed intervals had the expected counts. The sum over stages for the West8 76-client trace splits into 67.58 seconds outbound and 3,047.16 inbound. The PJRT begin estimate uses the later of enqueue and preceding completion. Upstream forward completion is an observable dependency boundary. These durations overlap across stages and the measures can include dependency and communication time.

| Profile | Receive interval, s | Before upstream completion, s | Fraction |
|---|---:|---:|---:|
| West8 CC76 | 3,047.16 | 2,794.35 | 91.7% |
| West8 CC80 | 2,450.71 | 2,184.18 | 89.1% |
| Exos CC80 | 731.35 | 659.95 | 90.2% |
| Exos CC52 | 921.72 | 869.99 | 94.4% |

On PP7 in the first row 709.49 of 745.72 seconds coincide with unfinished upstream work. Looking only after the previous local forward and the preceding stage both completed leaves 171.06 seconds before the current forward starts. The current forward was enqueued after both completions in intervals accounting for 103.24 of those seconds. The smaller residual also contains queueing and handoff. Removing the multiplication could not recover the entire bar.

### Verification widths at 52 clients

The Exos width-four pilot j-23072f99-7bfc-44fd-a831 finished 1,354/1,354 timed requests in 923.72 seconds with 16,785.20 total and 110.76 output tokens/s/chip, mean TTFT 13.36 s and P90 374.84. Compare independently with the earlier width-eight run j-ab6e133b-0b6a-4267-8d05 above, which had 17,900.95 total and P90 459.80. There was no shared timed window. The simulated accepted lengths were 3.06 and 4.05 respectively. Each uses its BF16 draft, 1P2D on 12 chips, and two rows per decoder.

[paired_streams.py](repro/pp-handoff/perreq/paired_streams.py) finds 1,230 shared turns with positive spans. Their P90 was 375.56 at four and 459.49 at eight. Of these, 1,066 had similar stream counts. For these P90 was 374.23 and 459.07. Width eight had 100 one-read completions vs 29 for four. [paired_recency.py](repro/pp-handoff/perreq/paired_recency.py) matches 1,338 turns including short answers and finds 5,486 vs 5,445 mean fresh tokens, 14 long misses on either side and 13.39 vs 10.89 s mean TTFT. This supports a wider verification pilot with a larger cap for the high-interactivity region. Both profiles remain untagged.

### Decoder registration pressure and PP return dependencies

Use [dstat29.py](repro/pp-handoff/perreq/dstat29.py) with name:active-cap in the archive directory. For each D take TP0 batch lines inside the client window. Average multiple records within the same second, then sum across observed seconds and devices. An opportunity is an observed time with a nonempty preallocation queue, fewer active rows than the cap and zero ready rows. The next column additionally requires at least twice the active cap in the transfer queue. In the low-usage column both FULL and window use must be below 75%.

| Profile | Observed D s | Mean active rows/D | Opportunity s | At metadata limit s | Low usage s | Unused row s at limit |
|---|---:|---:|---:|---:|---:|---:|
| West8 PP76, 6 | 7,198 | 5.529 | 369.4 | 364.6 | 359.1 | 1,024.6 |
| West8 SP+EP76 second profile, 6 | 7,082 | 5.302 | 808.5 | 794.1 | 790.3 | 2,304.8 |
| Exos PP52 width eight, 2 | 1,634 | 1.743 | 136.4 | 135.9 | 135.9 | 135.9 |
| Exos PP52 width four, 2 | 1,627 | 1.789 | 96.8 | 96.8 | 96.8 | 96.8 |
| Exos PP80 first control, 14 | 1,775 | 5.943 | 61.0 | 31.7 | 31.2 | 374.8 |
| West8 PP80, 14 | 7,199 | 8.563 | 95.8 | 77.0 | 48.3 | 735.7 |

The serving source reserves two extra request rows per active row for these small batches (pd_disaggregation_hook.py). The baseline scheduler creates two metadata entries per active row in total. The admission loop in disaggregation/decode.py stops when the metadata allocator is empty. The decoder-side transfer queue includes requests still waiting for prefill. All rows in the fourth numeric column had fewer active plus transfer plus ready requests than three times the cap. A transfer count can occasionally understate metadata held by draining work.

For PP76 the exposed unused row time amounts to 2.57% of the observed active row time. This describes one opportunity at unchanged cost per row. It is neither a guarantee that another request is ready to register nor an end-to-end speedup estimate. Seconds without decode logs are excluded. The two D workers can wait simultaneously. Test [draft #17](https://github.com/alisachen-google/sglang-torchtpu/pull/17) first at low active caps. Larger batches can have little queue pressure.

[loop_gaps29.py](repro/pp-handoff/perreq/loop_gaps29.py) takes the joined .steps and .runs.tsv files. Match all eight forward durations. For successive timed steps, measure PP0 completion to next PP0 execution start. Compute overlap with the time until PP7 completes the step twelve launches before that next forward. The default PP8 async depth here is five. Queue and pending tokens are snapshots on the preceding log line.

| Profile | Matched transitions | PP0 service s | Gaps s | PP7 unfinished s | Queue and pending both zero, gap s |
|---|---:|---:|---:|---:|---:|
| West8 PP76 | 18,352 | 1,952.33 | 1,660.28 | 80.21 | 1,087.21 |
| West8 PP80 | 18,055 | 2,467.53 | 1,154.57 | 108.71 | 573.81 |
| Exos PP80 first control | 4,573 | 587.84 | 314.95 | 23.81 | 210.24 |
| Exos PP52 width eight | 4,115 | 341.93 | 576.33 | 3.92 | 531.85 |

These boundaries differ from the launch-only estimator above. The last two columns overlap. For PP76 only 4.83% of gap time overlaps the known device-side dependency. Host result processing and KV reclamation may continue after PP7. A zero queue snapshot leaves bootstrap and new arrivals unobserved. Increasing the ring alone has limited evidence here.

Matching the two CC52 pilots by active rows, context and transfers gives 146,127 cycles per side after weighting. Width eight spends 6.674 ms in the main program, 0.833 ms in draft and 8.087 ms per cycle vs 5.240, 1.019 and 7.038 ms at width four. At the two simulated acceptance lengths, 4.05 / 8.087 ms vs 3.06 / 7.038 ms gives +15.2% gross tokens per cycle-second. End-to-end rates are in the preceding section. This comparison does not establish real draft accuracy.

### Fixed work per decode stream

[Draft #44](https://github.com/alisachen-google/sglang-torchtpu/pull/44#issuecomment-8184434408) adds a tunable cost per active or joining user to the soft prompt budget in [#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24#issuecomment-8184601368). It leaves the hard cap and KV accounting untouched. The motivation is that projection and MoE time can grow with row count even for short contexts.

Run [cost_weight29.py](repro/pp-handoff/perreq/cost_weight29.py) in the archive directory with f28-pp80-1, f29-pp76-1, ex29-ppv80-1, ex29-ppo80-1 and ex29-ppj80-1. Use a private TMPDIR for this log revision. Match D workers on whole seconds after 300 s with at least two rows each, 15 fused steps spanning 0.8 s and step mean below 30 ms. Use the difference in step time between workers as outcome. The predictors are the differences in running rows and estimated active tokens, using the FULL gauge less preallocation. Both gauges are rounded. Least squares includes an intercept. The two fits use consecutive halves. For classification, use the second half and give half credit for ties.

| PP8 profile | Paired seconds | ms per row, first / second | ms per million tokens, first / second | Slower D correctly identified from rows / active tokens / active tokens + 524,288 per row |
|---|---:|---:|---:|---:|
| West8 CC80 cap 14 | 3,010 | 0.579 / 0.565 | 0.919 / 1.032 | 82.99 / 80.86 / 86.91% |
| West8 CC76 cap 6 | 3,094 | 0.612 / 0.412 | 0.413 / 0.340 | 62.77 / 63.28 / 63.80% |
| Exos CC80 cap 7 | 455 | 0.491 / 0.795 | 0.744 / 0.529 | 75.88 / 75.00 / 75.88% |
| Exos CC80 cap 14 first control | 524 | 0.617 / 0.515 | 0.651 / 0.690 | 82.44 / 69.08 / 82.82% |
| Exos CC80 cap 14 with 2M budget | 494 | 0.615 / 0.652 | 0.574 / 0.108 | 86.23 / 67.21 / 85.43% |

[row_risk29.py](repro/pp-handoff/perreq/row_risk29.py) uses the same caches but keeps both workers independently. It splits by elapsed time. On the later half of the West8 CC80 profile, 3,038 individual decoder-seconds, the ROC AUC for exceeding 12.24 ms per step was 0.9804 for rows, 0.9385 for active tokens and 0.9889 combining the two. With simulated acceptance 3.06, 12.24 ms corresponds to 250 raw tokens per stream-second. This differs from the client P90 over requests. With the cap already at six, AUC was 0.4973, 0.6222 and 0.6189. A single charge does not predict every configuration equally well.

The first on-device test uses a 5.2M budget, a fixed charge of 524,288 and a floor of six. At seven rows this leaves 1,529,984 tokens for prompts and at eight 1,005,696. The admission decision uses exact input lengths even when the previous output is pending. The retrospective scores use aggregate observations from admitted batches. Estimate end-to-end impact only with a real replay.

### CC80 on Exos with identical replay and router, 15 minute pilots

Both clients used BF16 draft weights, four verify positions, simulated 3.06, session affinity, 12 chips (1P2D), P64 and D66 total host GB per rank, cap 14. Each pair resumed on its own timing. One pilot is insufficient to promote a frontier point. No pilot is tagged for production. The first two completed on resumed attempts. The last two client exports were byte-identical to their final archived versions. All four terminal checks passed.

| UTC client start | Client and code | Successful | Total / chip | Output / chip | P90 interactivity | Mean TTFT s |
|---|---|---:|---:|---:|---:|---:|
| 11:17:42 | PP8 b9836dfa27 j-223e1380-ebb4-47a9-ad22 | 2,557 | 29,445.96 | 242.33 | 201.10 | 6.877 |
| 11:19:57 | SP+EP b9836dfa27 j-2989c800-1561-4bb6-83a1 | 2,216 | 27,211.74 | 196.30 | 247.67 | 11.457 |
| 11:42:28 | PP8 b9836dfa27 j-a311d749-210e-46e0-8789 | 2,529 | 29,028.28 | 240.49 | 208.28 | 7.051 |
| 11:49:29 | PP8 v3 TP8 target 476759ddb2 j-45552e24-4ba2-4bdb-8878 | 2,677 | 30,869.00 | 250.29 | 251.35 | 6.138 |

The first pair has 764 s in common. Full pilot PP8 gains 8.21% total and 23.45% output per chip but loses 18.81% P90. The SP client reported ten drain cancellations in the sidecar. The final profile and export agree on 2,216 timed successes with zero error drops. The common window measures 30,653 vs 26,008 total and 198.1 vs 260.4 P90. Across 1,782 shared equal-length measurable responses PP sees 13.33 simultaneous streams vs 9.81, with P90 206.83 vs 249.18. Restricting to similar occupancy leaves 330 responses, both at 9.22 streams and P90 251.38 vs 248.88. This subset changes the trace mix and cannot substitute for the complete score. The PP paths use a separate landing store and BF16 draft KV, while SP+EP has one host pool and FP8 draft KV.

[pilot_parts.py](repro/pp-handoff/perreq/pilot_parts.py) finds 50,920 weighted step equivalents on each side of the first pair after matching combined active rows, transfer depth, estimated context and worker imbalance. PP8 and SP+EP took 8.526 and 8.067 ms per step. The largest differences were empty device queue time (0.846 vs 0.635), draft (1.003 vs 0.841) and target (6.547 vs 6.471). The empty-device classification cannot identify an individual blocking function. PP0 ran for 595.1 s in 4,576 matched visits, with 307.13 s between visits. Of these gaps, 21.68 s preceded the corresponding oldest PP7 return with a depth of 12. The no-queued-or-pending snapshot group covered 216.18 s. Across 155 turns for which both previous visits were over two minutes earlier, PP consumed 1,429,023 extra fresh tokens. Running a faster forward cannot recover missing demand or prevent a host cache miss by itself.

### Isolating the v3 decode target

The last two rows only change the 19-file TP8 target backport, also checked on [fixed inputs](PP8_STATIC_RESULTS.md#dec-29-decoder-only-tp8-v3-backport). The prefill, router and draft weights remain fixed. This is the existing target implementation from the upstream stack. The new arm improves total by 6.34%, output by 4.08% and P90 by 20.68%. The 478.97 s common clock covers late traffic on the reference and early traffic on v3. In that interval completion throughput actually reverses (37,949 vs 20,111) and P90 separates further (201.4 vs 317.2). The full pilots and the overlap measure different traffic. Another aligned run is required.

Of 2,529 identical turns, 171 with both prior visits older than 120 s account for 924,410 fewer fresh tokens on v3. The net saving over all identical turns was 747,322. For 2,075 measurable equal-length turns, P90 changed from 207.69 to 249.69. For the 437 with similar occupancy (10.99 vs 10.94) it changed from 223.73 to 251.56. Client measurements include transport effects. Neither the entire TTFT shift nor all the P90 difference can be attributed to device work.

[pilot_age29.py](repro/pp-handoff/perreq/pilot_age29.py) aligns elapsed profile time, removes drain and uses the same strata as [fused_pair_service.py](repro/pp-handoff/perreq/fused_pair_service.py). The terminal per-device logs contain approximately one unquant target marker per completed draft in both arms. The dispatched label is the same despite the changed target implementation. These are elapsed PJRT intervals on one track per decoder including dependencies, with empty queue time separated.

| Sample | Weighted steps per side | Active rows summed | Target ms | Draft ms | Empty ms | Step ms |
|---|---:|---:|---:|---:|---:|---:|
| All matched | 61,292 | 7.4 / 7.3 | 6.630 / 6.149 | 0.940 / 0.987 | 1.049 / 1.006 | 8.747 / 8.268 |
| Rounded mean rows per D at least seven | 4,375 | 17.4 / 17.6 | 11.714 / 9.994 | 0.975 / 1.060 | 0.364 / 0.438 | 13.190 / 11.632 |
| Omit first 300 s | 12,683 | 10.5 / 10.2 | 8.142 / 7.364 | 1.145 / 1.289 | 1.452 / 1.835 | 10.877 / 10.629 |

The target saving grows at high load. The final archive includes the last 14 s of one decoder omitted from the preliminary extraction, changing the estimate from 0.498 to 0.481 ms saved per step overall. Extra draft time and exposed stalls absorb most of the saving after the first 300 s. Prefer a simultaneous full-length PP and SP+EP check with v3 on both and an independent target-only replication.

The first Perfetto forward track per D was active for 86.87% and 91.41% on the control and 86.63% and 91.58% on v3. PP0 forward coverage was 65.02% vs 62.98% on 4,415 vs 4,600 launches. Mean PP batch size fell from 4,062 to 3,829 tokens. PP0 to PP7 mean elapsed time went from 1,651 to 1,487 ms, including 1,048 and 974 ms of execution. Mean time blocked on a busy downstream stage went from 436 to 352 ms. Since P code did not change, this illustrates the sensitivity to traffic. Eight matched measurable responses with at least 65,536 extra fresh tokens on the control used 819,202 extra and averaged 55.19 s TTFT against 10.72 s on v3. Four in the other direction cost 403,202 extra and averaged 69.79 vs 63.17 s. Queueing overlaps with cache losses.

### Two recent peer P/D observations

These additional Exos pilots are disaggregated and each has a missing response. No contemporaneous controls were available. At CC96, j-a669a499-d713-4967-bee4 vs j-12e7bf43-5d2f-4b6e-a043, reducing the decode aggregate sequence threshold from 2M to 1.15M at cap seven was accompanied by a drop from 30,528 to 27,964 total per chip, a P90 change from 241.88 to 249.41 and a TTFT increase from 12.43 to 14.48 s.

At CC144 on 1P3D, j-ab037b8a-0926-4503-9671 vs j-cf3ce6ca-887f-40d0-a9d1, the P host allocation changed from 82 to 86 and SWA fraction from 0.33 to 0.22. FULL capacity went from 13.41M to 16.38M tokens and SWA from 2.20M to 1.54M. Total per chip went from 20,662 to 23,521, P90 from 290.66 to 273.06 and TTFT from 33.29 to 27.67 s. Fresh tokens per request fell from 8,431 to 7,287 while fresh tokens per second were 25,367 and 24,934. The newer run saved 3,057,532 fresh tokens across 3,462 shared turns. It saved 4,126,017 on 2,490 recent turns while spending an extra 1,156,793 on 267 older turns. Test the fraction alone at fixed bytes before changing the default.

### West8 PP88 and the single-host target

j-7f678a9c-8a87-4c28-8426 ran on b9836dfa27 at cap 12. It used the older D target, BF16 draft, simulated 3.06, 1P2D with 12 serving and 16 allocated chips. Timed 11:32:41–12:33:11 UTC including drain. All 12,579 timed requests completed. There were 11,808 rated client speeds, 769 single reads, 765 of which produced more than one token. Putting those 765 at either extreme gives 186.89 to 195.94 for interactivity. The SP+EP partner started too late for a same-time comparison. The single-host reference j-f3678411-667c-4393-a297 is also from another cluster and hour.

| AgentX rates | Total / chip | Generated / chip | P90 | Requests/s/chip | Generating streams / chip | Output / stream s |
|---|---:|---:|---:|---:|---:|---:|
| PP88 | 38,153.59 | 305.81 | 195.27 | 0.2888 | 1.3277 | 230.33 |
| Single host | 51,970.24 | 319.33 | 156.09 | 0.3152 | 1.7874 | 178.66 |

Using single-host lengths for the rate term, 4,362 of the 13,817 gap comes from request rate. Another 3,676 comes from first-turn share, 263 from first-turn length and 5,516 from later-turn length. These terms depend on the order of substitution. Holding stream speed fixed, 16.64 concurrent streams on 12 chips would match generated throughput, up from 15.93 observed. More rows can slow down the same streams. Mean TTFT was 10.82 s and its P90 23.38 s. On 1,938 matched turns from 141 conversations with client rates, fresh tokens averaged 5,543 vs 3,974, TTFT 7.27 vs 14.44 s and P90 interactivity 198.76 vs 154.75. Prompt and generated lengths on those turns agreed to within one token on average.

For 7,123 sampled D seconds, the mean was 8.614 active rows. In 814.3 s a row was available with a preallocation backlog and zero ready requests. In 710.8 of those seconds, 24 or more transfers were registered and fewer than 36 rows occupied. This includes requests waiting for P to finish. The 17,040 matched PP steps averaged 1,904 ms from entry to return, including 1,235 ms of service, 85 ms of initial wait, 470 ms while preceding work was busy, 92 ms to launch and 21 ms of other wait. These are elapsed times of pipelined work and overlap across batches.

### Decode risk near 250 tokens per second

[The screening script](repro/pp-handoff/perreq/row_risk29.py) reads observed decoder-seconds from the short Exos target swap above. At simulated 3.06, a mean cycle of 12.24 ms gives 250 tokens/s before client-side effects. This threshold is a diagnostic. It cannot predict a client percentile on its own. Use the second half of observed seconds by time.

| Active rows about | Target | Worker s | Mean context M | Mean step ms | P90 step ms | Above 12.24 ms |
|---|---|---:|---:|---:|---:|---:|
| 8 | Old | 75 | 1.319 | 12.922 | 14.088 | 76.0% |
| 8 | v3 | 69 | 1.210 | 10.958 | 12.107 | 8.7% |
| 9 | v3 | 87 | 1.439 | 11.785 | 12.887 | 29.9% |
| 10 | Old | 78 | 1.586 | 14.029 | 15.007 | 98.7% |
| 10 | v3 | 57 | 1.589 | 12.421 | 13.671 | 56.1% |

The sample sizes, launch times and context distributions differ. The sharp increase near nine streams motivates testing cap eight on v3. With the short v3 data, classifying slow seconds by row count gives an AUC of 0.910, active tokens 0.871 and active tokens plus 262,144 per active row 0.933. Treat this as exploratory. Test admission limits on live traffic and compare stalls and the full profile before drawing conclusions.

### How often is the returning decoder different?

On the PP88 and single-host comparison, counting equal-output turns even without a speed gives 2,102 matches and 3,449,795 extra fresh tokens at PP. This is a separate denominator from the 1,938 speed pairs. [Grouping by observed router choices](repro/pp-handoff/perreq/affinity_gap29.py) uses the complete MiniLB correlation streams. Positive differences mean more PP work.

| Idle since same predecessor | PP worker | Turns | More than 65,536 extra | More than 65,536 fewer | Net extra tokens |
|---|---|---:|---:|---:|---:|
| At least 120 s on both | Same | 157 | 10 | 2 | 2,861,782 |
| At least 120 s on both | Different | 1 | 1 | 0 | 82,176 |
| Below 120 s on both | Same | 1,838 | 3 | 1 | 634,827 |
| Below 120 s on both | Different | 18 | 0 | 0 | −12 |
| Mixed age | Same | 35 | 0 | 0 | 11 |
| Missing predecessor | Unknown | 53 | 1 | 1 | −128,989 |

The 158 older turns account for 85.34% of the net excess. All 19 moves would still occur in the approximate decision replay of #45, including the large one. Other placements could still affect later load and cache state. In the 107 older cases with a prior completion inside both profiles, the gap between turns averaged 225.61 vs 223.61 s. The number of intervening starts was 848 vs 282 and fresh input demand during the gap 5.07M vs 1.24M. None of the 107 had as much intervening fresh and total input demand on the single host. That difference in cache pressure confounds estimates of the offload policy effect.

[First admission logs](repro/pp-handoff/perreq/cache_tail_admit.py) uniquely match 14 of the 15 large positive differences within the client TTFT window. For 3,520,506 of 3,654,137 extra tokens, the FULL prefix match itself ended too soon. The remaining 133,631 were within the FULL length but outside the prefix used. Zero of those 14 admissions had fewer host tokens loaded than promised. This accounts for large positive differences only. The P stage counters over 3,615 s include 2,447 writes started and stored, 812 recall offers, 750 pulls, 16 too slow and 6 late. The run did not emit per-room offload traces. The precise eviction paths are unknown. More routing affinity, faster copies or extra sliding-window space alone have limited evidence as remedies here.

### Which D program still trails the unified worker?

Apply the same paired_cycles.py analysis to each PP arm and j-65c7a86f-a81f-4654-99d2. This unified point has the trace for its measured hour. Match the first device stream by active rows six through ten and active KV in bins of 262,144 tokens. Require two or more log observations in the second. Omit prefill-interrupted cycles and include any other elapsed time before the next target launch. Higher overlap weight means better coverage. Each row is a different matched set and reports PP / unified. These are cross-hour sensitivity checks. The two Exos arms and unified were in the same cluster.

| PP arm | Matched seconds | Rows | Active M | Main ms | Draft ms | Cycle ms |
|---|---:|---:|---:|---:|---:|---:|
| West8 PP88 old | 75 | 7.68 | 1.605 / 1.634 | 11.677 / 10.084 | 0.915 / 0.657 | 12.973 / 10.994 |
| Exos pilot PP80 old | 16 | 7.69 | 1.379 / 1.418 | 11.415 / 9.802 | 0.922 / 0.649 | 12.611 / 10.701 |
| Exos pilot PP80 v3 | 10 | 8.50 | 1.679 / 1.728 | 10.431 / 10.730 | 0.915 / 0.708 | 11.671 / 11.681 |

For PP88 the 1.980 ms excess decomposes into main 1.592, draft 0.258, spec 0.091, other −0.077 and gaps 0.116 ms. Keeping prefill interruptions raises the unified average from 10.994 to 12.054 ms. For the v3 pilot, the continuous cycle difference is −0.010 ms. Varying the token bin width to 131,072 and 524,288 changes this to −0.087 and +0.088 ms. The BF16 draft on PP is approximately 0.21 ms slower in all three. A [common comparison across all four arms](repro/pp-handoff/perreq/matched_target29.py) retains just three seconds of weight at the default bin width and five with a minimum of one load sample. The initial evidence supports collecting longer v3 traces. It is inadequate to claim kernel parity or infer a throughput effect from the small residual gap.

### Is there still value in reserving space for outgoing KV?

[PP0 trace screen](repro/pp-handoff/perreq/pin_replay29.py), including warmup. At each pull, replay only its immediate eligibility. Count tracked tokens discarded beyond the stored prefix in a contiguous group of eviction events within two seconds of the pull's timestamp rounded down to seconds. A trigger identifies an opportunity to defer that pull. It does not establish causation, reuse or the outcome after reordering. Stop before the first inconsistency in writer sequence, count or pinned length. This stops the O control at 08:36:16 and H at 06:33:28 UTC.

| Trigger | A/B/I/O identical CC80 controls, pulls | Adjacent tokens | C/D/H/J/K/R/V other pilots, pulls | Adjacent tokens |
|---|---:|---:|---:|---:|
| All admissions | 542 | 4,941,568 | 930 | 3,963,136 |
| Concurrent reads over one context | 70 | 3,627,776 | 92 | 3,286,784 |
| Same, four pending writes (#41) | 5 | 1,824,768 | 22 | 2,221,824 |
| Concurrent reads plus pending writes over one context, at least one writer (#46) | 36 | 3,720,704 | 74 | 3,545,856 |

[Trace back from each large reuse difference](repro/pp-handoff/perreq/push_reuse29.py) in the four controls. On timed turns with the same predecessor, same output length and prompt length within 256 tokens, take the best cached length in another control as an optimistic reference. Exactly 53 observations differ by at least 65,536 tokens in that direction. The controls process 69,874,774 fresh tokens. Among the 53, 16 changed decoder. For 31 on the same D, the aligned branch from the previous prompt was observed being evicted once in the interval, with incomplete stored coverage. Seventeen of these had all four writes occupied, 1,968,384 extra fresh tokens and 34.17 s mean TTFT. All 17 evictions occurred before the first timed request.

In this request-based check, use writer and pinned counts on the eviction itself. Seventeen of the 31 events immediately follow a pull. Seven fall under #41 with 589,568 extra fresh tokens. Seven additional observations fall under #46 with 1,361,664 extra fresh tokens (1.95% of all fresh input), six before the timed phase and one in it. Three follow a first pull or have no writer. Fourteen have no unambiguous adjacent pull. The best-of-three reference is optimistic and different ordering affects what can be reused. No speedup estimate follows.

[CPU replay](repro/pp-handoff/perreq/replay_pins29.py) checks the second cost. With 2,352 pages reserved for four writes, read lengths 604/2,694/2,621/1,735, lag eight, and a synthetic 12-slot service time, reporting write completion at slot 24 reduces peak concurrent reads while writing from 3,298 to 604 pages. Both variants finish by slot 53. At slot 65 the peaks are 3,298 vs 2,694 and completion shifts from 77 to 94. In both cases the first reader keeps its original host allowance. The synthetic times have no direct conversion into TPU milliseconds.

### Later CC96 and CC144 P/D diagnostics

Junyan's j-2dd789ac-3b50-4451-ad39 at CC96 has 29,625.60 total, 246.50 output per chip, P90 251.19 and TTFT 13.64 s. Relative to j-12e7bf43-5d2f-4b6e-a043, it increased the sequence threshold to 2M, reduced the row cap to six and changed D host settings from 106/0.40 to 125/0.44. The runs have 3,266 shared turns of equal output length. The newer one used about 1.01M fewer fresh tokens on those turns.

At CC144 j-b6ab41e1-1fe9-4678-98d8 uses 1P3D, cap six, local prefill guarded at four rows, P host settings 80/0.21 and D 106/0.40. It has 27,833.72 total, 256.83 output per chip, P90 263.91 and TTFT 20.61 s. On 3,670 turns with matching output length, it computed 7,400,239 fewer fresh input tokens than j-ab037b8a-0926-4503-9671. Among 3,658 turns rated in both, mean concurrent generation rose from 11.09 to 14.65 streams while P90 fell from 290.70 to 265.12. In 437 local prefill forwards, logs showed zero through three active streams and never four. The 427 interrupted target cycles averaged 434.45 ms including 240.68 ms local program time and 185.65 ms with an empty device queue. The latter can include idle time without a ready request. With six active rows and no local execution, balancing on 256K context bins gives 10.076 vs 9.861 ms per cycle over 50,922 weighted cycles. Draft was 0.608 ms in both. Increased row occupancy and less fresh work are the useful leads. Compare with a pure P/D arm at fixed P and D settings before attributing the gain to local prefill.

All four observations above were short Exos diagnostics at different times with one incomplete record each. None qualifies for a dashboard promotion.

### When PP0 has no forward running

[Classify gaps](repro/pp-handoff/perreq/gapqueue29.py) after a launch by the prior PP0 batch counters. Split on client start, first token, last token and UTC seconds. For periods with samples on both D workers, use the average of all observations at each worker in that second and sum the two workers. D observations and queue snapshots need not reflect readiness. A client can wait for its first token while downstream stages run. The PP7 intersection is the part of a gap before the oldest possible return at the 12-slot limit, bounded by the next PP0 forward start. Earlier host scheduling may also overlap it.

| Window | PP0 service s | PP0 gaps s | Last queue and pending both zero s | Of those, at most 3 waiting for TTFT s | Remaining gaps with a queue or pending s | Of those, PP7 still active s |
|---|---:|---:|---:|---:|---:|---:|
| West8 PP88 | 2,687.84 | 924.19 | 376.34 | 72.98 | 547.85 | 108.87 |
| Exos CC80 target 300 ms | 442.60 | 268.10 | 192.77 | 113.50 | 75.33 | 17.29 |
| Exos CC80 target 175 ms | 479.15 | 231.66 | 184.38 | 112.27 | 47.27 | 3.78 |

West8 PP88 had a queue or pending tokens during 547.85 s of gaps with an average 37.62 clients awaiting their first token. For 541.79 s with both D logs, samples averaged 18.34 running rows, 6.03 waiting for preallocation, 23.64 in transfer and 5.45 in the ready queue. The 438.98 s outside the visible return dependency cannot be assigned to the host, KV or any single cause from these samples.

### Reducing the PP step target at CC80

Both 900 s pilots used Exos, b9836dfa27, CC80, cap 14, 1P2D with 12 chips, P64 D6+60 and the same router. Only the target and generated compile key differ. Both returned every timed request. The reported P90 excludes calls with no rate.

| Target and ID | Completed | Total / chip | Output / chip | P90 | TTFT s |
|---|---:|---:|---:|---:|---:|
| 300 ms j-cebc9e69-8814-4d31-8204 | 2,644 | 30,180.47 | 249.05 | 202.39 | 5.87 |
| 175 ms j-eba27bd7-264d-43b1-995e | 2,632 | 29,715.44 | 244.10 | 200.93 | 6.15 |

The 878.2 common seconds reverse total throughput to 29,881.79 vs 30,496.17. Common-clock output is 247.72 vs 250.65 and P90 202.45 vs 200.74. There were 299 vs 187 single reads. For 2,233 rated common turns P90 was 202.86 vs 199.96. For 2,610 equal-output turns including those without a rate the shorter target recomputed an extra 817,393 tokens. Of these 727,547 net extra came from 172 turns with gaps of at least 120 s in both arms.

Early device sample from 13:13:39 through 13:25:30 UTC. [Require a unique launch offset on every stage](repro/pp-handoff/perreq/ppalign29.py) before joining rotated logs. The last 11 forwards on each stream had no printed batch yet. Checking common prefixes retained 6,992 and 9,436 complete batches including warmup. In the shared timed slice, 3,509 vs 4,126 steps averaged 3,751 vs 3,384 new tokens. PP0 mean service fell from 126.1 to 116.2 ms and P95 from 284.0 to 201.6 ms. Useful tokens per forward second fell from 29,738 to 29,131. Over 870 common D seconds the active row and context match gave 9.135 vs 9.138 ms on 69,260 matched cycles. Keep 300 ms. The shorter policy spends more time executing and does not produce a stable service gain.

### Where did the shorter PP0 gaps go?

Both complete logs align on all eight cores, with 7,892 and 9,995 batches per stage including warmup and an additional 82 leading forwards. [Partition the common window](repro/pp-handoff/perreq/common_gaps29.py) on PP0 using the earlier 900 s cutoff and later start, trimmed to the common interior of the traces. A snapshot of queue or pending work takes priority over bootstrap. The last three rows partition idle time. The PP7 intersection is a subset of idle time. It is the overlap before the expected return could have finished, assuming no empty slots.

| Same 878.164 s | 300 ms | 175 ms |
|---|---:|---:|
| Complete PP0 calls | 4,388 | 5,241 |
| Fresh tokens in complete calls | 16,717,688 | 17,292,995 |
| Fresh tokens per PP0 service second | 30,304 | 29,472 |
| PP0 forward time, s | 551.658 | 586.798 |
| Between calls, s | 326.506 | 291.366 |
| Intersection with PP7 return, s | 25.635 | 7.389 |
| Prior queued or pending, s | 104.066 | 74.741 |
| Prior bootstrap only, s | 108.420 | 104.340 |
| None of the three, s | 114.021 | 112.285 |

The 35.14 fewer seconds between calls match 35.14 more seconds of execution by construction. On whole calls only, the additional 575,307 tokens at the old service rate cost 18.984 s. The remaining 16.122 s come from lower observed efficiency, including changes in batch and context mix. The shorter target reduced average cold recall time from 5.48 to 3.98 s on 124 and 122 different completed cold pulls of at least 65,536 tokens. The RPC portion averaged 0.443 and 0.392 s. Log timestamps except for measured RPC durations have one-second resolution. Sampled active D rows were 6.14 and 6.10 per worker over the full profiles.

[Link each large miss to its previous decoder and PP eviction](repro/pp-handoff/perreq/turn_eviction.py). Among 2,233 rated matched turns, 10 did at least 65,536 more fresh tokens at 175 ms. Six changed D with the earlier prefix marked fully stored on P's eviction record. They contributed 775,424 excess tokens and 154.84 s excess TTFT in total. This marker does not guarantee continued residence on D. Three returned to the original D after evictions within 20 ms at 13:12:09 UTC during warmup with all four writers busy. They added 316,410 tokens and their TTFT sum fell by 0.31 s. A separate same-D loss added 65,793 tokens and 108.80 s. In the reverse direction two large differences totalled 320,512 tokens. These are selected tails. Dropping all ten from both samples moved P90 from 202.86 vs 199.96 to 202.74 vs 199.82. Preserving their KV may reduce demand on P. These cases cannot explain the client P90 gap by themselves.

### Same-clock diagnostic against Junyan's next P/D run

The newest comparison, j-c6b6b037-cce5-43d9-b25d, uses three D workers and 144 clients. Terminal full-client score 27,579.31 total and 257.83 generated per chip, P90 271.59, 5,086 successful and one dropped error. Its timed window includes the entire 900 s of the Exos v3 cap-eight pilot j-fc41765f-c937-444a-9133. There is no matching single-host rerun in this window. As of this check no native peer Perfetto export was available for b25d. Device observations use the PJRT executable records on all three D workers and PP0.

| 13:49:10.802–14:04:10.802 UTC | PP8 CC80 cap eight, 1P2D | Peer CC144 cap six, 1P3D |
|---|---:|---:|
| Serving chips | 12 | 16 |
| Requests completed inside window | 2,462 | 3,824 |
| Total tokens/s/chip | 29,032.00 | 28,931.39 |
| Generated tokens/s/chip | 236.39 | 275.74 |
| Mean fresh tokens per start | 7,082 | 5,731 |
| Mean TTFT, s | 8.20 | 24.71 |
| P90 over rated starts | 275.40 | 269.22 |

The peer enables early stream headers. Over their respective full clients the runs have 255 vs five single reads. [Draft #34](https://github.com/alisachen-google/sglang-torchtpu/pull/34) showed this setting changes speed coverage. The P90 values need a matched setup. Across 1,604 equal-output turns the two-worker run consumed 2,825,082 additional fresh tokens. The 141 with gaps of at least 120 s on both arms explain 2,632,660 of the excess, or 93.2%. Recent turns were close at 2,937 vs 2,952 fresh tokens per request. The peer has P host settings 80/0.21, a 125/0.44 D host configuration, three decoders and a different store implementation. No single one of these is isolated by this comparison.

Compared to j-b6ab41e1-1fe9-4678-98d8, b25d disables decode-local prefill, enables deferred preallocation, and raises the D cache settings from 106/0.40. On 4,924 matched rated requests, P90 rises 264.28 → 271.87 and mean TTFT rises 20.43 → 20.64 s. The first D track per worker showed 437 → zero local prefills and 10.084 → 9.356 ms across all cycles. After calibrating each worker's split IDs, among 139,902 matched six-row cycles with no local work and context grouped by 256K, 10.339 → 10.290 ms, target 9.243 → 9.272 ms and draft 0.608 → 0.604 ms. These results are consistent with less interference and different batch composition. They provide little evidence of faster kernels.

### Transfer registration and missed prefixes at eight active rows

Full logs for j-fc41765f-c937-444a-9133 confirm 310.0 of 1,762 sampled decoder-seconds with a spare row, no ready work and pending preallocation. Of those, 305.8 s coincide with at least 16 transfers and fewer than 24 occupied rows. Of 1,775 observed seconds for j-45552e24-4ba2-4bdb-8878 at cap 14, the corresponding counts are 35.0 and 23.2 s at 28 transfers. At similar load over 62,517 matched cycles the main program averaged 6.135 vs 6.098 ms, draft 0.925 vs 0.935 ms, time between events 1.036 vs 0.761 ms and total 8.226 vs 7.918 ms. Against the separate unified reference with trace coverage, j-65c7a86f-a81f-4654-99d2, the six-to-ten-row match retained 52 worker-seconds with 7.87 rows and 1.936 vs 1.946 million active tokens. Target time was 9.635 vs 10.542 ms, draft 0.972 vs 0.610 ms and total 10.890 vs 11.368 ms. This limited comparison cannot establish an overall kernel advantage.

Use [turn_eviction.py](repro/pp-handoff/perreq/turn_eviction.py) with `--include-unrated` for the next comparison. Excluding turns with missing speed would reduce the observed excess against b25d from 2.825M to 1.976M. Nineteen equal-output turns with at least 65,536 extra fresh tokens contributed 2.991M before offsetting gains. Five returned to a different D with a prior full-length storage marker and added 1,405,946. Nine returned to the same D with an incomplete marker during eviction and four concurrent writers and added 1,074,165. Three had missing or different predecessors. Against the cap-14 v3 pilot, the same five D changes cost an extra 1,405,953 tokens and coincided with 156.69 additional TTFT seconds. A migration decision also changes load on the previous D. These totals are exposure estimates and give no guarantee of equivalent savings if the router preserves affinity.

### Checking step labels across new CC144 workers

The compiler assigned different program numbers even to replicas of the same job. Calibrate the split index on each D using seconds with one target label and at least two batch records agreeing on the active rows. Require ten such seconds and 95% agreement on the offset or skip the worker. The three offsets on j-c6b6b037-cce5-43d9-b25d were 0, 1, 1. The previous fixed offset excluded the first host from the matched comparison. The corrected row above includes it. The earlier 114,811-cycle comparison of the two CC96 clients is unchanged. A larger-batch run, j-a669a499-d713-4967-bee4, fails this check, so avoid applying this method to that run.

| Junyan Exos run, 1P3D | Total / chip | Output / chip | P90 | Success / error |
|---|---:|---:|---:|---:|
| j-c6b6b037-cce5-43d9-b25d | 27,579.31 | 257.83 | 271.59 | 5,086 / 1 |
| j-64d68ea4-292c-4bf0-aaf0 | 28,810.81 | 263.49 | 272.91 | 5,203 / 1 |
| j-24e2f821-3b27-4adf-804e | 28,829.42 | 269.30 | 264.79 | 5,285 / 1 |

In the first two runs the recorded server settings differed by a PP wave target decay override of zero. Across 136,090 matched six-row cycles mean time was 10.280 vs 10.263 ms and main 9.262 vs 9.228 ms. Among 4,963 matched rated turns fresh tokens averaged 5,860 vs 5,853 and TTFT 20.84 vs 19.84 s. A single staggered run with several uncontrolled conditions provides no isolated effect size for the override.

Compare the third client to the earlier hybrid j-b6ab41e1-1fe9-4678-98d8. The third changed deferred preallocation and D host cache from 106/0.40 to 125/0.44. Across 148,469 matched six-row cycles, 10.344 vs 10.353 ms. For cycles containing local work the elapsed time fell from 434 to 333 ms. The local program itself took 241 vs 239 ms. Observed time between programs fell from 186 to 86 ms. This points to testing idle time around admissions, with cache and preallocation held fixed. All three runs are diagnostics with a dropped record each.

## Dec 29 • Full-hour PP80 against the traced single-host run

| Arm and job | Serving chips | Successful / errors | Total tok/s/chip | Output tok/s/chip | P90 tok/s | Mean TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| PP8 1P2D CC80 j-baf83b2d-2e00-472c-a611 | 12 | 11,344 / 0 | 34,943.43 | 273.956 | 216.73 | 10.41 |
| Traced AGG CC48 j-65c7a86f-a81f-4654-99d2 | 4 | 4,493 / 1 | 50,933.76 | 313.125 | 152.58 | 17.76 |
| Original AGG CC48 j-f3678411-667c-4393-a297 | 4 | 4,556 / 1 | 51,970.24 | 319.33 | 156.09 | see earlier results |
| SP+EP 1P2D CC80 j-7f726fcb-df16-492d-93a0, excluded | 12 | 10,738 / 7 | 34,294.38 | 258.96 | 246.35 | 13.44 |

The new PP8 run used 476759ddb2, 3adf07f62c PP kernel, cap 14, 64 GB prefill, 6+60 decode, session affinity and the BF16 draft. Both PP and the traced unified run used simulated 3.06. The traced unified run used FP8 draft, a different hour on Exos, a different concurrency and a shared prefill/decode host. The original CC48 target is included to separate the two reference points. Neither is a randomized comparison. The PP8 result from 13:32:02 to 14:32:30 UTC was archived, verified, released and read back on the [frontier](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) and [per-dollar dashboard](http://go/cdk-portal/dash/d-f6d68140-0323-4133-aca9).

**What the throughput ratio measures.** Relative to the traced target, the new point is −31.4% on total, −12.5% on output and +42.0% on reported P90. Each completed request counts the whole prompt including reused KV. The symmetric decomposition of the 15,990.33 total gap assigns 8,127.83 to completions/s/chip (0.2606 vs 0.3101), 3,277.72 to the first-turn fraction (16.2% vs 7.4%), 191.82 to first-turn lengths and 4,392.96 to later lengths. This accounting depends on the sample and cannot measure a kernel's speedup. The client observed 1,274 single-read PP responses. The 1,270 multi-token ones without measured speed cover 1.16% of output but more than 10% of requests. Arbitrary low speeds for them could erase the raw P90 advantage. On 2,151 shared equal-output turns with speed measurements on both sides, P90 was 229.63 vs 152.52, mean TTFT 8.43 vs 20.38 s, and mean fresh input 7,048 vs 5,000. Equal lengths do not imply equal generated text.

### Cache and transport

Across 2,495 shared turns with equal output length, PP required 16,491,500 fresh tokens vs 12,056,991. 146 turns with at least 120 s between visits on both clients contributed 3,359,248 of the 4,434,509 net excess (75.8%). Fifteen turns with at least 65,536 extra fresh tokens contributed 4,589,309 before offsetting savings on other requests. Fourteen stayed on the same D. On the fifteen, mean TTFT rose from 38.50 to 64.30 s. Removing them from the measured pairs moves PP P90 from 229.633 to 229.626 and AGG from 152.523 to 152.512. Their direct cost concentrates in prefill demand and waiting. Removing samples cannot simulate the queue that would have existed with better cache hits.

PP started 2,333 writes and recorded 2,332 stored, covering 217.8M prefix tokens. The two D stores landed 66.6M and 65.5M tokens and evicted 57.6M and 57.0M. Each held about 12.17M tokens at capacity. Median occupancy was 47,292 and 47,273 of 47,520 pages. There were 745 recall offers, 710 pulls (131.4M tokens) and 125.1M tokens used at admission. The P host evicted 163.7M tokens with a stored copy and 30.5M without one. Branch coverage, physical writes, eviction events and actual misses measure different things. They must not be added. Short session hashes can collide, so proving individual D eviction requires the page lineage or an unambiguous room join.

### Scheduling

Time-weighted active client streams averaged 11.58, with p10/median/p90 of 3/11/21. The 283.85 output tokens per active stream-second compare with 175.68 on AGG. At fixed per-stream speed the output target needs about 13.24 concurrent streams across two decoders. Matching total tokens at today's request mix would require about 16.88. These fixed-speed calculations are targets for experiments. Speed changes with concurrency.

The 16,349 PP0 forward intervals covered 2,825.67 s of service and 800.90 s between forwards. Gaps included 452.10 s with work recorded at a boundary and 348.80 s without. PP7 had not finished the preceding dependency during 120.21 s, overlapping those categories. Summing those 120.21 s again would double count. On D, 618.8 of 7,021 sampled worker-seconds combined pending work and a spare execution row with pressure against the two-times-cap metadata limit. A spare row cannot prove that a request can run. The cap comparison and a host-span probe are separate tests.

### Decode cycles at similar load

Match 6–10 active rows, two observations per cell, 262,144-token context bands, weighted to 60 worker-seconds with 7.45 active rows and 1.54M resident tokens. Use the existing paired_cycles.py event classifier. Units are ms per cycle.

| Continuous decoding | Main | Draft | Speculative operations | Other | Gaps | Total |
|---|---:|---:|---:|---:|---:|---:|
| PP8 D | 9.796 | 1.019 | 0.127 | 0.001 | 0.303 | 11.246 |
| AGG | 9.892 | 0.655 | 0.034 | 0.077 | 0.090 | 10.748 |

The main-model difference favors PP by about 0.10 ms. Draft, speculation and gaps together cost about 0.67 ms more before offsets. Including AGG prefill interruptions, the AGG cycle is 11.934 ms. A 0.498 ms continuous-cycle difference is too small to explain a 31% overall gap by itself. The phase comparison does not isolate FP8 or measure PP prefill kernels against a unified prefill. Production points retain BF16.

### Simultaneous SP+EP comparison is diagnostic only

The two clients overlap for 3,219.96 s. On that clock PP vs SP yielded 36,925 vs 34,153 total and 286.14 vs 255.64 output tokens/s/chip at 215.61 vs 250.56 P90. The shared measured 8,884-turn subset had P90 216.79 vs 245.40. In the 10,569 equal-output turns PP had 15,041,850 more fresh tokens. The 609 long revisits contributed 10,598,814. Mean TTFT for the 95 large excesses was 62.11 vs 28.12 s. Seven consecutive turns of one SP session failed. The receiver's configured 3,072 pages cover only 786,432 tokens of a 1,048,576-token context. Full-context registration is now under test on both engines. A change to staging can affect the number of concurrent transfers and must be evaluated. This SP result is excluded from the frontier and replicated comparisons.

**SP failure audit.** All seven empty responses joined by router decision to seven distinct D0 rooms. Each room had a direct Raiden receive overflow and eight ranks reporting either the overflow or its propagation. The required pages were 3,242, 3,244, 3,246, 3,248, 3,259, 3,276 and 3,282. There were no additional failing rooms. Quarantined 317 objects including the merged trace, checked byte counts and digests and released the job without a frontier tag. The D landing counters for the diagnostic hour were 132.1M newly written tokens on PP vs 65.7M on SP, with 81.1M vs 164.4M already present. These counters measure distinct layouts. They motivate a reuse test. Their ratio does not measure network bytes.

**Independent load matching.** With the pilot_age29.py row/context balance on the two concurrent traces, 218,936 weighted step samples had 9.865 vs 9.100 ms per cycle. Main model 7.103 vs 7.004, draft 1.157 vs 0.933 and uncovered gaps 1.465 vs 1.034 ms. In the mean-rounded 7+ group alone (21,431 samples) the difference shrinks to 11.673 vs 11.293, including draft 1.168 vs 0.927. PP had the higher time-weighted D occupancy, 6.61 vs 5.63 per worker-second. The metadata pressure counter described above is actually lower on PP, 618.8 vs 1,096.3 worker-seconds. That limit alone cannot explain SP's P90 advantage. The same accounting shows that the difference in main model time is small for both the unified and the SP comparisons.

### Dec 29 • PP8 metadata and queue measurements at 96 clients

The matched 15-minute Exos pair j-d27a63d0-e8b0-4f53-84c6 (476759ddb2) and j-f9344cc7-b612-4132-b336 (7d625e9483) changes only the size of D metadata. [Full results on draft #17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8191357569). For 887.45 common seconds total tokens/s/chip improved by 3.79% and generated tokens/s/chip by 3.63%. P90 was essentially unchanged. All 24 tracks per job were present. The client export used for the initial analysis was byte-equal to the final one. This is a pilot with simulated acceptance, excluded from the frontier.

| Metric | Control | #17 |
|---|---:|---:|
| Finished / dropped for error / cancelled | 2,488 / 0 / 0 | 2,636 / 0 / 1 |
| Seconds including drain | 921.05 | 927.37 |
| Total and generated tok/s/chip | 28,857.17 and 240.25 | 29,881.95 and 251.80 |
| P90 tok/s and mean TTFT s | 249.80 and 14.09 | 249.44 and 12.42 |
| Sampled D seconds, mean pending, peak transfers | 1,713, 6.01, 16 | 1,802, 4.95, 23 |
| Pending, spare execution, no ready work, metadata full, pool has space (s) | 403.0 | 0.0 |
| Same execution conditions, request pool full (s) | 0.0 | 268.8 |
| PP0 service, gaps, part of gaps with visible PP7 dependency (s) | 721.65, 196.76, 28.01 | 666.13, 241.68, 28.45 |
| D main / draft / uncovered / cycle (ms) | 8.213 / 1.058 / 0.641 / 10.059 | 8.255 / 1.044 / 0.488 / 9.931 |

Use `dstat29.py ex29-ppcv96-1:8 ex29-ppmv96-1:8:24:24`. A full transfer list now means 24 instead of 16. Rows include ready, transferring and running requests. These are observations of concurrent pressure and cannot all be translated into recoverable stalls. D time uses 75,712 matched intervals per side. At 7+ mean rounded rows the intervals are both 11.677 ms. Mean active client streams rose 9.449 → 9.954 while output per stream-second went 305.13 → 303.56. D kernels did not get faster in this test.

For 2,449 same-length common turns, the patch processed 1,046,066 fewer fresh tokens. Of that, 171 turns with both return ages ≥120 s contributed 1,249,043. On the control, 19 large regressions versus the patched side sum to 3,776,519 tokens. Four of those had moved D despite an earlier stored copy, accounting for 1,745,920. In the other direction 18 large regressions sum to 2,563,573, and one had a prior copy and moved, accounting for 226,816. The assignments use the latest unambiguous server and client records. These tails change with request timing. The total cannot establish how much came from routing. On 2,094 common rated turns across 359 conversations P90 was 249.92 → 249.85 (conversation bootstrap interval for relative change −1.28% to +1.29%).

### Dec 29 • What a PP0 slot timer can tell us

Exos j-44a44d41-60de-45a4-88f1, first interrupted attempt only, 15:41:38–15:47:17 UTC. 1P2D at 96 clients, D cap 14. Diagnostic b7ef8f9b13, no throughput point. The default end-alignment was wrong by 12 launches on each stage due to truncation and in-flight work. The probe kept all original logs. [Align the common head](repro/pp-handoff/perreq/align-truncated29.py) only if all ranks have the same sequence of token buckets and exactly one possible alignment per rank. Here 82 leading forwards precede the sequence, with 5,543 of 5,543 common bucket matches on **every** stage. Rejoin this output with ppstep_join, then use [spanreader29](repro/pp-handoff/perreq/spanreader29.py) and [spanbounds29](repro/pp-handoff/perreq/spanbounds29.py) on the normalized P log. The sequence of 1,824 timed host launches matched exactly. Wall vs monotonic disagreement peaked at 51 µs. The host launch hook trailed the device submission timestamp by a median 384 µs and up to 165 ms, so intervals are clipped on the common wall clock.

Of 337.37 s from matched PP0 intervals, 203.595 s were in forward work and 133.774 s in gaps. Exact retained spans alone cover 35.2% of the gaps. The independent per-launch accounting puts the slot section at 91.37–101.46 s of gap time after allowing for truncation and rounding. That section includes receiving results on control-only iterations as well as synchronization after a launch. It does **not** establish that all 12 prior batch slots were occupied. Only 5.73 s of gap time fell in periods where both launch endpoints showed 13 occupied rows including the current launch. 69.87 s ended with only one. In 117.70 s, both endpoints showed no waiting requests. These are launch snapshots and can overlap. The older batch log's queue count differs from the launch value at 803 of 1,824 launches, so avoid using either counter as a clock. There were no reported blocked formation passes with eligible queue or chunk work. Idle passes without waiting work do not increment that counter. Truncation and in-flight state prevent any generalization to the full diagnostic until the replacement finishes.

### Dec 29 • Per-token prefill work versus time through eight stages

Two PP8 Exos trials overlap different parts of Junyan's unified Exos j-65c7a86f-a81f-4654-99d2 measurement. Compare each one only with its own part of that run. PP at 80 clients, 1P2D, versus unified serving at 48 clients. Each prefill worker uses four chips with eight TPU tracks. These measurements include effects from the rest of the running system. The PP trials do not overlap one another and do not rank the kernels.

Compare the main prefill forward program, excluding interleaved D programs on the unified host and work between forwards on PP. **Device work** is the mean duration across all eight TPU tracks per fresh token. **Elapsed** is measured separately from the first execution start through the last completion for a batch, across all ranks. The PP path includes time waiting at each subsequent stage. The sum over batches can exceed the duration of a run.

| PP build and overlap in UTC | Equivalent batches per side | Mean fresh tokens AGG / PP | AGG / PP device µs per fresh token | AGG / PP elapsed ms | PP stage service + previous batch + late launch + remaining wait, ms |
|---|---:|---:|---:|---:|---:|
| 5681544648, 08:06:40–08:21:40 | 144 | 7,977 / 7,974 | 42.03 / 21.81 | 338 / 1,973 | 1,391 + 518 + 28 + 36 |
| b9836dfa27, 08:24:40–08:39:43 | 103 | 7,673 / 7,679 | 40.45 / 23.29 | 314 / 2,150 | 1,431 + 665 + 21 + 33 |

* PP8 uses 48.1% and 42.4% less forward work on these matched large batches, yet each goes through eight stages and encounters a predecessor on the next stage. The predecessor accounts for 89.0% and 92.5% of wait after subtracting measured stage execution. Improving this wait could release a request earlier. It cannot reclaim the same amount of global TPU time because the other batch was making progress.
* Measure common support among multi-request prefill batches only. Group by exact row count, same padded bucket, 128-token fresh input bin, 8,192-token **summed** cached prefix bin and presence of a host hit. Weight a bin by the smaller count. Mean recorded prefix lengths were 71,529 / 71,483 and 67,212 / 67,437. Neither per-row attention lengths nor hidden continuations are necessarily equal. Small single-request steps with a known prefix had zero and one matched sample. Do not extrapolate to them. With bins twice as wide and no host flag, the two device-work differences were −47.2% and −40.4% over 241 and 176 weighted batches.
* The one-hour PP point from a different time has 16,350 measured steps, 82.82M fresh tokens, 95.97% bucket fill and 33.49 µs/device per fresh token averaged over its own distribution. Unified has 3,349 steps, 20.89M fresh tokens, 86.53% fill and 52.50 µs/device on its distribution. These distributions differ. Token counters on the client count full prompts, including cache hits. Neither device-work ratio predicts the end-to-end win.
* Source jobs j-d04e400d-8d3a-433a-bf23 (ex29-ppk80-1) and j-cb2d5f5d-94a7-4863-ae7c (ex29-ppo80-1). Use [unified_prefill29.py](repro/pp-handoff/perreq/unified_prefill29.py) with original trace, normalized unified events from first_track, TP0 metrics logs and an output path. Split 23 and 24 map to the 4,096 and 8,192 buckets on this build. The full bucket sequence aligned uniquely across the log and all tracks, with 3,349 pairs and no missing steps. Starts across TP ranks can skew by 295 ms. All corresponding programs overlap rank zero, all ends are within 11.2 ms of its end, and each end is nearest its paired rank-zero end. Timed input was 20,890,594, exactly the scheduler count plus the last 8,011-token batch. This difference is 0.04%.
* Use [pptracework29.py](repro/pp-handoff/perreq/pptracework29.py) in the step directory with normalized Exos Perfetto files under H/stall. On 4,696, 4,574 and 16,350 steps, every step's program labels and all eight track durations independently agreed with the log reconstruction to 1 µs. [prefill_work29.py](repro/pp-handoff/perreq/prefill_work29.py) takes the unified output and the PP .steps files where the corresponding .runs.tsv is present. The elapsed measurement excludes PP0 queue time before stage execution. The reported statistics use the multi-request rows with both host and padding controls enabled.

### Dec 29 • Which waits leave the decoders short of work?

In the PP80 full hour j-baf83b2d-2e00-472c-a611, only **230 / 11,344 turns** needed at least 65,536 new tokens. They supplied **38,436,034 / 81,732,091 (47.0%)** of the uncached input. The 70 initial turns in this group accounted for 11.67M tokens and the 160 subsequent turns for 26.76M. A subsequent turn can have new material or a divergent prefix. These are work counts, not an estimate of avoidable misses.

[Join client turns and routers](repro/pp-handoff/perreq/vacancy29.py) with a strict sequence match first. Ten session keys had one extra router decision each, invalidating the order join for 341 turns. Recover only unique matches in both directions by key, room, prompt, prefix-offer size and the start-to-first-token interval. This assigned all 11,344 turns. The first extraction joined all three server events for 11,342. Recovering interleaved records as detailed below brings this to 11,344. Of these, 55 have a first-checkpoint device+host count differing from the client cache count. We use the client for work and server counters for stage transitions.

**Moving pending work between decoders has little immediate headroom.** Count each turn as pending from client start to first token, then as streaming through client completion. On each D locally fill as many vacant stream slots as there are pending turns. In each interval, the potential for redistribution is the smaller of the remaining vacant rows and the unassigned pending turns. These are client-visible slots, not counts of executable device rows. Capacity changes, future cache hits, work outside successful turns, and changes to the arrival process are outside this calculation.

| Run | Cap per D | Mean active streams | Vacant | Vacant with local pending | Movable after filling local demand | Between P bootstrap and first checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| PP80 | 14 | 11.582 | 16.418 | 13.924 | 0.368 | 10.69–12.88 |
| PP96 control j-d27a63d0-e8b0-4f53-84c6 | 8 | 9.449 | 6.551 | 5.596 | 0.128 | 3.93–5.00 |
| PP96 #17 j-f9344cc7-b612-4132-b336 | 8 | 9.954 | 6.046 | 4.944 | 0.102 | 3.30–4.42 |
| PP52 j-9cdf51a4-a454-4f11-99bb | 2 | 2.762 | 1.238 | 0.812 | 0.163 | 0.30–0.65 |

The last column fills later phases first, using the earliest and latest possible timestamps within logged seconds. It overlaps the local-pending column. For PP80, treating all 341 initially unmapped turns as potential extra overflow without charging them any receiving capacity still gives an upper bound of 0.463 rows. The output target from j-65c7a86f-a81f-4654-99d2 would require another 1.66 active streams at PP80's current per-stream rate. The target has different load. It is a sizing calculation only. The two PP96 rows are the only simultaneous A/B here.

**Where the long requests spend time.** [Join the PP0 admission diagnostics](repro/pp-handoff/perreq/admit_wait29.py) by exact prompt and uncached length, client window, bootstrap and checkpoint seconds, and agreement with the engine's elapsed queue counter to 1.051 s. Keep unique pairs only. PP0 emits these records starting at 4,096 uncached tokens. All times below are per-call averages in seconds. Admission wait includes scheduling, resource pressure and any other work while waiting for the first admission. The residual can include chunked processing and transfer.

| PP80 group | Matched | Mean TTFT | Until bootstrap | Measured P queue | Residual | Median queue |
|---|---:|---:|---:|---:|---:|---:|
| 4,096–65,535 new | 2,161 | 22.34 | 1.83 | 16.99 | 3.52 | 0.6 |
| At least 65,536 new | 218 of 230 | 52.21 | 1.88 | 38.38 | 11.95 | 24.5 |
| Of those, subsequent turns | 153 of 160 | 54.15 | 2.07 | 40.18 | 11.91 | 29.0 |

There were only two decreases in recorded device+host coverage between bootstrap and the first checkpoint, totaling 24,064 tokens. There were 875 increases totaling 64,146,944. No large call lost 65,536 tokens between these markers. This evidence directs the prefix investigation earlier in the lifecycle. Two counts cannot exclude intervening evictions and refills.

**The time around a recall is much larger than the PP0 transfer timer.** [For 710 on-time pulls](repro/pp-handoff/perreq/pullphases29.py) out of 714 landed, mean TTFT was 18.79 s. D metadata to P bootstrap took 8.85 s. The PP0 ask-to-landing timer in the stage recall worker averaged 0.456 s. It includes local host-side detection. It does not time all eight stages. The chronological mean intervals below use integer-second event logs.

| D offer to P receipt | To evaluation | To decision | To PP0 landing | To agreement | To P bootstrap |
|---:|---:|---:|---:|---:|---:|
| 0.23 s | 1.77 s | 2.22 s | 0.45 s | 2.03 s | 2.15 s |

The timer overlaps the fourth interval. The last two intervals include later stages and waiting for scheduling. They are not isolated network costs. At ≤131,072 tokens pulled, 362 calls took 8.76 s from offer to bootstrap, versus 9.19 s for 157 above 262,144 tokens. [#38](PP8_STATIC_RESULTS.md#dec-29-0749-utc-port-allocation-and-early-cold-recalls) previously shortened one wait while lengthening the next. An earlier decision must reduce end-to-end waiting to be useful.

**Controlled metadata result.** [Compare 2,448 paired turns](repro/pp-handoff/perreq/phase_pair29.py) with equal output length and server events from both PP96 jobs. Mean request start to D metadata fell 5.579 → 3.988 s, with a conversation bootstrap interval of −2.132 to −1.075 s. The first checkpoint to client token grew by 0.197 s. Mean paired TTFT fell by 1.463 s. The pre-offer change remains negative even assigning opposite timestamp extremes. The interval on the fresh-token change includes zero. See [the measurements on #17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8192739609). The 15-minute A/B supports earlier admission. The mechanism differs from accelerating decode kernels and does not establish a cache hit improvement.

For reproduction, place the profiles as RUN.r28, the per-stage events and router log in ex29-final-events/RUN and the ppstep_parse.py output in ewave29/RUN.recomp.tsv. Use the files in repro/pp-handoff/perreq.

```sh
python3 "$PERREQ/vacancy29.py" ex29-ppf80-1.r28 ex29-final-events/ex29-ppf80-1 14 --duration 3627.21
python3 "$PERREQ/pullphases29.py" ex29-ppf80-1 ex29-ppcv96-1 ex29-ppmv96-1 ex29-ppv52-1
python3 "$PERREQ/admit_wait29.py" ex29-ppf80-1 ex29-ppcv96-1 ex29-ppmv96-1 ex29-ppv52-1
python3 "$PERREQ/phase_pair29.py" ex29-ppf80-1
python3 "$PERREQ/phase_pair29.py" ex29-ppcv96-1 ex29-ppmv96-1
```

### Dec 29 • Host eviction, decoder retention and time to refill a write slot

PP80 j-baf83b2d-2e00-472c-a611. The original line filter skipped three PP0 records appended to other log lines. [Extract again](repro/pp-handoff/perreq/rank_log29.py) from the server archives by timestamp, process header and event marker. This recovers one bootstrap, one admission and the start of push 903. All 11,344 client turns now have a unique room, offer, bootstrap and admission. The 55 device+host discrepancies, 710 timely pulls, 218 matched queue waits and 0.368 mean immediately movable rows hold up. This also reconciles every observed PP0 in-flight count through the end of the client measurement.

#### What recurrent work is associated with a host eviction?

[Join each client to the previous completed turn](repro/pp-handoff/perreq/miss_ledger29.py) under the same correlation key, allowing warmup only in history. Project the number of common 64-token blocks in the source trace into replay tokens. Of 230 turns needing at least 65,536 new tokens, 115 have at least that much estimated overlap above the measured hit. All 115 still qualify if the smaller of the old and new replay scales is used. Of these, 100 stayed with the previous decoder and 15 changed. The projection describes likely reuse. The replayed text can differ from the source.

For 112 of 115, one PP0 host eviction matched the preceding page-aligned prompt end, the 1,024-token prefix identifier on both visits and the time between the earlier admission and the current offer. At 88 such evictions the historical maximum stored length for that identifier was shorter than the old end. All 88 returned to the same D. We observed no exact-length write in the D trace before those offers. A shorter prefix may have been present.

For a stricter subset require one observed client key per identifier, the same source trace, arrival after eviction, at least a full second between admission and eviction, both scaled overlaps above the threshold, agreeing prompt and prefix fields on both visits, and both first-checkpoint hit counts consistent with the clients. This leaves 61 of 88. Prefix identifiers and lengths do not prove page identity. A matching eviction is an association.

| PP80 at the later visit | Turns | Actually computed input | PP0 full at eviction | PP0 no writes at eviction |
|---|---:|---:|---:|---:|
| Same decoder and short historical coverage | 88 | 16,555,970 | 15 | 18 |
| Strict subset | 61 | 11,678,065 | 11 | 13 |
| Strict and D reports no stored prefix | 54 | 10,319,201 | 9 | 12 |

The remaining seven strict visits received four partial offers and three missing-window indications. For 38 of 61 there was an open write slot and no observed exact-length nomination between prior admission and eviction. A branch may be incomplete on host, share a path, lack a sliding window or be in use. The trace only emits a nomination on a change. The counts do not establish that an eligible leaf was skipped.

**Historical D writes need careful timing.** Of the 54 with no stored prefix, 39 had an earlier write for this identifier on the destination. All 39 had a subsequent attributed D eviction before the current offer. In 38 the D had offered a nonempty prefix after the write and before that eviction. The median interval from the last such offer to the first attributed D eviction was 20 s. In 27 of the 38 that D eviction already preceded the *previous* visit. In 37 of the 38 it preceded the matched P eviction. This weakens the hypothesis that simply extending the very last D offer is sufficient. The D trace attributes pages on a leaf-first eviction to the most recently seen branch end and some pages are unknown.

#### What does this explain against AGG and SP+EP?

Match on client key and output length. Each short-coverage subset below also has the same preceding client key in the other replay. The counts are nested. Report PP minus reference uncached input from the two clients, independent of the source-block projection used for selection.

| Reference | All shared turns | Net extra | Same D with short coverage | Net extra | Strict | Net extra |
|---|---:|---:|---:|---:|---:|---:|
| Unified CC48 j-65c7a86f-a81f-4654-99d2 | 2,495 | 4,434,509 | 11 | 3,632,128 | 7 | 2,181,379 |
| SP+EP CC80 j-7f726fcb-df16-492d-93a0 | 10,569 | 15,041,850 | 74 | 12,538,097 | 51 | 8,877,047 |

For the 7 and 51 strict turns the sums of absolute prompt-length differences were 17 and 71 tokens respectively. Requiring **exact** input as well as output length retains 508 AGG pairs but none of the seven, and 1,381 SP+EP pairs with 11 strict turns contributing 1,403,648 of 1,737,216 extra tokens. The AGG run has different concurrency and timing. The simultaneous SP+EP run had seven errors and is excluded from publication. These comparisons localize measured work. They cannot measure the benefit of a cache policy.

#### Two separate experiments

* [#48](https://github.com/alisachen-google/sglang-torchtpu/pull/48) refreshes long, resumable whole-branch matches in the D store. With fixed arrivals and pushes and reconstructed paths, the baseline reproduced 53 of the 54 empty offers within one page. At the 512-page threshold, 19 of those 53 are predicted to gain at least 2,048 usable tokens, totaling 4,096,768 more offered above the existing hit. This subset was selected for misses and excludes harm elsewhere. The [full replay](repro/pp-handoff/perreq/refresh_replay29.py) also had eight regressions on the 9,681 agreeing calls. This is an offer calculation, before queueing, rejection and recall.
* [#50](https://github.com/alisachen-google/sglang-torchtpu/pull/50#issuecomment-8193378837) nominates a whole, host-resident branch in the completion vote, leaving the four-write and pin limits intact. [In log order](repro/pp-handoff/perreq/release_gap29.py) there were 427 transitions out of four active writes with a next start before the client window ended. The median gap was two seconds, and 334 gaps spanned at least two logged seconds. For 408 the matching next branch was proposed in the release second or the following one, including 383 with a later start second. This gives no knowledge of eligibility before release. For 15 of the 61 strict returns the P eviction fell inside such a gap. They computed 3,033,809 tokens. In both PP96 diagnostic arms the median delay was also two seconds but there were no corresponding uncovered tracked evictions during these gaps.
* [Joint check](repro/pp-handoff/perreq/link_release29.py) finds only three of those 15 among the 19 potential #48 increases. Two AGG-matched strict misses gain an estimated 618,752 offer tokens under #48. One other strict eviction between release and next start coincides with 772,355 extra tokens against AGG. These counts must not be converted into a combined throughput prediction.

To reproduce, use the original run folders as above, a trusted local source-block index built by kvcauses.py and the integrated #48 tree at 865e509040. The extraction writes a separate directory. Supply absolute paths for BASE, PERREQ, TRACES and TREE. Keep all source records private.

```sh
export BASE TRACES TREE
export PYTHONPATH="$PERREQ"
python3 "$PERREQ/rank_log29.py" "$BASE" strict-rank ex29-ppf80-1
ln -s "$PWD/peer-long48ex.r28" "$PWD/ex29-spepf80-1.r28" strict-rank/
cd strict-rank
python3 "$PERREQ/miss_ledger29.py" ex29-ppf80-1 --reference peer-long48ex --reference ex29-spepf80-1
python3 "$PERREQ/link_release29.py" ex29-ppf80-1 --reference peer-long48ex --reference ex29-spepf80-1 --refresh 47520 495 512
```

## Dec 29 • Decode timing across eight ranks and queued transfers

The three diagnostic comparisons below answer different questions. The old PP builds overlap the traced single host in time. The v3 PP profile does not. The simultaneous SP+EP profile has seven error responses and stays out of the frontier.

### What happens after the last rank arrives

Use the maximum timestamp over the eight TPU tracks at each of five boundaries, in order. Take target start, target end, next draft start, next draft end and next target start. Adjacent differences telescope to the full cycle. A phase can include synchronization and host callbacks. The rank supplying a maximum can change. Treat the measurements as phase durations. The trace does not isolate kernel execution. Combine both transitions since speculative bookkeeping can occur on different sides of draft.

We kept successive target launches of the same program on the first trace rank, with a single draft in between and no interleaved prefill. The first complete cycle **after** a unified prefill is eligible. Each second has at least 30 target launches of one split, 25 usable cycles and two matching TP0 reports with the same running count. Weight cells by the smaller number of worker-seconds in each row count and 262,144-token active KV bin. Active KV is estimated from occupancy counters. All four P/D workers aligned without an ordinal shift. All times in ms.

| Profile | Weight in worker-seconds | Active rows | Main | Draft | Transitions | Cycle |
|---|---:|---:|---:|---:|---:|---:|
| AGG CC48 | 60 | 7.45 | 9.883 | 0.585 | 0.280 | 10.748 |
| PP8 CC80 v3 | 60 | 7.45 | 9.836 | 0.929 | 0.487 | 11.251 |
| AGG CC48, light D load | 22 | 1.45 | 4.122 | 0.491 | 0.872 | 5.485 |
| PP8 CC80 v3, light D load | 22 | 1.45 | 4.585 | 1.056 | 2.725 | 8.366 |

* The first pair covers 6–10 rows. PP has 1.538M vs 1.547M estimated active tokens. Of the 0.503 ms cycle difference, draft accounts for +0.344, transitions +0.207 and main −0.048. On TC0, draft is 1.019 vs 0.655 ms. The portion of that rank's draft before all ranks start is 0.216 vs 0.165 ms, capped at its duration. The remainder is 0.804 vs 0.490 ms. Start skew alone cannot explain the draft difference. At one observation per second, the last-rank cycle difference is +0.564 and +0.540 ms with 131,072 and 524,288-token bins.
* At 1–3 rows the 2.881 ms gap is larger. Transitions account for 1.853 ms. These are load-matched profiles from different hours, revisions, draft precision settings and client loads. This decomposition cannot attribute the end-to-end throughput gap to any single stage.
* For reference, the TC0 cycle calculation reproduces 10.748 and 11.246 ms in the first pair. Requiring the **previous** draft to be uninterrupted too would omit complete cycles immediately after AGG prefill and reduce the AGG result to 10.694 ms. That extra restriction is unnecessary.

**Same-clock sensitivity.** On the earlier PP8 implementation, use the full seconds inside the first 900 s of each client and the same 6–10 row filter. The two later windows overlap heavily. They are not independent repeats. Each has only 11 worker-seconds of weight. These comparisons involve the older D target and cannot establish the effect size of the v3 backport.

| Exos PP8 job | UTC seconds of day [start, stop) | AGG / PP main ms | AGG / PP draft ms | AGG / PP cycle ms |
|---|---:|---:|---:|---:|
| j-d04e400d-8d3a-433a-bf23 | 29200–30099 | 10.104 / 11.781 | 0.588 / 0.814 | 11.009 / 12.942 |
| j-cf82b502-ba0a-4038-910c | 30221–31120 | 10.231 / 11.850 | 0.621 / 0.764 | 11.160 / 13.071 |
| j-cb2d5f5d-94a7-4863-ae7c | 30281–31180 | 10.061 / 11.884 | 0.632 / 0.825 | 10.976 / 12.993 |

### Why a busy transfer queue can coexist with few running requests

Compare j-baf83b2d-2e00-472c-a611 (PP) with j-7f726fcb-df16-492d-93a0 (SP+EP) in seconds [49103, 52322) UTC. At 1–3 rows split the gap after the main target further. Wait here is the interval from the last recorded end of block speculation until the last start of the next draft. Positive values can include unclassified device work or host scheduling.

| Match, each step adds a condition | Worker-seconds | Average pending transfers SP / PP | Cycle ms SP / PP | Wait ms SP / PP | Fraction of cycles waiting over 4 ms SP / PP |
|---|---:|---:|---:|---:|---:|
| Rows and KV | 281 | 16.98 / 21.39 | 7.485 / 8.894 | 1.436 / 2.613 | 3.66% / 25.56% |
| Also rounded transfer count | 146 | 22.54 / 22.54 | 8.081 / 9.156 | 2.150 / 3.077 | 5.57% / 31.88% |
| Also rounded preallocation queue count | 102 | 20.19 / 20.20 | 7.707 / 8.561 | 1.921 / 2.623 | 4.92% / 21.28% |
| Also preallocated occupancy in 5 pp bins | 17 | 20.00 / 20.02 | 7.977 / 8.349 | 2.123 / 2.495 | 6.97% / 26.78% |

The 102-second filter still has unequal preallocated fractions, 40.4% vs 54.3%. The tighter filter changes the population substantially. There was no comparable idle-transfer subset. This evidence points to the interval to optimize. It cannot identify a CPU routine as the entire cause.

Use just PP, with the same clock and logging checks but before weighting to SP. Of 2,380 unique first-admission matches with decoder known on PP0, 1,049 span at least one whole second between leaving bootstrap and first scheduling. Use only the interior of both timestamp estimates. The recompute diagnostic needs 4,096 fresh tokens, so many short requests have no such record. Group by the D that logged the offer. These requests already have an assigned destination and are still waiting to launch on P. Their logged presence estimates how much of the transfer queue may have no data ready. The per-room Python execution path is unobserved.

| Running rows | PP worker-seconds | Mean transfers | Waiting for PP0 | Of those, ≥64K fresh | Waiting / transfers | Mean wait ms after speculation |
|---|---:|---:|---:|---:|---:|---:|
| 1–3 | 291 | 21.20 | 12.78 | 2.44 | 60.3% | 2.570 |
| 6–10 | 94 | 13.09 | 5.41 | 0.98 | 41.4% | 0.319 |
| 1–12 | 511 | 18.44 | 10.26 | 1.95 | 55.6% | 1.608 |

**Direct KV transfers and draft outliers.** Among 655,843 PP8 draft steps 18,754 (2.86%) took over 4 ms on TC0. The corresponding SP+EP counts were 3,804 of 721,503 (0.527%). Times on slow steps summed to 154.03 and 36.96 s across workers. Of these, 31.05 and 1.29 s overlap a prior target running on at least one rank. In 118 complete PP worker minutes the direct P→D counters show 1,229,040 pages, 45,267 calls, 11,190 rooms and zero local restores. The lower and upper halves by pages averaged 6,670 vs 14,161 pages and 91 vs 98 rooms per minute. Draft outliers rose from 1.97% to 3.85%. The page count and transfer call count correlate at 0.989. Neither that association nor a slow draft proves which copy, synchronization or kernel caused the delay. These counters are separate from writing victim prefixes to decoder DRAM.

### Reproduction

Use [rank_landing.py](repro/pp-handoff/perreq/rank_landing.py) with `--seconds 3600 --save DIR` on the two CC80 clients, or 900 for a short PP run. Use the original AGG JSON with [unified_ranks29.py](repro/pp-handoff/perreq/unified_ranks29.py) and save as `peer.unified.rank29.npy`. Use the first_track.py event arrays and load_programs.py one-second tables described above. For a worker name W the three inputs in DIR are W.rank29.npy, cmp-W.events.gz and cmp-W.avg29. Run from DIR with the paths below. Use a fresh cache directory whenever inputs change.

```sh
p=ex29-ppf80-1
s=ex29-spepf80-1
python "$PERREQ/rank_cycle29.py" peer.unified "$p.decode,$p.decode2"
python "$PERREQ/rank_cycle29.py" "$s.decode,$s.decode2" "$p.decode,$p.decode2" --window 49103 52322
python "$PERREQ/rank_queue29.py" "$s.decode" "$S0" "$s.decode2" "$S1" "$p.decode" "$P0" "$p.decode2" "$P1" --window 49103 52322
python "$PERREQ/prelaunch_queue29.py" "$p" "$STRICT" "$P0" "$P1" --window 49103 52322
```

Set PERREQ to the directory containing [rank_cycle29.py](repro/pp-handoff/perreq/rank_cycle29.py), [rank_queue29.py](repro/pp-handoff/perreq/rank_queue29.py) and [prelaunch_queue29.py](repro/pp-handoff/perreq/prelaunch_queue29.py). S0, S1, P0, P1 are gzip worker logs with TP0 decode records. STRICT holds the complete rank-zero event records and recomputation joins from the preceding section. The four filtered logs used here agree with the full-log observation counts for all 14,028 worker-seconds in the one-second tables.

### How much must change to reach the single-host rates?

Use [forward_budget29.py](repro/pp-handoff/perreq/forward_budget29.py) with the PP80 step prefix, PP client export, 12, 3627.21, unified client export, 4 and 3622.11651. The **fixed-work calculation** asks how quickly PP would have to complete those exact 11,344 turns to reach each external rate. It assumes unchanged input and output volumes, 12 effective chips, and one PP0. It does not model how concurrency, client think time, acceptance or cache hit rates react to a change.

| Target tok/s/chip | PP time budget | Required reduction | PP0 service cut if gaps fixed | Service cut if gaps with work disappear | Service cut if all gaps and boundary time disappear |
|---|---:|---:|---:|---:|---:|
| 313.125 output | 3,173.48 s | 453.73 s | 16.06% | 0.06% | 0% |
| 50,933.76 total | 2,488.47 s | 1,138.74 s | 40.30% | 24.30% | 11.93% |

The PP0 interval covers 2,825.675 s in forward programs plus 800.902 s between them, with 0.633 s outside the consecutive-step accounting. Of the gaps, 452.099 s have queued or pending work at a boundary. Such work can be blocked. The last two columns deliberately give perfect scheduling more credit than it could realistically achieve. A total-throughput win at this request mix therefore needs fewer or faster PP0 forwards as well as better scheduling.

PP0 processed 82.810M scheduled tokens over those 16,349 steps. The 4,590 steps with at most 2,048 tokens accounted for 6.308M scheduled tokens and 443.62 s. The 3,017 full 8,192-token steps accounted for 24.715M and 526.34 s. Time per scheduled token was 70.33 vs 21.30 µs. Prefix length, per-step fixed costs, input padding and host traffic differ. The service numbers include repeated work and boundaries and therefore differ from the client count of fresh input. Replacing every small step with a full one is not a valid projection.

## Dec 29 • PP0 time spent processing long misses

### How much did the four evictions in 95 ms matter?

In the **earlier** PP80 pilot j-d7a045e8-7376-47a0-9491, the four matched host evictions ran from 04:57:09.315 to .410 UTC. The active writes occupied four slots with 849,920 tokens. The pull request volume was 7,424 pages (1,900,544 tokens). These numbers describe concurrent work. They do not measure 95 ms of stalled execution. The four subsequent visits returned to their respective previous decoders with no prefix offer.

Compare the first 180 s with j-6319f3d5-7d68-464d-a826, an earlier single-host reference from another time. Among 216 common turns with equal output lengths and positive generation rates, the four account for 370,939 of 578,858 extra fresh tokens (64.1%). This is a startup comparison. The later hour-long AGG reference used elsewhere in this report has a different job ID.

| Prompt tokens | Extra fresh | AGG TTFT, s | PP TTFT, s | PP queue, s | Single / all associated forwards | Single / all PP0 program time, s |
|---:|---:|---:|---:|---:|---:|---:|
| 118,101 | 117,503 | 0.344 | 6.301 | 0.0 | 12 / 15 | 1.934 / 2.602 |
| 102,821 | 100,863 | 1.345 | 4.825 | 0.0 | 11 / 13 | 1.703 / 1.925 |
| 82,386 | 76,030 | 1.020 | 4.127 | 0.0 | 8 / 11 | 1.057 / 1.623 |
| 78,335 | 76,543 | 0.826 | 6.368 | 1.4 | 7 / 10 | 0.940 / 1.527 |

The four had 38 exclusive launches (308,690 tokens) taking **5.634 s**, 6.04% of the first 93.342 PP0 program seconds and 0.95% of all 590.152 s in that pilot. Eleven mixed launches added 2.042 s of shared time. Removing those four visits from the matched client calculation changes P90 interactivity from 299.91 to 300.30. Dropping rows does not simulate serving the same traffic with hits. It shows little direct influence on that sample percentile. Effects on other clients via queueing and batching remain unknown.

### How large is the problem in the full hour?

Use the strict PP80 cohort defined above in j-baf83b2d-2e00-472c-a611. There are 16,350 timed PP0 forwards, **2,825.932 s** including the final launch which has no succeeding gap. Of 230 large client admissions, 218 map uniquely to a diagnostic and a launch. The strict cohort maps in full.

| Group | Admissions | Fresh input | Single PP0 steps | Single PP0 seconds | Mixed PP0 seconds |
|---|---:|---:|---:|---:|---:|
| Linked admissions ≥65,536 fresh | 218 | 36,855,733 | 3,239 | 687.080 | 538.410 |
| Strict same-D returns | 61 | 11,678,065 | 1,029 | **222.834** | 160.913 |
| Higher D offer in the #48 replay | 19 | 4,808,502 | 409 | 91.986 | 69.705 |
| Eviction in the #50 release gap | 15 | 3,033,809 | 294 | 67.809 | 47.906 |
| Both | 3 | 609,552 | 46 | 9.928 | 8.446 |
| Either, once | 31 | 7,232,759 | 657 | **149.867** | 109.164 |

Strict returns occupied 7.89% of measured PP0 forward service by themselves. The #48 replay projects 4,096,768 more offered tokens at 47,520 pages and 495 windows. Restricting the calculation to whole steps inside the projected additional prefix leaves 331 exclusive forwards, 2,148,352 tokens and **70.854 s** plus 54.990 s of mixed forwards. The #50 column of evidence is weaker. Timing alone cannot show that a branch could be saved while a write finished. Neither count is an estimated speedup. The same return can have other fresh work, mixed batches must still run, and earlier copies or reloads also consume time.

### Counting steps

[continuations29.py](repro/pp-handoff/perreq/continuations29.py) requires all eight stage logs to agree on the following forward ordinal, prompt, prefix and fresh counts. All 2,898 in-window diagnostics in the full hour and 690 in the earlier run agree. A chunked request can be logged again at its final chunk. Keep the largest remaining input once per request.

The scheduler processes its one partial request first and defers the pass if that request cannot proceed. Assume the linked partial request is never cancelled or retracted. Starting at admission, credit even unrelated input tokens toward completion. Until this sum first reaches the required fresh count the request must participate, including that crossing launch. Discard any suffix after this point. Count a single-row batch as exclusive and keep multi-row batches separate. Deduplicate all launch ordinals within a cohort. Among 236 large diagnostic chains in the full hour five launches overlap, all mixed. Wall time, request latency and PP0 program time are different metrics.

Use the same private inputs and working directory as the host eviction analysis. Add the two PP runs' joined steps and raw diagnostics under ewave29, and the original short AGG client profile for [incident29.py](repro/pp-handoff/perreq/incident29.py). Run with the NumPy environment, the same #48 replay tree and the local replay cache.

```sh
mkdir -p ewave29
for n in ex29-ppf80-1 ex29-ppa80-1
do
  p="ewave29/$n"
  read a b < <(awk '/^timed window/{print $3,$5;exit}' "$BASE/stall/$n.collect.txt")
  python3 "$PERREQ/ppstep_parse.py" "$BASE/stall/$n.prefill.gz" "$p"
  python3 "$PERREQ/ppstep_join.py" "$p" "$a" "$b" "$p.steps"
done
python3 "$PERREQ/continuations29.py" ex29-ppf80-1 --detail --refresh 47520 495 512
python3 "$PERREQ/incident29.py" ex29-ppa80-1 peer-ex48
```

## Dec 29 • How much write capacity goes to short paths?

In j-baf83b2d-2e00-472c-a611 the store accepted all 765 PP8 writes shorter than 4,096 tokens. [Counting PP0 trace events](repro/pp-handoff/perreq/short_slots29.py) across the recording including warmup, these writes used **1,981.90 of 6,041.53 summed slot-seconds** (32.8%) for 2,026,240 of 227,972,864 submitted tokens (0.89%). They carried 783 of 5,812 windows. Across both decoders only three of 3,037 nonempty offers were that short. The smallest of 715 successful recalls was 5,376 tokens. A short path can help a later long hit, and a slot-second can overlap three other writes and computation.

In the cohort of 38 strict returns with a free write slot at the matched eviction and no proposal at the lost length, 28 had a short nomination in the preceding five logged seconds. This measures competition in time. The rank-zero trace omits repeated nominations and does not tell us if the long path was eligible yet.

### Fixed-traffic store replay

[Replay code](repro/pp-handoff/perreq/floor_replay29.py) uses each run's own measured FULL page and SWA window capacity. The store sees the same client requests, lineage reconstructed from trace blocks, all the same long writes, local hit counts and decoder choices. Apply a minimum PP write length of 4,096 tokens ([#52](https://github.com/alisachen-google/sglang-torchtpu/pull/52#issuecomment-8194871130)) and a refresh threshold of 512 pages ([#48](https://github.com/alisachen-google/sglang-torchtpu/pull/48#issuecomment-8194977562)) separately and together. All four arms score estimated fresh input tokens over the same timed admissions in each run. Each row is an independent sensitivity check.

| Run | Writes suppressed | Reference | #52 | #48 | Both | Extra reduction from #52 on #48 |
|---|---:|---:|---:|---:|---:|---:|
| ex29-ppf80-1 | 765 | 84,010,944 | 82,991,552 | 76,099,264 | 75,381,952 | 717,312 |
| f27-pp80-1 | 826 | 75,554,229 | 68,486,837 | 67,695,797 | 64,879,285 | 2,816,512 |
| f27-pp96-1 | 845 | 80,419,575 | 73,576,439 | 68,865,015 | 67,029,239 | 1,835,776 |

The first control estimates 84.011M against the client measurement of 81.732M. For a sensitivity check retain only admissions for which the unmodified replay reproduces both logged stored and resumable lengths within one page. This keeps 9,681 / 11,330, 9,275 / 11,382 and 9,019 / 10,924. Against #48 alone, adding #52 increased usable offers on 3, 23 and 25 visits for 308,736, 998,400 and 990,208 additional tokens without a lower usable offer on those subsets. Against the original policy the combination still has 7, 6 and 7 worse offers.

**Why could suppressing short writes cost a large hit?** In the first profile a 700,016-token prompt had a measured hit of 694,016 tokens. The reference and floor-only replays both stored 2,711 pages at stream position 5,199. The floor changed which leaves remained. A later 392-page write at position 5,897 selected this handed-back branch for eviction in the floor-only arm, removing all 2,711 pages. With refresh it survived. Changes in eviction order can outweigh the number of pages omitted.

These simulations never reschedule a freed slot. Actual PP paths, recall traffic, decoder memory pressure and latency will change. Use the private directories from the earlier eviction analysis, TREE at 865e509040 and a trusted REPLAY_DIR built for these same profiles.

```sh
python3 "$PERREQ/short_slots29.py" ex29-ppf80-1
python3 "$PERREQ/floor_replay29.py" ex29-ppf80-1 47520 495 --detail
python3 "$PERREQ/floor_replay29.py" f27-pp80-1 51200 400
python3 "$PERREQ/floor_replay29.py" f27-pp96-1 51200 400
```

## Dec 29 • Where PP0 spends time on long contexts

In the PP80 hour (j-baf83b2d-2e00-472c-a611) the slowest 2,048-token launches usually read very long prefixes. Their durations closely follow the attention work in the scheduler's startup calibration. This explains why the queue can remain long even while each step processes a small number of new tokens. The write and routing analysis below asks how often we could avoid that work in the first place.

### Hold new work and row count fixed

Use a single row and exactly 2,048 fresh tokens. The queue and pending counters are snapshots and can lag the actual request order. Use 524,288 prefix tokens as the deep-context cutoff.

| Queue snapshot | Steps | Median prefix | Measured median, ms | Predicted median, ms | Median absolute error, ms | Deep steps | Deep / total program s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Queue positive, pending ≥65,536 | 870 | 583,808 | 231.80 | 231.81 | 0.71 | 724 | 174.26 / 195.38 |
| Pending <65,536 | 403 | 53,504 | 58.85 | 55.98 | 1.97 | 14 | 3.52 / 28.90 |
| Queue empty, pending ≥65,536 | 156 | 103,808 | 75.35 | 72.66 | 2.61 | 10 | 2.45 / 13.90 |

The production calibration uses a fixed cost per bucket (37.9 ms here) plus a length-dependent term of 1.619e-7 ms times the sum of **n × (prefix + n/2)** over rows, where n is the current chunk. It was recorded before the benchmark. Across 16,225 steps with invariant attention work, measured PP0 service was 2,803.43 s and the model predicted 2,682.17 s, including 1,606.91 s in the length-dependent term. Correlation was 0.9933 across all these steps and 0.9983 for identifiable single rows. The slope describes work sensitive to prefix length. Direct kernel timing would require device profiles.

The first filter transfers to three short pilots. Each comparison uses that pilot's calibration.

| Pilot | Deep / eligible | Measured median, ms | Predicted median, ms |
|---|---:|---:|---:|
| ex29-ppa80-1 | 143 / 172 | 227.73 | 228.86 |
| ex29-ppg80-1 | 107 / 139 | 223.14 | 225.32 |
| ex29-ppmv96-1 | 123 / 150 | 228.24 | 229.79 |

### How much of the difference to Junyan comes from a few visits?

Match by trace turn and output length across the 80-client PP run and Junyan's 48-client single-host hour (j-65c7a86f-a81f-4654-99d2). Include turns without a generation-rate observation. The 2,495 common turns used 16,491,500 and 12,056,991 fresh tokens respectively. For the same PP slope on both sides, summing n × (prompt − n/2) with n equal to the fresh input per turn gives **451.88 vs 256.29 PP-equivalent attention seconds**. This comparison holds the attention cost function fixed. It does not measure the AGG kernel.

Four visits account for **2,404,613 / 4,434,509 additional tokens (54.2%)** and **146.95 / 195.59 net additional modeled seconds (75.1%)**. Their 532 exclusive launches processed 1,652,500 tokens in 133.38 measured PP0 seconds. A further 83.54 seconds in mixed launches also served other requests.

| Prompt | Fresh PP / AGG | PP / AGG TTFT, s | Extra modeled attention, s | Measured exclusive PP0, s |
|---:|---:|---:|---:|---:|
| 773,663 | 773,663 / 1,308 | 83.93 / 4.49 | 48.29 | 51.04 |
| 736,877 | 736,877 / 620 | 72.88 / 5.52 | 43.88 | 40.89 |
| 686,364 | 686,364 / 40,987 | 68.59 / 259.08 | 33.72 | 29.46 |
| 644,372 | 250,644 / 20 | 48.92 / 7.78 | 21.06 | 12.00 |

In particular, the third visit had lower PP TTFT despite much more recomputation. These profiles differ in concurrency, order, hour, failures and chip count. The small overlap also prevents extrapolating those percentages to all requests. PP0 service, end-to-end throughput and P90 interactivity require separate measurements.

### When both policies matter

For a 773,663-token return the original decoder stored 765,440 tokens at 14:16:01 UTC. It offered the prefix at 14:16:47 and lost it at 14:17:06. A move to the other D followed at 14:17:25. Effective load was 10,662,463 vs 8,459,326 or 1.2604×. PP lost 772,352 tokens at 14:19:54.786 and the next visit at 14:20:55 recomputed everything.

Using the previous 766,839-token prompt and a 39.1 s interval, [#47](https://github.com/alisachen-google/sglang-torchtpu/pull/47#issuecomment-8195598156) on #45 would keep the original D. The following three samples all permit the same owner. Replaying the four decisions on each store policy gives the following final usable prefix.

| Four placements | Original retention | [#48](https://github.com/alisachen-google/sglang-torchtpu/pull/48#issuecomment-8195598321) at 512 pages |
|---|---:|---:|
| Recorded D | 0 | 0 |
| Prior D | 0 | 765,440 |

With the reassigned queries placed first and last within each second, the only timed coverage change relative to #48 alone is on the last visit. This is a fixed-traffic replay. The other placements, pushes, loads, host hits and visit times stay fixed. A real change can shift all of them. Collect both usable recall and any new imbalance on D before adopting this combination.

We also probed the opposite store on every eligible long return. Require the chosen D replay to match both logged lengths within a page. Require at least 65,536 additional tokens over current coverage at both ends of the observed second and apply the earlier strict return and projected loss checks. Fourteen visits had 2,678,528 potential additional tokens. All had a matching earlier write with no subsequent eviction attributed to that session on the other D. Branch attribution is imperfect. Eleven had moved on load 184–381 s after the prior dispatch. [#45](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8195712786) would keep eight (1,550,080) and move three (330,496) with observed effective loads and approximate token counts. The remaining three were already sticky (797,952). The migration above is a separate case because the original D had also evicted its backup.

### Reconstructing the rows

[Row reconstruction](repro/pp-handoff/perreq/rowfit29.py) uses no measured execution times. Across 16,350 PP0 launches and 26,169 scheduled rows it anchors 2,452 large initial admissions on the eight-rank diagnostics and fits 8,894 short admissions to their first checkpoint. It requires a single unfinished row at most, continued first on the next pass, no mid-chunk cancellation or retraction, page-aligned cuts, and consistent new-token, prefix and host-hit totals. It starts without a partial and ends with 106,971 tokens remaining. In short pilots, isolated one-token passes with no checkpoint may account for a residual established from token balance.

A dynamic program tracks each feasible combination of pass index, partial, unused short records and remaining isolated passes. The first fit allows a checkpoint from 20 steps before admission through 72 after and caps unfinished work by reported pending tokens. The second permits 24 steps before a stride crossing (131,072 tokens), otherwise one, and 96 steps after with no pending cap. Take the union of per-step placements. For exclusive attribution require an owner in every solution. Of 446 held-out repeated diagnostics, 446 agree with a feasible placement and 441 agree in full with every placement. Of 9,121 single-row launches 9,082 have an invariant prefix and 9,089 an invariant owner.

With these extra assumptions the 61 strict same-D returns above occupy 1,305 exclusive steps, 7,958,123 scheduled tokens and 294.97 s, plus 215.69 s shared. The earlier 222.83 s bound used fewer assumptions. These totals refer to the same cohort and must not be added. Only part of that work could be avoided even with successful recalls.

Use the same private inputs as the eviction and store replays. In the strict-rank directory use TREE at 865e509040, the router at 8affcbb67c and the NumPy analysis environment. The integrated stack at 7510f0bd77 passed 1,092 CPU tests, 359 subtests and 84 affinity tests, with six skips in the CPU suite. These checks do not establish live accuracy or speed.

```sh
export PYTHONPATH="$PERREQ:$ROUTER/sgl-model-gateway/bindings/python/src"
python3 "$PERREQ/rowfit29.py" ex29-ppf80-1 "$BASE/stall/ex29-ppf80-1.prefill.gz"
python3 "$PERREQ/top_cost29.py" ex29-ppf80-1 "$BASE/stall/ex29-ppf80-1.prefill.gz" peer-long48ex.r28 ex29-spepf80-1.r28
python3 "$PERREQ/rehome_chain29.py"
```

## Dec 29 • Faster PP programs can coexist with lower serving rates

Using one Exos clock hour, compare ex29-ppo80-1 (j-cb2d5f5d-94a7-4863-ae7c) with ex29-ppk80-1 (j-d04e400d-8d3a-433a-bf23). The baseline ran 08:24:40–08:39:49 UTC and the new kernels ran earlier, 08:06:39–08:21:52. The windows did not overlap. These were two 900 s pilots with 80 clients, 1P2D, 12 chips, cap 14, BF16 draft and the same earlier TP8 decode and router. The candidate changed the PP kernel set from 3adf07f62c to the #3020 snapshot at 105addf06d with #25, serving revisions b9836dfa27 and 5681544648. The default global block of 1,024 keys does not exercise the 4,096-key bound in #25.

| Observation | Baseline | New PP kernels |
|---|---:|---:|
| Completed / errors | 2,586 / 0 | 2,488 / 0 |
| Total / output tok/s/chip | 29,666.34 / 244.60 | 28,593.04 / 235.97 |
| P90 interactivity / mean TTFT, s | 204.80 / 6.58 | 202.17 / 7.54 |
| Total PP0 program / interlaunch gap, s | 587.96 / 314.83 | 582.96 / 317.13 |
| PP0 steps / scheduled tokens | 4,574 / 18,087,116 | 4,696 / 18,390,838 |
| Client fresh tokens | 17,760,970 | 18,278,197 |

**Hold PP work fixed.** Match only single rows with invariant prefixes. Require identical bucket, new tokens, attention work and presence of a host hit. Weight each cell by its smaller count. These figures are measured program durations in ms. The per-step maximum over stages measures the slowest program in each batch. PP stages execute in sequence and overlap other batches.

| Match | Weight | PP0 | Mean of 8 stages | Max of 8 stages |
|---|---:|---:|---:|---:|
| Exact, 802 cells | 1,106 | 104.73 → 95.72 | 101.27 → 92.91 | 106.13 → 97.54 |
| Exact, 2,048 new behind ≥524,288 prefix | 42 | 232.83 → 214.75 | 229.68 → 213.13 | 233.06 → 216.85 |
| Wider, 256 new-token and 2²⁴ pair bins | 2,339 | 100.56 → 91.30 | 97.00 → 88.38 | 102.09 → 93.05 |

At the same recorded work, the two startup calibrations (attention slopes 1.645e-7 and 1.501e-7 ms) predict 566.09 → 523.25 s using the baseline sequence and 624.26–624.38 → 576.02–576.13 s using the new sequence. The latter bounds vary the five ambiguous steps independently. The calibrated **42.84–48.25 s** difference illustrates the magnitude at fixed work. It excludes pipeline gaps and all scheduling feedback. This is not a measured serving gain.

### What changed the amount of work?

All 2,470 common turns had equal output lengths. Fresh input rose 1,076,815 tokens in that intersection, equivalent to +62.19 modeled attention seconds using the baseline slope. The four largest increases in modeled attention all moved on load in the candidate. Each stayed and recalled from its prior D in the baseline. Each selected D had a zero offer in the candidate.

| Candidate prompt | Baseline / candidate fresh | Baseline / candidate TTFT s | Prefix on prior D in candidate replay | PP0 exclusive s | #45 would stay |
|---:|---:|---:|---:|---:|---|
| 653,156 | 6,244 / 616,548 | 17.645 / 51.050 | 646,912 | 29.26 | Yes |
| 599,032 | 248 / 599,032 | 10.95 / 46.43 | 598,784 | 21.58 | Yes |
| 331,103 | 609 / 331,103 | 21.37 / 126.33 | 330,496 | 9.22 | No |
| 185,249 | 36,260 / 185,249 | 12.17 / 12.49 | 148,992 | 2.78 | No |

For the first two, 610,304 + 598,784 additional inputs give 63.80 extra modeled attention seconds. The two visits occupied 208 exclusive programs for **50.84 measured seconds** plus 32.03 s in mixed programs. Some other visits improved. The migration used sampled loads of 6,901,335 vs 5,186,148 and 6,972,378 vs 5,291,281 after 545 and 377 s. Both hosts had previously written the indicated prefixes on the prior D. No subsequent eviction was attributed to those paths. The opposite store replay found the same offer before and after the decision second. The first key has three possible branch owners, making that estimate less certain.

**Router decision replay.** Of 2,243 identified returns, 42 moved on load. Replay each independently using the same observed effective loads and adjacent prompt sizes as estimates. Every visit the patch would keep had zero offer and no recall at the original destination. No change to future decisions, write traffic or queues is modeled.

| Treatment | Moves avoided | Larger offers | Extra tokens | Strict single-owner subset |
|---|---:|---:|---:|---:|
| [#45](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8196101526) | 5 | 3 | 1,285,120 | 674,816 |
| [#45 + #47](https://github.com/alisachen-google/sglang-torchtpu/pull/47#issuecomment-8196101748) | 19 | 4 | 1,421,824 | 811,520 |

This favors testing the kernel set with #45 before the recent-session extension. It cannot show that the new kernels caused a spill or that holding traffic on the old owner will improve throughput. Check active KV, queue imbalance, actual usable recalls and output correctness alongside rates.

### Reproduction and correctness

Use [kernel_spill29.py](repro/pp-handoff/perreq/kernel_spill29.py) in strict-rank. Run the rank extractor on both pilots first. Keep TREE at 865e509040, BASE, TRACES, REPLAY_DIR, ewave29 and the original events as above. Set COLD to 682b0784e7 and RECENT to 8affcbb67c.

```sh
for router in "$COLD" "$RECENT"
do
  PYTHONPATH="$PERREQ:$router/sgl-model-gateway/bindings/python/src" python3 "$PERREQ/kernel_spill29.py"
done
```

The last-query writeback test originally reported an extra SWA write on the updated kernels. [Draft #53](https://github.com/alisachen-google/sglang-torchtpu/pull/53#issuecomment-8196175563) corrects its interpretation of page indices and checks complete suffix coverage. Serving code is unchanged. The #25 + #53 suite passed 1,421 tests and 25 subtests. The integrated stacks on the v3 decode backport (f171fba311 and 7545d49238) each passed 1,280 kernel and scheduler tests with 25 subtests, plus 1,086 wider tests with 356 subtests and six skips. These are CPU tests. Neither integrated build has measured live quality or speed in this comparison.

## Dec 29 • Chip time per generated token

Compare the [full measured windows](#dec-29--full-hour-pp80-against-the-traced-single-host-run) for PP8 j-baf83b2d-2e00-472c-a611 and Junyan's unified j-65c7a86f-a81f-4654-99d2. These two Exos jobs differ in clock hour, topology, client count, cache path and draft precision. The arithmetic explains why the client rates differ. It does not estimate a speedup. Both runs simulate 3.06 and use verify width four. P90 is higher on PP in the observed samples, so the gap here is in throughput.

| Serving chip µs per generated token | AGG CC48 | PP8 CC80 | PP minus AGG |
|---|---:|---:|---:|
| Prefill forward | 966.96 | 930.13 | −36.83 |
| Main model decode | 1,789.06 | 1,858.73 | +69.66 |
| Draft | 110.19 | 252.95 | +142.76 |
| Speculation bookkeeping | 8.85 | 29.59 | +20.74 |
| Other TPU programs | 31.11 | 97.66 | +66.55 |
| Time outside recorded TPU programs | 287.44 | 481.16 | +193.72 |
| **All serving chips** | **3,193.61** | **3,650.22** | **+456.61** |

The two draft programs cover different work. The fused AGG path combines drafting with verification and KV updates. See [program boundaries and CPU submission times](#the-program-boundaries-differ) for the combined comparison.

The last row equals one million divided by the output rate of each job. [chip_time29.py](repro/pp-handoff/perreq/chip_time29.py) clips every TPU execution interval to the window from the first timed client start through the last completion. The 8 AGG and 24 PP tracks have no overlapping intervals within a track. Divide their durations by two tensor cores per chip and the job's successful output volume. The profiles contain 4,536,698 and 11,924,352 output tokens. The program classifier is specific to these captured names and shapes. Unified prefill uses splits 23 and 24, target decode uses 1–16. PP workers are separated by role before classification.

**Scope of the residual.** Draft and time outside recorded programs account for 73.7% of the net difference. The residual covers host waits, data dependencies, idle capacity, drain and any unrecorded activity. PP accounts for 192.34 on P and 288.82 on D in this row. A rank can also wait inside a TPU program. On PP, 94.27 of the 97.66 other-program µs run on P. The [wire analysis](repro/pp-handoff/perreq/wire_intervals29.py) locates 1,599 of 1,871 rank-seconds in the PP receive interval before the corresponding upstream stage completes. It uses consecutive-launch boundaries. Those durations overlap the table and must not be added to it.

### How often we pay each cost

There were 201,121 unified and 661,859 P/D worker calls for each of target and draft, counting one eight-rank execution once. Averaged across the full job, one worker call delivered **22.557 vs 18.017** generated tokens over all active sequences. This includes boundary effects and counts client outputs, not the draft acceptance length for an individual sequence.

| Mean per track and call, µs | AGG | PP | Effect of duration, chip µs/output | Effect of calls/output, chip µs/output |
|---|---:|---:|---:|---:|
| Main model | 10,089.01 | 8,371.92 | −342.86 | +412.52 |
| Draft | 621.38 | 1,139.32 | +103.42 | +39.34 |

Use the difference in each factor multiplied by the midpoint of the other. This exactly partitions the change in a product. For each decoder program the product is mean track duration times four chips times worker invocations per output. Load, transfer pressure, shapes, precision and rank skew can all alter the mean duration. The [matched cycle comparison](#what-happens-after-the-last-rank-arrives) finds 9.883 vs 9.836 ms main and 0.585 vs 0.929 ms draft at 7.45 active rows. Improving D supply and reducing draft cost are separate targets.

Apply the same identity to prefill. Mean forward cost per client fresh input token was 211.20 vs 135.70 chip µs. PP saw 6.854 vs 4.578 fresh tokens per output. Lower measured unit cost contributes −431.57 chip µs/output and greater volume contributes +394.74. These factors include the work mix. The [shared-turn KV results](#cache-and-transport) localize unusually expensive misses. Assigning the entire volume term to offloading would overstate its effect.

For total throughput, each generated token counted with 162.663 vs 127.551 total tokens, including reused input. Multiplying by 313.125 vs 273.956 output tok/s/chip reproduces the total rates. Of the 15,990.33 total tok/s/chip difference, 5,683.67 is associated with output rate at the midpoint ratio and 10,306.66 with the differing token ratios at the midpoint rate. This is an alternative accounting to the per-request decomposition above. Never add the two.

### Where draft rank time accumulates

[draft_span29.py](repro/pp-handoff/perreq/draft_span29.py) uses all measured draft calls, including drain. Every rank within each worker has the same count. Pair by ordinal within that worker. Split each rank's interval before the last start, within the intersection of all eight and after the intersection. With no intersection, split at the last start. Each element in the table is chip µs/output.

| Draft component | AGG | PP | Difference |
|---|---:|---:|---:|
| Before the last rank starts | 29.33 | 47.14 | +17.81 |
| Eight-rank overlap | 73.18 | 191.49 | +118.32 |
| After overlap | 7.68 | 14.32 | +6.64 |

Rank start skew cannot explain the entire difference. The shared interval still includes possible synchronization, input dependencies and transfers. The median of mean rank durations is 608 vs 844 µs. P99 is 1.09 vs 7.67 ms. The 202 vs 36,760 calls whose rank mean exceeds 2 ms account for 3.65 vs 65.18 chip µs/output. That is 43.1% of the draft gap associated with the set of long calls, including normal per-call cost. It is not a projected saving. Identifying the reason requires comparison with the same draft precision and transfer path.

### Two simultaneous slices of the unified hour

Compare the two 900 s PP pilots plus drain against the matching portion of the same unified trace. PP used the earlier decoder revision in both. Within AGG, allocate a request's generated tokens uniformly between its first token and completion, using a point at completion for an empty time interval. Assigning all outputs by request start or end gives a boundary sensitivity check. Figures are PP minus unified chip µs per generated token.

| PP pilot | Prefill | Target | Draft | Speculation | Other | Residual | Total | Unified output rate sensitivity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New PP programs j-d04e400d-8d3a-433a-bf23 | −196.70 | +442.73 | +164.59 | +23.97 | +113.30 | +436.68 | +984.56 | 304.94–357.60 |
| Original PP programs j-cb2d5f5d-94a7-4863-ae7c | −0.35 | +404.66 | +161.69 | +24.63 | +126.12 | +250.94 | +967.69 | 294.59–346.65 |

The intervals overlap AGG at different stages of its replay. No result from these slices is a full-hour point or a causal comparison of PP builds.

### Equal-length prefill work on the same clock

[same_work29.py](repro/pp-handoff/perreq/same_work29.py) matches only complete launches in the inner 899 s of each pilot. For a single row with 8,192 scheduled new tokens, require identical context length, shape and presence of a host hit. Average each engine within each cell and weight by the smaller of the two counts. PP service is the sum of stage forward durations and elapsed time starts at dispatch. AGG elapsed time spans its TPU launch. The two clocks start at different points in the data path. The per-rank program mean on the same four physical chips measures simultaneous device capacity. Several PP microbatches can be in flight together.

| PP program | Cells / weight | Mean prefix | AGG / PP mean rank ms | PP0 ms | Sum of PP stages ms | AGG / PP elapsed ms |
|---|---:|---:|---:|---:|---:|---:|
| New | 48 / 51 | 54,352 | 304.22 / 155.80 | 158.25 | 1,246.40 | 306.14 / 1,873.23 |
| Original | 22 / 22 | 51,025 | 298.27 / 167.52 | 170.87 | 1,340.19 | 299.68 / 2,154.73 |

New PP spends 127.71 ms before the first program, 439.07 ms waiting behind predecessor work on downstream stages, 14.52 ms on late launch and 45.52 ms on other intervals. The 48.79% reduction in mean rank time applies only to this subset. For prefixes below 65,536 the 31 weighted observations take 275.58 vs 119.77 ms. The remaining 20 take 348.60 vs 211.65 ms. A descriptive linear fit on these cells gives 118.92 vs 146.62 ms per billion attention pairs. Contexts span 0–158,208. Do not extrapolate the slopes or interpret the difference between the two PP rows as a build speedup. The [direct PP comparison](#dec-29--faster-pp-programs-can-coexist-with-lower-serving-rates) matches the builds against one another.

With mixed rows, match shape, row count, presence of a host hit, 256-token bands of new work and bands of 2²⁴ attention pairs. Normalize mean rank time by new work. The reductions are 46.43% and 42.65% with weights 221 and 127. Halving both bin widths gives 47.19% and 43.44% with weights 155 and 81.

[unified_rows29.py](repro/pp-handoff/perreq/unified_rows29.py) reconstructs work by conservation from ordered completions, scheduled tokens and prefix counters. Each row contributes n × (prefix + n/2) for n new tokens. At each boundary add the change in work already done on the single possible partial row. Assumptions include continuation first, ordered completions and page-aligned cuts. The nearest first-token timestamps can lead or lag device ends. Within the fixed segments a second search on the counts and completion order found one partition each. The reconstruction uses 3,311 of 3,349 launches and 4,476 successes. It excludes step 1,092 near the failed response and the final 37 launches. Work backwards from closed step 1,768 to recover the open partial at entry to step 1,093. Excluding that reconstructed interval reduces the exact weights to six and 22, with reductions of 45.02% and 43.84%. The mixed weights are then 47 and 127, with reductions of 42.97% and 42.65%. This is a model of the observed row counts. Device times were never used to fit the work.

## Dec 29 • What the CPU submitted before the decoder ran out of work

### The program boundaries differ

The newer fused AGG branch begins its logical step with the target and calls the fused verification and draft program afterward. See [the step at #3020](https://github.com/sgl-project/sglang-torchtpu/blob/105addf06d441aafed728c09dfafb6343d2d0fcb/sglang_tpu/experimental/speculative/block_spec_worker.py#L252-L314). The PP and SP decoders in this comparison prepare the draft before the target and run a separate commit afterward. For this reason **draft** in the accounting table names the traced program. It does not isolate draft matrix multiplies. The combined draft and speculation categories cost **119.04 vs 282.54 chip µs/output**. The difference of 163.50 includes fusion, precision and synchronization. The best comparable phase is the entire interval between consecutive main-model programs. Some of that work overlaps scheduling.

### Host scheduling on all ranks

[pjrt_submission29.py](repro/pp-handoff/perreq/pjrt_submission29.py) joins five workers' raw PJRT schedule starts, finishes and completions to the rank arrays from [rank_cycle29.py](repro/pp-handoff/perreq/rank_cycle29.py). Run with `--extract` once, then rerun from the same private directory. Match each recorded program end to the corresponding rank's completion log at end + 1 µs and require agreement of the split identifier within that rank. Ranks may number identical programs differently. Check the previous study's exact cycle counts and mean cycle time for every selected second. Both separate and combined extraction reproduced the same table.

We recovered the scheduling records of 201,611 AGG, 656,061 PP and 721,725 SP draft calls on all ranks within the available rank arrays. The latter cover the nominal timed portion, without the full PP and SP drain. Keep stable seconds from the earlier study, with at least two row observations. Interleaved AGG prefills are excluded. Each worker contributes the following four measurements.

* Start and completion are the latest corresponding execution-track boundaries across eight ranks.
* Submit time is the last rank's **finish scheduling** timestamp for the next main-model program, measured from this main model's start. It includes time when the TPU is busy.
* Late is the fraction of cycles where that finish timestamp is later than the recorded end of the current main model. Another program can cover some or all of the interval.
* Between is the elapsed time from this main model's end to the next main model's start. It includes draft, commit, other device work and waits.

| Matched pair | Rows | Weighted worker-seconds | Submit ms | Late | Main ms | Between ms | Cycle ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| AGG | 7.45 | 60 | 4.051 | 2.4% | 9.883 | 0.865 | 10.748 |
| PP | 7.45 | 60 | 6.542 | 10.5% | 9.835 | 1.416 | 11.251 |
| AGG | 1.45 | 22 | 4.546 | 69.7% | 4.122 | 1.363 | 5.485 |
| PP | 1.45 | 22 | 8.003 | 89.5% | 4.585 | 3.781 | 8.366 |
| SP+EP | 6.79 | 53 | 6.561 | 11.4% | 9.645 | 1.364 | 11.009 |
| PP | 6.79 | 53 | 6.818 | 13.0% | 9.842 | 1.470 | 11.312 |
| SP+EP | 1.68 | 281 | 7.074 | 84.7% | 4.835 | 2.651 | 7.485 |
| PP | 1.68 | 281 | 8.598 | 91.9% | 4.929 | 3.964 | 8.894 |

The two SP comparisons use the same clock and BF16 draft as PP. The SP run is diagnostic due to the previously recorded seven failed responses. On the light SP/PP match, the **next draft** finished scheduling at 5.902 vs 7.428 ms. The gap from that submission to submitting the next target was essentially equal at 1.172 vs 1.170 ms. This locates the delay before draft submission. On the high-load pair, draft submission occurred at 4.932 vs 5.189 ms. A fixed dispatch saving cannot be scaled across loads.

A different number of draft launches queued in AGG can follow directly from its different graph ordering. At 7.45 rows, the next target was already submitted before the earliest start of the current target in 0.0% of cycles in both arms. The data do not justify adding an extra decode step in flight. Every KV lifetime fence still applies.

### Controlled host-side changes

[Draft #54](https://github.com/alisachen-google/sglang-torchtpu/pull/54#issuecomment-8197163606) isolates the three runtime dispatch settings used by the single-host recipe. [Draft #55](https://github.com/alisachen-google/sglang-torchtpu/pull/55#issuecomment-8197201279) adapts the result-copy affinity approach for the asynchronous decoder. The timing study predates both changes. Compare control, dispatch, dispatch with main-thread pinning and the same pinned configuration with a dedicated copy core. Verify actual installs, affinity masks, request outcomes and KV before extrapolating any service impact.

## Dec 29 • An FP8 P/D comparison and the time before dispatch

### Junyan's own fused disaggregated path

Compare one measured hour per BF16 arm and the FP8 single-host hour already described, plus Junyan's 1P3D CC144 cap-six diagnostic j-64d68ea4-292c-4bf0-aaf0. The latter had 5,203 completions and one error, 28,810.81 total and 263.49 output tok/s/chip, P90 272.91. Its three decoder logs each contain eight scheduler pinning lines, eight Dynamo parameter installation messages and records of direct dispatch with the lean wrapper. The P/D profiles do not hold the number of workers, concurrency, host memory or graph scheduling fixed. Different split labels identify the same row counts on different workers. Validate that mapping separately on each worker before matching.

Use the [same cycle boundaries](#what-happens-after-the-last-rank-arrives) on all eight ranks. The four-way match has **39 weighted decoder-seconds**, averaging 3.08 active rows and 0.72–0.74M estimated active tokens. Each column of time is in ms. Only main, draft and transitions add to the cycle. Submit is the host timestamp described above.

| Configuration | Cycle | Main | Draft program | Transitions | Submit |
|---|---:|---:|---:|---:|---:|
| AGG FP8, j-65c7a86f-a81f-4654-99d2 | 7.210 | 6.062 | 0.519 | 0.629 | 4.311 |
| PP8 FP8, j-64d68ea4-292c-4bf0-aaf0 | 7.809 | 6.159 | 0.519 | 1.130 | 5.501 |
| PP8 BF16, j-baf83b2d-2e00-472c-a611 | 9.328 | 6.548 | 1.007 | 1.774 | 7.395 |
| SP+EP BF16, j-7f726fcb-df16-492d-93a0 | 8.714 | 6.459 | 0.869 | 1.386 | 6.876 |

The two FP8 draft programs take the same time to three decimal places. **0.501 of the 0.599 ms** extra cycle time lies between the traced programs. Of this, 0.499 ms is between the end of the fused draft and the next main-model launch. The BF16 paths do more waiting before the draft. These programs have different boundaries. In particular the BF16 paths also run separate speculative work.

Adding four more FP8 P/D jobs narrows common support to 32 weighted decoder-seconds at 2.81 rows. AGG has 6.820 ms per cycle and 0.522 ms draft. Across the five FP8 P/D arms the cycle is 7.186–7.697 ms, main 5.682–5.697 ms, draft 0.508–0.518 ms and transitions 0.983–1.502 ms. The other four are j-b6ab41e1-1fe9-4678-98d8, j-2dd789ac-3b50-4451-ad39, j-12e7bf43-5d2f-4b6e-a043 and j-ab037b8a-0926-4503-9671. The first has local prefill interruptions. On TC0 its three workers ran 115, 153 and 169 local forwards within the export bounds. Removing affected cycles matters. All five jobs used the FP8 draft setting and the wrapper, direct call, graph attribute and scheduler pinning settings on D. This cross-hour sample supports isolating dispatch and transfer handling alongside draft cost. It cannot separate their causal effects.

### Three P/D jobs on the same clock

Restrict the first table's three P/D jobs to complete seconds from 13:56:22 through 14:16:49 UTC (seconds of day [50182, 51410)). All three use simulated acceptance 3.06. The clients had different concurrency, and the SP+EP and FP8 clients had errors. These measurements are diagnostic.

| Running rows, weight | FP8 PP / BF16 PP / BF16 SP cycle | Main | Draft | Transitions | Mean transfers pending |
|---|---:|---:|---:|---:|---:|
| 1–3, 62 | 6.330 / 8.949 / 7.390 | 4.477 / 4.933 / 4.841 | 0.491 / 1.105 / 0.964 | 1.361 / 2.912 / 1.584 | 9.94 / 21.74 / 16.34 |
| 4–6, 25 | 9.366 / 9.761 / 9.503 | 8.067 / 8.268 / 8.099 | 0.553 / 0.845 / 0.757 | 0.746 / 0.648 / 0.647 | 8.85 / 15.94 / 13.86 |
| 1–6, 87 | 7.202 / 9.182 / 7.997 | 5.509 / 5.891 / 5.777 | 0.509 / 1.030 / 0.905 | 1.184 / 2.261 / 1.315 | 9.63 / 20.07 / 15.63 |

Holding transfer depth in bins of four leaves only 12 weighted seconds across all three arms. Their cycle means are 7.940 / 8.430 / 8.362 ms on that different mix of 3.25 active rows. Do not interpret the change in the gap as an effect of adjusting a queue limit.

### Earlier than PJRT scheduling

For each BF16 cycle measure the interval from latest target end to latest start of the following draft. Clip the latest rank's **start scheduling** timestamp to this interval. The first part, in the table below, includes any outstanding commit, host work and dependencies before all ranks have reached submission. For an additional check, record the earliest scheduling timestamp across ranks relative to the current main model start. The spread ends at the last rank's scheduling start. The final column measures latest scheduling finish minus latest scheduling start. That duration can overlap the prior graph. The identity for clipped ranges is checked on each cycle.

The following table goes back to the two BF16 runs at 1–3 rows over [49103, 52322) UTC. Values are SP+EP / PP in ms. Rounded transfer, queue and occupancy filters match the earlier [transfer-queue table](#why-a-busy-transfer-queue-can-coexist-with-few-running-requests).

| Cumulative match | Weight | Cycle | Before all ranks reach draft scheduling | First scheduling | Spread | Scheduling tail |
|---|---:|---:|---:|---:|---:|---:|
| Rows and KV | 281 | 7.485 / 8.894 | 1.548 / 2.737 | 5.582 / 7.132 | 0.279 / 0.251 | 0.041 / 0.045 |
| Add transfers in bins of four | 177 | 7.961 / 9.020 | 2.021 / 2.909 | 6.239 / 7.315 | 0.262 / 0.252 | 0.041 / 0.045 |
| Replace bins by rounded transfers | 146 | 8.081 / 9.156 | 2.289 / 3.219 | 6.540 / 7.592 | 0.249 / 0.238 | 0.041 / 0.045 |
| Add rounded preallocation queue | 102 | 7.707 / 8.560 | 2.058 / 2.764 | 6.093 / 6.979 | 0.268 / 0.240 | 0.041 / 0.045 |
| Add preallocated fraction in five-point bands | 17 | 7.977 / 8.349 | 2.291 / 2.628 | 6.286 / 6.827 | 0.333 / 0.242 | 0.042 / 0.046 |

On the 102-second comparison, the first rank reaches scheduling **0.886 ms later** on PP. Its spread is 0.028 ms shorter. The region to profile is ahead of the first draft submission. There is no evidence here for a dominant slow final rank or for spending the entire difference inside PJRT submission. At 6–10 rows matching just rows and KV the pre-submission portion is 0.393 / 0.350 ms over 53 weighted seconds. The high-load case gives much less opportunity to hide more work this way.

For the [CC96 metadata pair](#dec-29--pp8-metadata-and-queue-measurements-at-96-clients), use [55772, 56658) for the client windows and the previously extracted 900-second rank arrays. At 1–3 rows and 93 weighted seconds, transfers average 11.92 vs 16.54, time before all ranks reach scheduling 2.721 vs 3.281 ms, and cycle 9.330 vs 9.929 ms. With transfer bins of four, only 35 seconds remain. Those times are 2.247 vs 2.250 and 8.614 vs 8.693 ms. The overall throughput gain from more metadata can coexist with slower lightly loaded cycles. A larger pool with fewer queue scans per forward is worth a separate test.

### Reproducing the joins

Use [fused_pd29.py](repro/pp-handoff/perreq/fused_pd29.py) and [host_phases29.py](repro/pp-handoff/perreq/host_phases29.py). In the order above the peer tags are aaf0, 98d8, ad39, hop and high. Place the raw exports as described in the script. Pass `--cache .` when creating the earlier rank_cycle29 and rank_queue29 tables and `--save` to pjrt_submission29.py. Use the AGG stub `real29b.unified` throughout. Then run the following from a new directory one level under its workspace with PERREQ on PYTHONPATH. BASE points to the directory above stall. Use local gzip logs only. No TPU credentials are required for these calculations.

```sh
python "$PERREQ/fused_pd29.py" --extract
python - <<'PY'
from fused_pd29 import show
show(["sp", "pp"], (1, 3), (49103, 52322), trbin=4,
     columns=["bs","nt","tr","wall","d_before_scheduling","d_first","d_skew","d_span"])
show(["sp", "pp"], (6, 10), (49103, 52322),
     columns=["main", "draft", "wall", "d_before_scheduling"])
PY
```

### Decoder polling controls

In the two BF16 hour-long runs the decoder checked for arrivals every iteration. PP uses pipeline transfers and a separate 60 GB stage store. SP+EP uses the non-pipeline Raiden path. Before an end-to-end comparison, measure the Python code in isolation. [raiden_interval29.py](repro/pp-handoff/perreq/raiden_interval29.py) builds a real scheduler polling gate, pipeline manager and receivers on a single CPU thread. Run from the serving repo with the CPU test dependencies and PYTHONPATH=python:. The dummy engine always returns empty completions. There is no host offload channel, real network or collective in this measurement. Polling frequency changes, while the receiver population stays fixed. The test asserts the number of polls and continued room liveness. Each cell is rank 0 / rank 1 in CPU µs per iteration at 22 rooms, half waiting and half accepted, median of nine samples after two warm-ups.

| v3 revision | Every step | Every other step | Every fourth step |
|---|---:|---:|---:|
| Control c4a9818068 | 513.63 / 554.90 | 258.89 / 278.87 | 129.89 / 140.17 |
| [#19](https://github.com/alisachen-google/sglang-torchtpu/pull/19#issuecomment-8198025131) 0f49f784a7 | 345.96 / 409.07 | 177.04 / 205.47 | 88.08 / 102.58 |
| [#51](https://github.com/alisachen-google/sglang-torchtpu/pull/51#issuecomment-8198025266) 9668ab053b | 358.18 / 394.74 | 180.52 / 199.62 | 91.27 / 101.21 |
| #51 + #19 bb8994ec82 | 300.86 / 327.50 | 151.89 / 165.65 | 76.39 / 84.00 |

The control is 476759ddb2 plus the [#57](https://github.com/alisachen-google/sglang-torchtpu/pull/57#issuecomment-8197987804) recipe comparison, fixtures and tests. Serving code is identical. On the integration, interval two alone saves 0.255 / 0.276 ms in this probe. Applying both code changes with the original interval saves 0.213 / 0.227 ms. These are overlapping opportunities. The [public review measurement](https://github.com/alisachen-google/sglang-torchtpu/pull/57#issuecomment-8197987804) at cd8c523e37 used the same script on a different revision. The per-iteration reductions cannot be converted to a throughput or delay prediction. A skipped admission pass can leave work waiting, especially if a transfer completes during a long forward.

### Dec 29 — BF16 draft projection schedule

The mean of the eight per-rank draft durations has a long tail. With four to six active rows in the BF16 runs over [49103, 52322) UTC the PP pair of decoders has 16,119 calls, 744 µs median, 5,309 µs p99 and 939 µs mean. Of those, 3.29% exceed 2 ms and account for 17.45% of this sum of durations. The SP+EP pair has 18,747 calls, 708 µs median, 2,565 µs p99 and 818 µs mean. This cut requires at least two stable readings of batch size per second and all ranks. It does not match KV traffic or estimate how much end-to-end time a projection optimization saves. Run [draft_profile29.py](repro/pp-handoff/perreq/draft_profile29.py) next to the rank and submission arrays to reproduce.

[Draft #58](https://github.com/alisachen-google/sglang-torchtpu/pull/58#issuecomment-8198442197) at 879f198f02 advances the next weight copy to the point immediately after the wait for the current tile. The same number of bytes and ring slots remain. Of 410 BF16 DMA starts per rank, six initialize the stream and 404 moved earlier in product order. FP8 has 285, four and 281 respectively. Primitive counts, dot shapes, weight source order and wait positions matched across 48 complete five-layer Pallas traces before lowering. All 32 CPU interpreter result hashes matched the parent b9bdc5a64d. Hardware timings and token parity are pending.

Set PERREQ to the absolute path of [the diagnostic scripts](repro/pp-handoff/perreq). Run this in each clean worktree with distinct OUT paths, then use [compare_draft_graph29.py](repro/pp-handoff/perreq/compare_draft_graph29.py) with the two JSONL paths and compare both .values files. PYTHONPATH must resolve the current worktree on each run.

```bash
export PYTHONPATH="$PWD/python:$PWD"
python "$PERREQ/draft_values29.py" > "$OUT.values"
for width in 4 8; do
  for weight in bfloat16 fp8_e4m3; do
    for ((b=1;b<=64/width;b++)); do echo "$b,$weight,$width"; done
  done
done | xargs -n 8 python "$PERREQ/draft_graph29.py" > "$OUT.jsonl"
```


## Dec 29 • Repeated projection reads and simultaneous draft tails

### Sliced DFlash projection

The PP and SP CC80 decoder logs all confirm a BF16 copy for the 31 linear layers in the fused draft kernels. The [Torch entry](https://github.com/alisachen-google/sglang-torchtpu/blob/3c50bad795a4ef16135a0f6bbba9d4b34ed1ab22/sglang_tpu/megakernels/dflash_megakernel/torch_ops.py#L108-L134) uses the same full projection at every rank on the parent. [Draft #59](https://github.com/alisachen-google/sglang-torchtpu/pull/59#issuecomment-8199063475) assigns 256 of 2,048 columns to each rank, using the existing collective to gather both sets of convolution deltas. This adds ten all-gathers and brings the following logical reads per rank and draft step. Counts exclude final head, KV and other buffers. The FP8 weight path stays unchanged.

| BF16 draft | Full | Sliced |
|---|---:|---:|
| Weight tiles | 285 | 255 |
| Weight DMA starts | 410 | 350 |
| Logical projection bytes | 1,405,091,840 | 1,111,490,560 |
| Maximum VMEM budget | 47.02 MiB | 47.55 MiB |

[Earlier refill](https://github.com/alisachen-google/sglang-torchtpu/pull/58#issuecomment-8199073545) composes with the slices. CPU-hosted JAX export with TPU7x metadata passed all 48 BF16-weight profiles in each of four versions. All outputs have identical shapes and types with distinct tags per variant. The serving closure was captured before TorchTPU registration. This establishes exportability only. It cannot measure final compilation, communication cost or serving performance.

The distributed projection check ran both attention and MLP projections on 8, 16, …, 64 rows with eager and on-wait completion. It uses the nested kernel helper, two projected outputs, rank-specific columns, and paired gather with eight virtual CPU devices. JAX's TPU interpreter cannot apply a reference bitcast when calculating DMA bounds, so the distributed side receives the equivalent prepacked words. The reference uses the unsliced BF16 view. All 18,874,368 expansion input comparisons agreed bit for bit in each of the two schedules. This counts repeated results across ranks and modes. The real token and static KV checks still require TPU runs.

### Decode tails near long transfers

Start with the same 1P2D hour pair, [49103, 52322) UTC, PP **j-baf83b2d-2e00-472c-a611** and SP+EP **j-7f726fcb-df16-492d-93a0**. The SP arm had seven request errors. Across adjacent complete draft and target sequences in the available rank arrays, 11,302/564,653 PP draft calls and 1,741/651,743 SP calls have a mean rank duration above 5 ms. On those calls the median time in common across all eight ranks is 5.558 vs 1.411 ms. Only 12.91% and 12.81% have a TC0 index copy start within 20 ms of the TC0 draft start. An index copy is a generic device program. These counts do not capture independent native KV transfers.

A stronger comparison uses the actual decode selected for a request. Use its store offer, the router room, PP0 bootstrap and admission, plus the client stream timestamps. The **shared interval** begins at the latest of the eight draft starts and ends at the earliest finish, with a floor of zero. It includes dependencies. A tail below refers to an interval longer than 4 ms. Anchor calls by TC0 start in [−1, −0.5) s relative to the client first token, an exploratory window picked from the PP80 profile. Compare the other D over the same wall interval. Count a call only once per D and drop windows exposed on both D workers at once. No log identifies the exact per-room H2D start in this profile.

In the PP hour, 208 requests had at least 65,536 fresh tokens in the interior of this clock interval. D-local versus other-worker tail rates were 6.88% vs 1.25%. The 117 SP requests show 0.08% vs 0.16%. Two earlier PP pilots show 7.66% vs 1.38% and 7.70% vs 1.27% on 50 and 47 requests respectively. A sensitivity check pairs 72 PP and SP turns whose prompt and freshly computed counts each differ by less than 256. Rates are 5.70% vs 0.96% on PP and 0.11% vs 0.11% on SP. This comparison confirms a local association. Timing by first token could select different execution phases between arms.

### Most incoming pages follow a small amount of new work

At positive decoder radix hits Raiden logs the held token count and the number of pages requested. All 8,410 logged hit records matched to PP client turns satisfy held pages plus requested pages equal to the prompt rounded up in 256-token pages. At a missing record we assume the whole prompt was requested. This is a **per-room estimate**. To audit its scale, aggregate the estimates by first token in successive complete landing counter intervals.

| CC80 PP worker | Intervals | Actual / estimated rooms | Actual / estimated FULL pages | Actual / estimated calls | Page correlation |
|---|---:|---:|---:|---:|---:|
| D0 | 53 | 5,689 / 5,688 | 545,835 / 545,738 | 20,553 / 20,550 | 0.992 |
| D1 | 53 | 4,845 / 4,843 | 587,857 / 587,790 | 21,315 / 21,312 | 0.990 |

The totals differ by 164 pages in 1,133,692. Boundary-straddling rooms and missing logs can give offsetting errors. Both landing counters recorded zero local restores. Separately, take all 10,609 paired PP turns with first token in [49106, 52320). The estimate totals 1,159,252 pages here. This sample includes the partial minutes excluded above.

| Client and D condition | Turns | Estimated pages | Share |
|---|---:|---:|---:|
| At least 65,536 fresh input tokens | 208 | 145,486 | 12.55% |
| Fewer than 8,192 fresh, D requests at least 256 pages | 770 | 730,902 | **63.05%** |
| Remaining | 9,631 | 282,864 | 24.40% |

On the middle row PP0 recorded 179,296,768 host hit tokens, 6,721,792 device hit tokens and 1,538,687 fresh. They reconstruct the prompt exactly on every turn. Only 50 of these requests have any device hit. The portions already resident on P beyond the D prefix cover at most 25,278 of those 730,902 pages. This limits how far an earlier send of P's device hits can go. On 390 of the 770 requests the bootstrap reported a successful recall. These 390 account for 351,393 pages back toward D. A host copy held for P uses stage layout. Its presence does not establish that D can directly use it for local attention.

The middle row's D-local vs other-worker tail rates are 7.12% vs 1.03%. Match by D, draft executable, rounded active rows, active KV in 262,144-token bins and pending transfers in bins of four. Each stratum receives the smaller number of calls as weight. The 7,376 calls of weight average 6.36 active rows on each side, 1.077M vs 1.069M active KV and 15.00 vs 15.03 transfers. Tail rates remain 7.41% vs 1.37%. The cycle increases from 11.121 to 12.711 ms. The prior main-model span on the latest rank grows by 0.577 ms, the latest-start to latest-end draft span by 0.784 ms, and the two transitions by 0.228 ms. This local difference cannot be applied to the entire run. In the [+0.5, +1) s window the raw tail rate is 1.48% vs 1.54%.

### Does a smaller copy fix that cost?

[Draft #21](https://github.com/alisachen-google/sglang-torchtpu/pull/21#issuecomment-8198999753) has the independent simultaneous 32 and 24 MiB pilot comparison. Among the 31 matched large-fresh turns, changing to 24 MiB reduced local tail rate from 5.97% to 2.56%. The cycle below 100 ms moved from 10.431 to 10.516 ms. For each turn, sum the positive part of shared interval duration minus 1.5 ms and subtract the corresponding sum at the other D. The between-job reduction averaged 11.52 ms per turn. A descriptive conversation bootstrap gives [3.52, 21.78] ms. Widening the observation to [−3, 0) s gives [−1.37, 72.85]. Turns can share time windows. These data support reducing the unnecessary pages before another cap change. Retain the current production setting.

### Reproduce the comparisons

Use [draft_export29.py](repro/pp-handoff/perreq/draft_export29.py) from each checkout with the checkout and its python directory on PYTHONPATH. Pass arguments of the form `1,4,bfloat16,1,bfloat16` for request count, width, KV type, expected slice flag and weight type. Sweep widths four and eight, b from one through 64 / width, BF16 and fp8_e4m3 KV, BF16 weights. Save stdout into *.micro files per variant. [check_draft_export29.py](repro/pp-handoff/perreq/check_draft_export29.py) takes the four output directories in order b9bdc5a64d, 879f198f02, 3c50bad795, 19fc888b10. Run [draft_projection29.py](repro/pp-handoff/perreq/draft_projection29.py) from each sliced checkout with the row count and eager or on_wait.

For [burst29.py](repro/pp-handoff/perreq/burst29.py) use the same local rank, event, submit and PJRT arrays as pjrt_submission29. Run once, then with --summarize. The other studies use the five named runs in [aligned29.py](repro/pp-handoff/perreq/aligned29.py). Prepare the *.r28, *.rank29.npy, cmp-*.events.gz and ex29-final-events directories as above, one worker at a time in the same order. For each decoder stub, *.live29.gz contains its TP0 decode and offload lines. For PP, *.suffix29 contains its raw server lines matching `this decode holds|\[raiden-landing\]`. Run [burstrooms29.py](repro/pp-handoff/perreq/burstrooms29.py), [suffixaudit29.py](repro/pp-handoff/perreq/suffixaudit29.py), [aligned29.py](repro/pp-handoff/perreq/aligned29.py) and [bpaired29.py](repro/pp-handoff/perreq/bpaired29.py) in order from the private export directory. No raw request data are checked in.

## Dec 29 • Reusing device memory before touching the transport

[Draft #60](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8199829789) targets a dedicated compiled Muse DFlash decoder. The [check for complete coverage](https://github.com/alisachen-google/sglang-torchtpu/blob/8e0f643c54b62f221dc00aee09ff3305854516c5/sglang_tpu/models/muse_spark.py#L930-L961) compares the padded maximum verify shape, including explicit compile buckets and the scheduling cap, with the row limit. Scheduled decode uses fewer rows. Dedicated decode skips extend warmup. Vision, missing bounds and any oversized bucket keep the native fallback. There is no new switch. The packed megakernel retains its expert references and synchronized copies. This uses the tensor release already present for [EP](https://github.com/sgl-project/sglang-torchtpu/pull/3159).

### How much of the large return traffic moved to a new decoder?

Continue from the same 10,609 turns of [PP80](#most-incoming-pages-follow-a-small-amount-of-new-work). For the 770 long receives with little fresh work, find the preceding completed request with the same correlation ID. 647 returned to the same decoder, 113 changed decoder and ten lack a usable predecessor. Their incoming page estimates are 634,108, 87,434 and 9,360. Thus retaining the *assignment* would leave at least 86.8% of this group's traffic to address. The best common source-block predecessor in the same trace independently puts 647 on the same decoder (633,763 pages). It can be a different turn.

Take all same-D returns with prompt length at least 65,536 and fewer than 8,192 fresh tokens. Measure time from the previous client completion to this request start. A large receive needs at least 256 pages after D's held prefix. A successful recall means P announced a successful recall at bootstrap. The recall column counts pages **requested by D** for those turns, not the number accepted by P. Only the last column is a modeled change.

| Gap, seconds | Eligible | Large receives | Estimated pages on large receives | On recalled turns | Model reduction on large receives |
|---|---:|---:|---:|---:|---:|
| [0, 5) | 3,593 | 31 | 25,812 | 0 | 15,168 |
| [5, 20) | 1,021 | 67 | 100,265 | 0 | 53,981 |
| [20, 60) | 302 | 87 | 99,770 | 2,519 | 57,277 |
| [60, 120) | 143 | 112 | 98,912 | 40,152 | 41,166 |
| At least 120 | 351 | 350 | 309,349 | 305,811 | 1,113 |

The sharp age gradient and the large fraction of same-D returns favor preserving more device KV. For the oldest group, 98.9% of incoming pages follow a successful recall. Extra device capacity alone is unlikely to prevent those long returns. A host backup for P has a different head and layer layout from D's radix cache.

### Size and limitations of the capacity replay

All 62 layers at TP8 have a combined 5,209,325,568 bytes of replaceable native parameters and rotary tables per rank by shape. A FULL token consumes 4,096 bytes on each D rank. The 1/16 window ratio adds (11,776 + 2,560) / 16 bytes per token for target and draft. A page-rounded projection adds 1,043,456 tokens to the 6,614,784-token device pool. This is a logical storage estimate. Confirm the actual pool after allocator rounding and compilation on TPU.

Replay the fixed request stream in offer order, using the middle of the observed offer second bounded by the client start and first token. Pin prompt and observed output space until client completion. Deduplicate whole prefix pages by common source blocks as in local_reuse29. Keep prompt pages in a page-level LRU, releasing trailing pages first. Force the 2,047-token window to arrive fresh. The replay ignores leaf-level eviction, deferred frees and SWA tombstones. At 11 admissions pinned space exceeds the control capacity within timestamp resolution. The model lets those rows overlap and drops all unpinned pages. It does not reschedule clients or simulate kernel time.

| PP run | Client and D page estimate | LRU at 6.615M | LRU at 7.658M | Projected decrease | Decrease / estimate |
|---|---:|---:|---:|---:|---:|
| Full hour interior | 1,159,252 | 1,047,021 | 853,800 | 193,221 | 16.7% |
| Earlier pilot k80 | 259,313 | 238,292 | 221,533 | 16,759 | 6.5% |
| Earlier pilot o80 | 253,266 | 234,000 | 212,550 | 21,450 | 8.5% |
| Earlier pilot c80 | 239,824 | 228,670 | 208,424 | 20,246 | 8.4% |

The full-hour model captures 994 of the 1,051 estimated large receives and predicts three others. Correlation with estimated page count per request is 0.941. It undercounts total pages by 9.7%. Taking the smaller of the estimated and predicted page counts on each turn in both arms still gives a reduction of 190,632. Moving the offer within its logged second changes the unclipped reduction to 193,284 or 193,043. Keeping output pages gives 194,081. These numbers cannot establish a throughput or interactivity improvement. The page replay has no deadline or scheduling feedback.

### Verification and reproduction

On [8e0f643c54](https://github.com/alisachen-google/sglang-torchtpu/commit/8e0f643c54b62f221dc00aee09ff3305854516c5) and the identical diff on v3 (6d0f2e4e1d), run [weight_pack29.py](repro/pp-handoff/perreq/weight_pack29.py) and [weight_shape29.py](repro/pp-handoff/perreq/weight_shape29.py) in the CPU environment with the checkout and python directory on PYTHONPATH. The first runs the two-layer CPU packing path with TPU op registration, device synchronization, head policy and distributed state substituted. It compares 17 packed buffers byte for byte (5,177,348 bytes), and every surviving tensor. Both trees pass. The second checks tensor sizes using meta tensors, then uses the published runtime configuration. Run the focused Muse model and megakernel configuration tests. These passed 59 tests on the public branch, 482 on v3. The v3 transfer suite passed 1,086 with six skipped. Wider CPU failures outside this path also occur on the parent, including Q4 defaults and K-major BF16 product equality. The strict registration report matches the parent's 35 issues byte for byte.

Use the source index from kvcauses and the ranked client arrays from burstrooms29. Run [sourcemix29.py](repro/pp-handoff/perreq/sourcemix29.py), then [lrumodel29.py](repro/pp-handoff/perreq/lrumodel29.py) with arguments `0 0.5 0`, varying the first argument to 2, 3, 4 for the pilots, the second to 0 and 1 for offer timing, and the third to 1 for output retention. The combined column in the raw output is a separate sensitivity combining the projected release and the 1/32 ratio. No device validation yet.

## Dec 29 • Repeated FULL pages on the return leg

[Room join](repro/pp-handoff/perreq/relay29.py) after burstrooms29.py, [queue sensitivity](repro/pp-handoff/perreq/relayqueue29.py) and [eight-rank CPU experiment](repro/pp-handoff/perreq/directmicro29.py). PP j-baf83b2d-2e00-472c-a611, 476759ddb2. Join each unique D record to the same offer at the same worker and its P bootstrap. Use 256 tokens per page. Keep every page that could cover the final 2047-token window. Subtract any whole pages D already holds on chip. This bounds how much of the remaining FULL payload could be materialized at D from its pinned stage store. Neither the SWA payload nor the P-side read goes away.

* Within [49106, 52320) by client first token, 10,609 matched requests represent 1,159,252 estimated incoming FULL pages. Of these, 575 have at least 256 pages of potential overlap, 538,337 pages in total (46.44%). The extra device capacity replay from #60 explains at most 73,909 of these under its assumptions. The 464,428 residual is a model quantity.
* Limit to the earlier 770 large receives with fewer than 8192 fresh tokens. 390 show a bootstrap recall. 387 also have no D chip hit, positive P recall time, the exact offered length recalled and enough observed P hit to cover the potential overlap. These 387 have 350,327 incoming pages with 346,177 overlapping. P recall median 456 ms. Median D offer to first token 14.069 s, P recall landed to first token 9.185 s, P10 5.443 s. Event stamps have one-second precision. These are timing opportunities and page counts, not saved TTFT, bandwidth or decode time.
* FIFO sensitivity assumes a single local worker per D. Start after the end of the logged offer second or client start, whichever is later. Use the observed first token as a loose deadline. At 512 pages/s, FIFO would finish late on 3 of 575, or 8 with a 1 s margin. At the same rate the shorter diagnostic windows have appreciable queueing. A worker accepting only while idle loses some coverage but removes queueing by construction. Declined rooms keep ordinary transfer. No parameter was fitted to TPU throughput.

| Source job | 512 pages/s FIFO late / eligible | Idle 512 admitted / late | Idle 512 pages | Idle 1024 admitted / late | Idle 1024 pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| j-baf83b2d-2e00-472c-a611 | 3 / 575 | 502 / 0 | 471,264 | 539 / 0 | 504,417 |
| j-d04e400d-8d3a-433a-bf23 | 36 / 164 | 113 / 2 | 101,822 | 124 / 0 | 114,179 |
| j-cb2d5f5d-94a7-4863-ae7c | 28 / 154 | 103 / 1 | 99,301 | 113 / 0 | 107,369 |
| j-cf82b502-ba0a-4038-910c | 18 / 153 | 106 / 1 | 101,790 | 119 / 0 | 112,666 |

Synthetic CPU experiment in the serving image, 8 processes, one PyTorch thread each. Run `directmicro29.py --pages 672 --repeats 3 --chunks 8 16 32`. Each stage supplies two FULL layers, each destination takes 64 KiB per layer per page. Verify native head span offsets and one strip per configuration across every source and destination with independently recreated bytes. Total logical redistributed per trial 5.25 GiB. Median elapsed over three trials using a shared anonymous mapping and two barriers vs Gloo all-to-all was 305 vs 625 ms for eight-page strips, 328 vs 641 for 16, 352 vs 666 for 32. Working set cycles over 32 to 96 synthetic pages per stage. Excludes manager reads and writes, H2D, cross-process startup and competing decode kernels. Production needs live source and destination pins, late fence handling, unanimous admission, layout guards, fail-closed and cancellation tests, then real recall with exact payload verification before AgentX.

## Dec 29 • Local FULL restore in the serving code

[Draft #61](https://github.com/alisachen-google/sglang-torchtpu/pull/61) and [evidence](https://github.com/alisachen-google/sglang-torchtpu/pull/61#issuecomment-8200843238). Public 16a419e593, integrated bdbdd51169 on 476759ddb2 with identical changed lines. The stage push now describes layer identity in physical order for plain unsharded SEQ_ALONG_LANE target layers. Only the decode can opt into a positive strip allocation. For N pages of 1 MiB per TP worker this takes N MiB per rank in a private shared mapping, plus N MiB per rank from the existing host tier, one active room. A missing mapping, incomplete layer set, busy rank or failed reservation leaves the normal path intact. After the device fence the decode applies the actual page ids, removes the existing radix hit, and retains the entire native sliding window and auxiliary payloads. The worker only writes to a separate FULL prefix. All peers have to agree before a write. The native transfer and local DMA must both settle before completion. A late DMA keeps its pages even after a timeout.

* In the two-rank CPU test, missing scratch on one rank demoted both. A missing verification copy on one rank failed both. Before requesting readback, every host byte is inverted so a partial or no-op readback cannot pass. Separate tests cover native-first and failure-first completion, clearing, timeout, duplicate registration, cancellation, pin and mapping failures. Real SWA pool classes with both two and eight destinations produced identical bytes to Raiden spans. Public base 1,076 passed. Public patch 1,088, integrated 1,098, six skips in each. The first attempt to check settings on initialization broke four tests because ranks could be initialized one at a time. Check settings at the first agreed match instead.
* [CPU replay](repro/pp-handoff/perreq/restore_host29.py) in the serving environment with eight Gloo workers. The payload uses anonymous shared memory. Each worker owns synthetic CPU arrays in place of the native block manager and HBM. Randomize every page and layer, permute both sets of page ids each trial. Include host block reads, head reordering, local stage writes, scratch management and simulated upload. Check every destination byte and all untouched pages outside timing. Earlier Gloo payload prototype, three steady trials per size, median time in ms for 8/16/32 pages per strip was 984/947/980. Same experiment with only votes in Gloo and data in the shared mapping gave 606/584/611. At 16 pages, CPU seconds summed across ranks were 7.29 vs 4.44. This is a control for the redistribution implementation. Gloo is not the native P-to-D baseline.
* Rechecked the final integration using `python restore_host29.py --chunks 16 --pages 672 --repeats 5` on this VM alongside regression tests. The first call included setup and verification, 1.345 s. The next five calls took 598/747/704/636/664 ms, median 664 ms and 4.704 CPU seconds for 5.25 GiB of FULL pages. Activation time median 1.569 ms. Every trial matched 5,637,144,576 destination bytes. Device contention, real manager costs, model outputs, real acceptance and the change in AgentX speed are still unknown.
* A verification trace must contain successful `local_full_restore` with positive pages, `verified=1` and positive verification duration. Compare `read_s`, `write_s`, `upload_s`, `check_s` and elapsed time on rank 0. The remainder includes peer waits and bookkeeping. Verify the decrease in native received pages, exact outputs, any retransfers or errors, throughput, TTFT and P90 against a simultaneous control. The sign of the net change depends on contention at D.
