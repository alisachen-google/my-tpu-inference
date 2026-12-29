# PP8 P/D against the single-host target on Dec 29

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
