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
