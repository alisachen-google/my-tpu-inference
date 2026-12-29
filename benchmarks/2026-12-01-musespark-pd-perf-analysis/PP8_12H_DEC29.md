# Muse AgentX PP8 results, Dec 29

**The largest change on the curve is near P90 250.** West8 CC80 sustained 37,111 total and 282.97 generated tokens/s per serving chip at P90 253.69. The earlier West8 CC76 point at P90 255.50 had 34,254 and 252.20. This is a change of +8.34% total, +12.20% generated, −0.71% P90 and −4.35 s mean TTFT. The cap, client concurrency, code and hour changed. A controlled test is needed to attribute the improvement.

[中文专项分析](PP8_PD_VS_AGG_ZH.md) · [All 25 client results](PP8_12H_DEC29.csv) · [PP8 and SP+EP dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) · [AGG, P/D and VR200 per dollar](http://go/cdk-portal/dash/d-f6d68140-0323-4133-aca9) · [Draft evidence](PP8_PR_EVIDENCE.md) · [Static validation](PP8_STATIC_RESULTS.md)

The CSV covers own AgentX profiles starting between 09:46 and 21:46 UTC, including results recovered after the window. Seven ran for an hour and 18 for 900 seconds. One further job failed in warmup. Real-acceptance static runs are tracked separately. The earlier highest-throughput runs below are references outside the CSV window.

## One-hour points

Total includes cached input, new input and generation. Output counts generated tokens only. Both rates are per second per serving chip, including P. P90 is the client's interactivity in tokens/s, higher is faster. TTFT is the mean in seconds. All four published points in the snapshot used the shipped BF16 draft, four positions and simulated 3.06 acceptance. One prefill and two decoders use 12 serving chips, even when the allocation reserves 16. One prefill and one decoder use 8.

| Profile start UTC | PP8 worker layout | CC / D cap | Total | Output | P90 | TTFT | Successful / errors / drain cancellations | CDK job |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 11:32:41 | West8 1P2D | 88 / 12 | 38,153.59 | 305.81 | 195.27 | 10.82 | 12,579 / 0 / 0 | j-7f678a9c-8a87-4c28-8426 |
| 13:32:02 | Exos 1P2D | 80 / 14 | 34,943.43 | 273.96 | 216.73 | 10.41 | 11,344 / 0 / 10 | j-baf83b2d-2e00-472c-a611 |
| 16:37:53 | West8 1P1D | 40 / 14 | 32,955.01 | 216.36 | 205.16 | 2.42 | 5,683 / 0 / 0 | j-61c78c23-a7fd-4eae-941c |
| 16:47:46 | **West8 1P2D** | **80 / 8** | **37,111.28** | **282.97** | **253.69** | **11.78** | **11,583 / 0 / 2** | **j-a5022a69-466a-45a4-aadc** |

The last two were newly tagged after archive, diagnostic checks and job deletion. The first tag on each disappeared during CDK cleanup. After reapplying it, the PP8 tag query returned each job once. Both dynamic dashboards subscribe to that tag. A published measurement can lie below the envelope. CC40 is useful for its low TTFT.

Drain cancellations are the client's final phase counters. Some cancelled requests have no row in the completed profile. The CSV distinguishes those counts from error drops and row flags. West8 CC80 has 679 multi-token responses without a rated speed. Assigning the missing speeds extreme values brackets its P90 at 242.13–254.68. It has a measured point near 250, with uncertainty about a strict 250 floor.

### Exclusions

* West8 SP+EP CC80 j-b695e1d8-ccea-43f3-8246 began at 19:00:38 UTC after PP had ended. The profile dropped 11 errors. Its sidecar reported 73 drain cancellations. The prefill log has 252 await-pull deadlines per TP rank. Multiple warnings can come from the same transfer. The CC40 SP+EP job j-d963bd09-8ef4-4ff7-b182 disconnected during warmup and never profiled.
* West8 SP+EP CC88 j-555ea80b-5a29-4abc-87bd dropped one error with no clock overlap. Exos SP+EP CC80 j-7f726fcb-df16-492d-93a0 dropped seven with overlapping clocks. Neither contributes to a win claim.
* All 18 short profiles remain diagnostic. At CC96, [draft #17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8191357569) raised total from 28,857.17 to 29,881.95 and generated from 240.25 to 251.80, with P90 249.80 to 249.44. The 887.45 s shared interval supports the direction. The new build had one drain cancellation. At CC80 the v3 pilot increased total from 29,028 to 30,869 and P90 from 208 to 251. The shared-clock total moved the opposite way. Do not combine these deltas.
* The recovered Exos 1P3D cap-one pilot j-041049b1-42ea-4ef5-b871 measured 12,247.10 / 76.78 / 553.30. It missed 600. Exos j-44a44d41-60de-45a4-88f1, CC96 with cap 14 and formation diagnostics, measured 32,546.72 / 278.61 / 208.86. Both have complete client results and zero dropped errors.

## Where the gap to single-host serving comes from

| Reference or PP operating point | Serving chips | Total | Generated | P90 | Mean TTFT |
|---|---:|---:|---:|---:|---:|
| Junyan AGG j-f3678411-667c-4393-a297 | 4 | 51,970.24 | 319.33 | 156.09 | 16.81 |
| Highest PP total, Dec 28 CC80 cap 14, j-89b83116-a44b-480e-b89b | 12 | 38,747.35 | 305.84 | 181.12 | 6.41 |
| Highest PP total in this snapshot, CC88 | 12 | 38,153.59 | 305.81 | 195.27 | 10.82 |
| New PP point near 250, CC80 | 12 | 37,111.28 | 282.97 | 253.69 | 11.78 |
| Prior PP point near 250, CC76 j-a16e3e03-d3e2-45db-b4bd | 12 | 34,253.77 | 252.20 | 255.50 | 16.13 |

The PP total peak is 25.44% below the AGG reference. Generated throughput is 4.22% below, with 16.04% higher P90. For the new CC80 point the corresponding figures are −28.59%, −11.38% and +62.53%. Junyan's reference has one error drop. The clusters, hours, acceptance implementation, draft precision, client mix and concurrency differ. These references give sizing targets. No Junyan single-host point at 250 was present in the cost dashboard data inspected at 22:03 UTC. The nearby older AGG point at 252.83 is j-a9854b16-951f-4748-8d6c from a different submitter and recipe.

**Request mix and throughput.** For the new CC80 the total gap is 14,859 tokens/s/chip. Substituting AGG mean lengths first at the PP completion rate accounts for 6,728. Substituting requests per second per chip accounts for another 8,131. The split depends on order. First turns make up 15.51% of PP requests and 7.35% of AGG. A rate of 0.266 versus 0.315 completed requests/s/chip multiplies the difference in average lengths. The total includes repeated cached prefixes, which makes the generated rate a necessary second measure.

**Generated throughput.** The new PP run averages 11.40 simultaneous client generation streams over 12 chips, or 0.950 per chip. AGG averages 7.15 over 4 chips, or 1.787 per chip. The rates per stream-second are 297.97 and 178.66. Keeping the PP stream rate fixed would require 12.86 simultaneous streams to reach AGG generated throughput. Holding both speed and request mix fixed would require about 15.96 to reach AGG total throughput. The D cap is 16. Higher occupancy usually changes the speed. These are accounting targets.

**Prefix reuse.** Of 2,388 equal-output turns, 179 had the same preceding turn and gaps of at least 120 s on both clients. These returns needed 24,009 new tokens on PP versus 8,167 on AGG. Their 2.84M excess exceeds the 2.28M net excess because other cases offset it. The 2,083 recent returns were close at 2,714 and 2,738. On 2,198 common turns with speed measurements, P90 was 259.97 vs 154.39. These are matched subsets of the clients, with no causal identification.

| Rank-zero server counters | New PP80 | PP88 | Dec 28 PP80 | AGG |
|---|---:|---:|---:|---:|
| Streaming completions in scrapes | 11,534 | 12,561 | 12,562 | 4,555 |
| Device / host / fresh input % | 23.16 / 72.66 / 4.18 | 20.98 / 74.30 / 4.72 | 26.21 / 69.60 / 4.19 | 62.33 / 34.86 / 2.81 |
| FULL host reload tokens / completion | 99,858 | 96,703 | 91,929 | 51,290 |
| FULL local host backup tokens / completion | 107,450 | 104,234 | 99,331 | 5,116 |
| Evicted tokens / completion | 105,406 | 102,626 | 97,294 | 56,736 |

Server scrapes span 3,603 s on the new CC80. These are logical token counters. A local host backup is separate from remote DRAM placement, SWA and wire traffic. PP also reported 200.1M logical tokens stored across pushes and recalled 110.7M through 671 pulls. The two D workers recorded 117.6M newly landed and 82.9M already present. Avoid summing these overlapping counters.

**Scheduling and transfers.** D1 and D2 report 1.73 s and 6.28 s mean transfer allocation, with mean preallocation queues of 2.78 and 9.93. P reports 1.03 s mean KV transfer latency. These timers cover different activities and can overlap. Of 7,115 sampled decoder-seconds, 727 had backlog, a free row, no ready requests, all 16 metadata indices occupied and space in the request pool. This condition was absent at CC40. Expanding metadata to 24 is testable. The CC96 pilot shifted the limit to the request pool. Only a new run can measure how much of that interval is recoverable.

PP0 ran forwards for 2,464.48 s with 1,160.52 s between them. The return from PP7 was visibly outstanding for 103.57 s of the gaps at the depth-12 limit. There were 17,299 ordered forward pairs and zero depth violations. A separate queue classification finds 600.38 s with no work visible at the boundary, including 469.62 s with bootstrap activity. The remaining 560.14 s had work visible. Queue snapshots alone cannot establish readiness.

**Device programs.** The primary AGG trace has only a client envelope. The following use the two actual traced AGG runs. Match 6–10 active rows in 262,144-token bins, at least two observations per second and 25 uninterrupted cycles. Times in ms are weighted by common worker-seconds. The rows are separate matched populations.

| Trace pair | Weight | Target | Draft | Verification | Other | Uncovered | Target start interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| West8 new PP80 D | 76 | 9.753 | 0.994 | 0.129 | 0.001 | 0.218 | 11.096 |
| Exos AGG j-65c7a86f-a81f-4654-99d2 | 76 | 10.514 | 0.620 | 0.031 | 0.080 | 0.094 | 11.340 |
| West8 new PP80 D | 93 | 9.753 | 1.022 | 0.134 | 0.001 | 0.234 | 11.143 |
| AGG j-b2de89f9-1503-44e2-88e9 | 93 | 10.512 | 0.625 | 0.026 | 0.068 | 0.119 | 11.349 |

The older PP80 build [trailed a traced reference](PP8_AGG_DEC29.md#what-we-can-compare) by about 1.98 ms per matched cycle. The new v3 target now has the lower target time in these samples. BF16 draft, verification and exposed gaps still cost extra. The two trace comparisons cover a small portion of the hour. The observations prioritize occupancy, reloading and registration before another target-only change.

## Full-hour Perfetto costs for both PP operating points

[Download the five full-hour measurements](PP8_CHIP_COST_DEC29.csv). The highest-throughput PP job spends **117.74 more chip microseconds per generated token** than the traced AGG replicate. Its prefill forward costs 207.83 less. The combined difference in main decode, draft, speculation, other programs and time outside programs more than offsets that saving. The PP point near 250 has a different problem. Its main call is 1.71 ms faster than AGG on this mix, but produces only 17.65 tokens per call instead of 22.31.

The fastest AGG by total throughput, j-f3678411-667c-4393-a297, has only a client envelope in its trace. Use the CC48 replicate j-b2de89f9-1503-44e2-88e9 for the device rows below. It completed 4,532 requests with one error drop, 51,863.31 total, 317.26 output and P90 155.35. Its total is within 0.21% of the headline job. The clients and execution environments differ. Use this accounting to choose tests, without inferring a causal effect of PP or of a single setting.

### Chip microseconds per generated token

| Build / CC / decode cap | Prefill forward | Main decode | Draft | Speculation | Other programs | Outside programs | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| AGG replicate | 930.37 | 1,797.66 | 111.57 | 8.07 | 30.12 | 274.18 | 3,151.98 |
| Dec 28 PP80 / 14 | 722.54 | 1,876.37 | 174.70 | 20.32 | 107.89 | 367.91 | 3,269.72 |
| Dec 29 PP88 / 12 | 789.71 | 1,823.82 | 179.47 | 19.67 | 92.88 | 364.41 | 3,269.96 |
| Dec 29 PP80 / 8 | 780.05 | 1,885.04 | 238.61 | 26.96 | 117.10 | 486.13 | 3,533.89 |
| Dec 29 PP76 / 6 | 686.55 | 2,239.15 | 230.74 | 28.24 | 158.69 | 621.81 | 3,965.18 |

Each row uses the entire measured interval including drain. Clip TPU program times to the client boundaries, sum the two tensor cores on each chip, divide by two and then by client generated tokens. The last column equals 1,000,000 divided by output tokens/s per serving chip. No overlap was found within any of the 8 or 24 tracks. Counts include the corresponding active prefill ranks. Other programs include layout operations and waits inside launch intervals. Outside programs includes stalls, idle time, drain and possible trace omissions. The AGG and PP draft programs cover different work.

The recent PP80 versus PP76 comparison saves 431.29 chip microseconds per generated token. Main decode is down 354.11 and time outside programs is down 135.68. Prefill forward rose by 93.51. Attribution to v3 alone would be misleading because concurrent requests, decode cap, prefix mix and clock interval changed.

### Why the total-token and output gaps differ

| Client | Total tokens / output token | Outputs / main call | Main ms / call | Draft ms / call | Prefill chip µs / total token | Main chip µs / total token | All chip µs / total token |
|---|---:|---:|---:|---:|---:|---:|---:|
| AGG replicate | 163.47 | 22.31 | 10.028 | 0.622 | 5.691 | 10.997 | 19.281 |
| Dec 28 PP80 / 14 | 126.69 | 22.68 | 10.638 | 0.990 | 5.703 | 14.810 | 25.808 |
| Dec 29 PP88 / 12 | 124.76 | 23.85 | 10.877 | 1.070 | 6.330 | 14.619 | 26.210 |
| Dec 29 PP80 / 8 | 131.15 | 17.65 | 8.316 | 1.053 | 5.948 | 14.373 | 26.946 |
| Dec 29 PP76 / 6 | 135.82 | 16.41 | 9.188 | 0.947 | 5.055 | 16.486 | 29.194 |

One eight-rank main program counts as one worker call. The two CC80 profiles each have one more draft call than main call at the measured boundaries. Total includes cached inputs. Holding the Dec 28 PP output rate fixed and replacing its total-to-output mix with that of the AGG replicate would give about 50,000 total tokens/s/chip. This arithmetic does not assume the server could sustain that rate with a different workload.

On the new PP80 P side, 2,172.54 of 2,436.22 aggregate seconds in receive intervals occur before the upstream forward finishes. The Dec 28 total peak has 2,184.18 of 2,450.71. Both are about 89%. Removing a layout copy cannot eliminate an upstream dependency. These seconds are summed over stages and overlap each other.

### Decisions for the next pair

* At high throughput, check the cost of draft and decode transitions, then preserve locality on returns. A first-turn policy can absorb new work on a less congested decoder without forcing an existing session to move.
* Near 250, test whether existing transfer and request rows can support more concurrent streams without increasing the decode cap. Check generation per call, P90, errors, lost prefixes and fresh tokens together. A smaller queue or faster TTFT alone does not establish a gain.
* [Reproduce the full-hour accounting](repro/pp-handoff/perreq/peak_chip_time.py) and [check wire dependencies](repro/pp-handoff/perreq/wire_intervals29.py). Use the historical labels in the script and the original traces. The [single-decision replay](repro/pp-handoff/perreq/placement_replay.py) is documented in [draft #62](https://github.com/alisachen-google/sglang-torchtpu/pull/62#issuecomment-8202020509).

## Reproduce

* [Snapshot export](repro/pp-handoff/perreq/snapshot_dec29.py) checks the client summary, job ledger and request rows for each CSV entry. Final drain counts come from the archived client phase summaries. Preserve the aggregate receipts. Do not publish individual prompts, identifiers or logs.
* [Mix](repro/pp-handoff/perreq/target_mix.py), [occupancy](repro/pp-handoff/perreq/stream_slots.py), [recency](repro/pp-handoff/perreq/paired_recency.py) and [speed](repro/pp-handoff/perreq/paired_streams.py) use the benchmark profile exports. Use 3,613.16 s for AGG, 3,629.91983 s for PP80.
* Use [server counters](repro/pp-handoff/perreq/scheduler_profile.py), [preallocation](repro/pp-handoff/perreq/dstat29.py), [pipeline gaps](repro/pp-handoff/perreq/loop_gaps29.py), [first execution track](repro/pp-handoff/perreq/first_track.py), [load association](repro/pp-handoff/perreq/load_programs.py) and [matched continuous cycles](repro/pp-handoff/perreq/paired_cycles.py). The latter prints AGG first. Use the measured UTC windows above.
