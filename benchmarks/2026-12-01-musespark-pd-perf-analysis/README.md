# Muse Spark P/D on TPU7x: where the performance goes, and what closes the gap (2026-12-01)

Performance analysis of the Muse Spark P/D pairing on TPU7x (PP8 prefill on 4 chips, TP8 decode on 4 chips, SGLang
over Raiden, AgentX trace replay), against TPU aggregated serving and the VR200 curve. It continues
[../2026-11-24-musespark-pd-gpu-headroom/](../2026-11-24-musespark-pd-gpu-headroom/README.md).

The step-by-step record of every idea tried, including the wrong ones, is in [JOURNAL.md](JOURNAL.md).

**Latest gap to VR200, GB300 and aggregated, and what can close it: [PERF_GAP_REPORT.md](PERF_GAP_REPORT.md) (2026-12-27).**

**Read first (2026-12-13, evening): section 19 at the end of this file, then the block at the top of [PD_VS_AGGREGATED_GAP.md](PD_VS_AGGREGATED_GAP.md). They supersede section 18 and the earlier conclusions about P/D against aggregated.**

Later work (2026-12-12): the write-back idle-time work on the prefill, with metrics and cycle diagrams, is in
[WRITE_BACK_JOURNEY.md](WRITE_BACK_JOURNEY.md); the decode-DRAM offload trace (duplication, coverage, transfer
headroom, architecture note) is in [OFFLOAD_TRACE.md](OFFLOAD_TRACE.md); the daily log is [MAIN_PORT.md](MAIN_PORT.md).

**Status (2026-12-01 22:10 UTC):** sections 1, 2.4, 2.3, 5.4, 6 and 7 are current. Sections 3 to 5.3 were written
for 8-token verify; their numbers are kept as the baseline and are marked where 4-token verify changes them. Two runs
are in flight (section 7).

## 1. Summary

- **Landed, 1: 4-token verify on the decode** (golden acceptance 3.06, the setting the aggregated reference uses from
  concurrency 16). Configuration only. At seven paired points: throughput +9.6% to +12.6%, p90 interactivity +14.2%
  to +24.3%, TTFT 5% to 18% lower (section 2.4).
- **Landed, 2: a cap on the decode's running requests** moves a point along the curve: cap 8 against cap 16 at
  concurrency 32 is p90 interactivity 137.2 against 87.2 tok/s for 4.5% of throughput.
- **Best points now** (8 chips): 20,648 tok/s per chip at p90 interactivity 87.2; 20,507 at 103.8; 19,715 at 137.2.
- **The gap that remains** at p90 interactivity about 104 to 107: P/D 20,507, TPU aggregated 33,860 (1.65x), VR200
  137,647 (6.7x). Before this work the P/D point at that interactivity was 17,928 (1.9x and 7.7x).
- **Prefix cache: nothing left to gain.** The client's theoretical hit rate is 97.4% at concurrency 48 and the
  measured cache read is 96.5% to 96.6%. Three cache changes (larger host pool, smaller window share, session id
  with deferral) moved throughput by -1.2% to +1.7%. About 5% of requests (cold trajectory starts and partial hits)
  compute about three quarters of all prefill tokens; that is the workload.
- **Overload is a cliff, not a plateau.** At concurrency 64 throughput falls to 13,151: 60 requests sit between
  prefill and decode holding decode KV reservations, the decode pool is 94% full and only 6.4 requests run on average
  (section 5.4). Concurrency 32 to 48 is the range this pairing holds.
- **What still limits requests per s** (about 1.1 on 8 chips) is not settled between the two stages: at concurrency
  32 the decode runs 6.7 requests on average under a cap of 16 and is not the limit; the prefill's busy fraction in
  steady state has not been measured directly (both profiles so far captured cold-phase batches). A profile placed in
  the steady hour is running.
- **Aggregated parity** needs 1.8 requests per s on the 8 chips, 1.65x from here. **VR200 parity** needs about 7.3,
  which configuration cannot deliver.

## 2. Measured points

All TPU P/D points: 8 chips, 3600 s measured unless noted, one run per point. "Cap" is the decode's
`max_running_requests` (default 32). TPU draft acceptance is simulated at 4.05 tokens per 8-token verify, the
InferenceX reference; GPU acceptance is real.

### 2.1 TPU P/D, write-back prefill

| Concurrency | Cap | Job | Cluster | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean | Change |
|---|---|---|---|---|---|---|---|---|---|
| 32 | none | `j-c7068825-9edb-4f75-bcf4` | default | 18,697 | | 62.6 | | 5.6 s | |
| 32 | 16 | `j-8ce1e047-ed6d-459c-9c86` | default | 18,666 | -0.2% | 70.1 | +12.0% | 6.3 s | 13% worse |
| 32 | 12 | `j-cbc456fe-e1f2-4d0d-b98a` | default | 18,704 | +0.0% | 88.7 | +41.7% | 7.7 s | 38% worse |
| 32 | 8 | `j-50182989-a5f1-44ed-ba63` | gsc | 17,928 | -4.1% | 118.6 | +89.5% | 11.4 s | 2.0x worse |
| 48 | none | `j-b79b6fed-ab27-4012-8846` | default | 18,190 | | 53.3 | | 19.1 s | |
| 48 | 16 | `j-1260b1e4-306e-4e96-9edf` | default | 17,876 | -1.7% | 65.6 | +23.1% | 21.4 s | 12% worse |
| 48 | 12 | `j-1d0961a6-c1fb-44d8-a6ce` | default | 17,747 | -2.4% | 83.1 | +55.9% | 24.9 s | 30% worse |
| 48 | 8 | `j-5ecdc4b1-1f6b-4dd2-afc4` | gsc | 16,932 | -6.9% | 112.9 | +111.8% | 31.1 s | 63% worse |

Short runs (600 s measured, xprof armed), for the trend only:

| Concurrency | Cap | Job | Tok/s per chip | p90 interactivity | TTFT mean |
|---|---|---|---|---|---|
| 48 | 22 | `j-b2238408-1558-4fc6-9927` | 16,157 | 64.1 | 12.4 s |
| 48 | 6 | `j-9324ce54-9c1c-48e8-8dc5` | 14,240 | 143.3 | 21.9 s |

- The knee is at a cap of 8 to 12: from 12 to 8 interactivity still rises 34% for 4% of throughput; at 6 throughput
  falls by a fifth.
- Concurrency 32 beats concurrency 48 on all three metrics at every cap. Concurrency 48 overloads this pairing
  (section 5.2).
- The cap 8 points ran on the gsc cluster, the others on the default cluster. The two clusters were not compared with
  an identical job.

### 2.4 4-token verify (current configuration)

gsc, 3600 s, write-back prefill, decode `speculative_num_draft_tokens=4` with `SGLANG_SIMULATE_ACC_LEN=3.06`. The
8-token value of the same concurrency and cap (section 2.1) is in parentheses.

| Concurrency / cap | Job | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean |
|---|---|---|---|---|---|---|
| 32 / 8 | `j-0b4a072c-f021-4f6f-b55b` | 19,715 (17,928) | +10.0% | 137.2 (118.6) | +15.7% | 9.3 s (11.4 s) |
| 32 / 12 | `j-ba548fba-0f20-45cc-bf75` | 20,507 (18,704) | +9.6% | 103.8 (88.7) | +17.0% | 6.8 s (7.7 s) |
| 32 / 16 | `j-bab30a92-4f0c-4f8e-9f9f` | 20,648 (18,666) | +10.6% | 87.2 (70.1) | +24.3% | 6.0 s (6.3 s) |
| 48 / 8 | `j-5cf7e168-a053-45be-99c8` | 18,773 (16,932) | +10.9% | 129.6 (112.9) | +14.8% | 26.4 s (31.1 s) |
| 48 / 10 | `j-8b37a757-cba0-43fe-a2b0` | 18,460 (not run) | n/a | 103.1 | n/a | 25.3 s |
| 48 / 12 | `j-953e47df-16d6-4239-bf34` | 19,807 (17,747) | +11.6% | 94.9 (83.1) | +14.2% | 21.1 s (24.9 s) |
| 48 / 16 | `j-4be21d97-acd8-4188-907d` | 20,135 (17,876) | +12.6% | 79.6 (65.6) | +21.3% | 18.5 s (21.4 s) |
| 64 / 16 | `j-be801cbb-1d19-4f66-b69e` | 13,151 (not run) | n/a | 98.7 | n/a | 75.7 s |

- The 8-token baselines at caps 12 and 16 ran on the default cluster, the 4-token runs on gsc; the cap 8 pairs are
  gsc against gsc and show the same gain.
- 48 / 10 is below both 48 / 8 and 48 / 12 on throughput, so run-to-run spread at concurrency 48 is at least 2%.
- Verify width 6 is worse than 4 on both metrics (600 s, concurrency 48, cap 8: 15,853 / 123.7 against
  16,807 / 134.5; `j-5fbbbdcf-5604-480e-9dc0`, `j-7dd5c1cb-bd44-4e7d-8cab`).
- The decode step with 4-token verify is about `6 ms + 2.0 ms per running request` (8-token: `7 + 3.2`): 1,250
  tok/s in total at 12 running requests, 1,335 at 16. The gain is smaller than the halving of verify rows because
  about half of long-context attention is paid per request, not per row.
- Like-for-like with the references: the aggregated run at concurrency 32 uses 8-token verify with an adaptive
  switch, at 16 and 22 it uses 4-token verify. Both sides simulate the golden acceptance for their width.

### 2.2 References

| System | Chips | Concurrency | Job | Tok/s per chip | p90 interactivity | TTFT mean |
|---|---|---|---|---|---|---|
| TPU aggregated, submission branch | 4 | 16 | (sweep of 2026-11-24) | 24,494 | 190.0 | |
| TPU aggregated, submission branch | 4 | 22 | `j-2ee9b9d0-41d0-45a6-8e80` | 31,876 | 120.6 | |
| TPU aggregated, submission branch | 4 | 32 | `j-a42c4b09-2f0b-4151-839f` | 33,860 | 106.4 | 13.7 s |
| VR200 aggregated | 4 | 24 | `j-70cdd590-d42b-4e8b-bc1c` | 44,364 | | |
| VR200 aggregated | 4 | 48 | `j-a3c27ac7-e8ca-425a-9c3e` | 85,017 | 193.1 | 0.84 s |
| VR200 aggregated | 4 | 96 | `j-f7a07815-5bd3-4ec1-9ca2` | 137,647 | 106.8 | 1.27 s |

The VR200 rows are the dashboard sheets of 2026-11-03. Client versions and mean prompt length differ between the
TPU and GPU runs.

### 2.3 The gap at equal interactivity

| p90 interactivity | TPU P/D | TPU aggregated | VR200 |
|---|---|---|---|
| about 104 to 107 | 20,507 at 103.8 (8-token: 17,928 at 118.6) | 33,860 (1.65x) | 137,647 (6.7x) |
| about 120 to 137 | 19,715 at 137.2; 18,773 at 129.6 | 31,876 at 120.6 (1.6x) | |
| about 190 | no point | 24,494 | 85,017 |

## 3. What sets throughput

`tok/s per chip = requests per s x tokens per request (about 150,000) / chips`.

A request is finished when it has been prefilled and has generated about 1,000 tokens, so requests per s cannot
exceed the capacity of either stage. Everything else (queueing, waiting for decode memory, the KV transfer, the
running cap) changes latency and not this ceiling: across concurrency 32 and 48 and caps from none to 12, throughput
stays within 18,190 to 18,704 while TTFT ranges from 5.6 s to 24.9 s.

| Target | Tok/s per chip | Requests per s on 8 chips |
|---|---|---|
| Now (concurrency 32, cap 8) | 17,928 | 0.95 |
| Use the present prefill fully | about 24,500 | 1.3 |
| TPU aggregated at interactivity 107 | 33,860 | 1.8 |
| VR200 at interactivity 107 | 137,647 | 7.3 |

## 4. Decode

### 4.1 Step time against batch

From the decode log of `j-b79b6fed-ab27-4012-8846` (median per running-request count; step time is
`running x accepted length / generation throughput`):

| Running requests | Step | Total output |
|---|---|---|
| 1 | 10.2 ms | 403 tok/s |
| 4 | 19.9 ms | 813 tok/s |
| 8 | 31.6 ms | 1,038 tok/s |
| 12 | 47.5 ms | 1,020 tok/s |
| 16 | 60.8 ms | 1,064 tok/s |
| 23 | 79.0 ms | 1,177 tok/s |

About 7 ms fixed plus 3.2 ms per request. Total output is flat from 8 requests on, so the decode supports about
1.0 to 1.1 requests per s. That is the 18,700 tok/s per chip of every point in section 2.1.

VR200 for comparison (running requests estimated from request rate and generation time): about 10 running at ITL
4.4 ms and 2,100 tok/s, about 32 running at ITL 7.76 ms and 4,100 tok/s. Its step grows 1.76x for 3.2x the batch;
the TPU step grows 3x for 3.7x the batch.

### 4.2 Where the step goes (xprof, 6 running requests)

`j-9324ce54-9c1c-48e8-8dc5`, rank 0 of the decode, 10 consecutive steps of 48 rows (6 requests x 8 verify tokens),
named megakernel regions on. The step period in the trace is 23.2 ms, against 25.5 ms from the log, so the capture
does not distort the timing much.

| Part of the step | Time | Share of step |
|---|---|---|
| Outside the megakernel (draft model, sampling, KV write, host) | 2.9 ms | 13% |
| Megakernel `muse_megakernel_r48_q8` | 20.3 ms | 87% |
| of which MoE (router and experts) | 14.9 ms | 64% |
| of which experts | 13.0 ms | 56% |
| of which attention (KV read included) | 5.2 ms | 23% |
| of which attention core | 3.6 ms | 15% |

- Per layer and step this rank runs about 94 expert chunks of 1.2 to 3.6 microseconds. The largest class is experts
  holding a single token (31 per layer); rows of different requests mostly select different experts.
- The estimate of 2026-11-24 that KV reads dominate was wrong: attention is a quarter of the megakernel at this batch.

#### The same at 20 and at about 24 running requests

`j-01fbc592-e567-4046-b51b`, rank 0, cap 22, capture threshold 16: three steps of 160 rows (20 requests) and two of
192 rows. Step period at 160 rows: 56 ms.

| Region, per step | 48 rows (6 requests) | 160 rows (20 requests) | Growth for 3.3x the rows | 192 rows | 
|---|---|---|---|---|
| Megakernel | 20.3 ms | 48.8 ms | 2.4x | 59.7 ms |
| MoE | 14.9 ms | 26.9 ms | 1.8x | 32.3 ms |
| of which experts | 13.0 ms | 21.9 ms | 1.7x | 26.3 ms |
| Attention | 5.2 ms | 17.2 ms | 3.3x | 21.7 ms |
| of which attention core | 3.6 ms | 12.2 ms | 3.4x | 15.8 ms |
| Rest of the megakernel | 0.2 ms | 4.7 ms | | 5.7 ms |
| Outside the megakernel | 2.9 ms | about 7 ms | 2.4x | |

- **The two halves scale differently.** MoE grows sub-linearly, as the weight-traffic model predicts (expert weights
  saturate near 128 rows; at 160 rows whole-expert chunks, `ex_full`, are 10 of the 22 ms). Attention grows exactly
  with the rows: every request reads its own 150K-token context, and nothing is shared between requests.
- So the 3.2 ms a running request adds to a step is, at this batch, about 0.86 ms of MoE, 0.86 ms of attention, 0.3
  ms of other megakernel work and 0.3 ms outside it (the rest is the difference between a fit and two points). The
  attention share of the megakernel rises from 26% at 6 requests to 35% at 20, and it is the part that cannot
  saturate.
- Against the roofline at 20 requests: MoE 26.9 ms for about 16 ms of weight traffic (60%); attention 17.2 ms for
  about 3.5 ms of KV traffic (20%). **Attention at large batch is the part furthest from its bound**: 0.86 ms per
  request and step where the KV read is 0.18 ms at 3.5 TB/s.
- This revises entry 6 of the journal: KV reads are not the main cost of a step at small batch, but attention is
  what makes the step grow linearly at large batch.

Method: `SGLANG_TPU_MK_TRACE_REGIONS=1`, libtpu `--xla_enable_custom_call_region_trace=true`, device tracer level 2,
and a capture that opens after 40 to 300 decode batches of the target size
([local-profile-hooks.diff](local-profile-hooks.diff)). Traces are read with [xplane.py](xplane.py) and
[xtl.py](xtl.py), which need no TensorFlow.

### 4.3 What the decode has to reach

To hold a p90 interactivity near 118 (mean about 145 tok/s per request) the step must stay at or under 28 ms.

| Requests per s | Total output | Running requests | Step now at that batch | Speed-up needed |
|---|---|---|---|---|
| 1.3 | 1,300 tok/s | about 9 | about 37 ms | 1.3x |
| 1.8 | 1,800 tok/s | about 12 | 47.5 ms | 1.7x |
| 7.3 | 7,300 tok/s | about 50 | about 170 ms (extrapolated) | 6x |

- The cost per running request has to fall from 3.2 ms to about 1.7 ms for aggregated parity. With the experts at
  56% of the step, they have to become about twice as fast; nothing outside the megakernel is large enough.
- More decode hosts do not help per chip: one prefill with two decodes is 12 chips at 1.3 requests per s, about
  16,300 tok/s per chip.
- The verify width is a lever, contrary to the first version of this report: the reference has a golden acceptance
  per width, and the aggregated profiles use 4-token verify. See section 2.4.
- KV memory does not bind: 12 requests hold 1.8M of the 4.41M tokens.

## 5. Prefill

### 5.1 Capacity

In `j-b79b6fed-ab27-4012-8846` a prefill batch runs in 79% of the seconds at 1.02 requests per s, so the ceiling is
about 1.3 requests per s. The PP8 prefill computes about 10,500 new tokens per s. The megakernel prefill program on a
TP8 prefill (probe `j-261db35b-f3ff-4bc7-bf8c`, 600 s) computes 10,000 to 11,400: no gain so far.

### 5.2 Recomputing cached context at concurrency 48

Prefill batches of the measured hour ([miss.py](miss.py)):

| | Concurrency 32 `j-c7068825-9edb-4f75-bcf4` | Concurrency 48 `j-b79b6fed-ab27-4012-8846` |
|---|---|---|
| Requests | 3,538 | 3,707 |
| Prefix cache hit rate | 97.0% | 94.6% |
| Theoretical hit rate (client) | | 97.3% |
| Tokens computed | 16.3M | 28.5M (+75%) |
| Recomputes of 32K tokens or more | 83 | 203 |
| Their share of the tokens computed | 26% | 45% |
| Hits read back from host memory | 34% | 74% |

- At most 75 sessions start in the hour at concurrency 48, so at least 120 of the 203 large recomputes are prefixes
  that had been cached and were lost.
- The runs log one `Recompute diag` line per request that computes 16,384 tokens or more ([diag.py](diag.py)). At
  concurrency 48: 255 such requests and 20.3M tokens in the hour; 145 of them (13.1M tokens, 65%) match no cached
  prefix at all, 34 match a prefix whose last sliding-window KV is gone (1.7M tokens unusable, 8%), 76 use their hit
  and have a long new tail. At concurrency 32: 184 requests, 8.5M tokens, 60 with no match.
- This explains why concurrency 32 beats concurrency 48 on every metric: at 48 the prefill does 75% more work per
  request.

What it is not, each tested at concurrency 48 with cap 8 on gsc (control `j-be59f085-239e-4acf-98f2`: hit rate
95.1%, 17,021 tok/s per chip, p90 interactivity 114.3, TTFT 31.2 s; it repeats `j-5ecdc4b1-1f6b-4dd2-afc4` within 1%
on all three metrics):

| Hypothesis | Run | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean | Hit rate |
|---|---|---|---|---|---|---|---|
| Control | `j-be59f085-239e-4acf-98f2` | 17,021 | | 114.3 | | 31.2 s | 95.1% |
| Windows are evicted in the wrong order | `j-34b0a5ca-fd81-474f-b7df`, prefill sessions off, evict superseded windows first | 16,928 | -0.5% | 113.0 | -1.1% | 31.2 s | 95.1% |
| The session cache never sees a session id (true: the mini-lb forwarded bodies only, and with sessions enabled the evict-superseded-first switch is forced off) | `j-82c7b424-645e-4c96-8a30`, session header forwarded | 15,740 | -7.5% | 115.8 | +1.3% | 36.1 s | 94.0% |
| The window pool is too small | `j-136ea185-c86d-4bf9-92d3`, window share 60% | void | | | | | the larger share shrank the full-KV pool; much lower hit rate in warm-up |

Delivering the session id makes things worse: header sessions are never released, so finished conversations stay
protected while live ones lose their window (2.5M matched tokens unusable against 0.8M).

Outcome of the host-pool hypothesis: wrong. Same control, 3600 s each:

| Change | Run | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean |
|---|---|---|---|---|---|---|
| Control | `j-be59f085-239e-4acf-98f2` | 17,021 | | 114.3 | | 31.2 s |
| Host cache 76 GB per rank | `j-d6a71b96-588d-4c8c-9cd1` | 17,319 | +1.7% | 111.8 | -2.2% | 29.8 s |
| Window share 30% | `j-46cb0aff-1867-4899-b29a` | 17,178 | +0.9% | 113.0 | -1.1% | 30.3 s |
| Session id forwarded, chunks deferred | `j-bafb8044-1ef2-4346-9fbf` | 16,825 | -1.2% | 114.5 | +0.2% | 31.6 s |

The client prints its own bound: `Theoretical Prefix Cache Hit` 97.36% at concurrency 48 (97.68% at 32) against a
measured cache read of 96.5% to 96.6% (97.2% at 32). The large recomputes are mostly trajectories that the replay
starts part-way through, which no cache can serve. Cache configuration is closed.

### 5.3 What the prefill has to reach

| | Now at concurrency 48 | At the theoretical hit rate |
|---|---|---|
| New tokens per request | about 7,700 | about 4,000 |
| Ceiling at 10,500 tok/s of compute | 1.3 requests per s | about 2.6 requests per s |

The second column counts compute only; reading hits back from host memory and sending the KV to the decode are not
timed per request. Restoring the hit rate is therefore enough, on compute, for aggregated parity (1.8 requests per
s), and it costs no kernel work.

### 5.4 Prefill findings with 4-token verify

- Profile of the cold phase (`j-edfde4b0-64d7-4f02-8c93`, and again `j-b466f7f6-0893-4984-b4fc`, whose capture also
  fell on cold requests): a 4,096-token chunk takes `145 ms + 0.68 ms per 1K tokens of context` on rank 0, back to
  back, with no host wait; global attention is 68% of the chunk at 350K tokens of context. 40 consecutive chunks at
  about 175K of context: 230 to 325 ms each.
- Compiling 1,024 and 2,048-token graphs next to the 4,096 one changes nothing (`j-28b224e7-856e-47d7-bdce`:
  19,777 / 95.5 against 19,807 / 94.9; -0.2% / +0.7%). Padding of short turns is not where the time goes.
- Decode occupancy over the steady hour, from `Decode batch` lines:

| Concurrency / cap | Running (mean) | At the cap | Decode KV pool 95% full | Waiting on prefill (pre-allocated + in transfer) |
|---|---|---|---|---|
| 32 / 8 | 6.1 | 47% of samples | 3% | 3.6 |
| 32 / 16 | 6.7 | 3% | 3% | 4.1 |
| 48 / 12 | 10.4 | 67% | 62% | 17.3 |
| 48 / 16 | 12.2 | 47% | 59% | 17.1 |
| 64 / 16 | 6.4 | 4% | 63% | 60.2 |

  At concurrency 32 the decode is not the limit. At 48, 17 requests wait between the stages and hold 2.3M of the
  decode's 4.4M tokens of KV. At 64 it is 60 requests: the decode pool is full of reservations and the decode
  starves. A limit on requests in flight between the stages would remove the cliff; it is not expected to raise the
  peak.
- The server logs kept for these runs are a sample (the kubelet rotates the container log faster than it is read),
  so batch counts per second cannot be used to tell how busy the prefill is in steady state. That number is still
  missing.

## 6. Levers, in order

| Lever | Stage | Effect | State |
|---|---|---|---|
| 4-token verify with golden acceptance 3.06 | decode | throughput +9.6% to +12.6%, p90 interactivity +14.2% to +24.3% | **Landed** (section 2.4) |
| Decode running cap 8 to 16 | decode | picks the point on the curve: 87 to 137 tok/s for 4.5% of throughput at concurrency 32 | **Landed** |
| Serve at concurrency 32 to 48 on 8 chips | both | 64 loses a third of the throughput | Measured |
| Limit requests in flight between prefill and decode | both | removes the overload cliff; TTFT at 48 | Not tried |
| Prefix cache configuration (host pool, window share, session id, eviction order) | prefill | -1.2% to +1.7% | **Closed**, at the ceiling |
| Smaller prefill graphs | prefill | -0.2% | **Closed** |
| Megakernel attention at large batch | decode | per-request cost of 2.0 ms has to reach about 1.2 ms for aggregated parity at 12 running | Traces done; kernel work |
| Prefill chunk time (145 ms fixed per 4,096 tokens on a PP8 rank) | prefill | sets the prefill ceiling once the decode is faster | Needs the steady-state profile first |
| Decode on the submission branch's megakernel | decode | unknown | **Blocked**: that branch's PP8 prefill stalls at warm-up (JOURNAL entries 6c and 13) |
| TP8 megakernel prefill | prefill | none measured | **Dropped** |

Reaching aggregated parity (1.65x) from here is not a configuration change. The arithmetic: 1.8 requests per s needs
1,800 to 2,000 output tok/s from the decode (it gives 1,335 at 16 running) and a prefill that sustains 1.8 requests
per s; both are kernel-level work (decode attention and experts at batch 12 to 16; prefill chunk cost).

## 7. Open

- In flight: `j-5e0ad0dc-7c67-4e74-a399` (concurrency 48, cap 16, 3600 s, prefill profile opening after 6,000
  batches, to measure the prefill's busy fraction and per-chunk cost in steady state) and
  `j-e7d35150-585a-41a6-bdd6` (concurrency 40, cap 16, a curve point between 32 and 48).
- Which stage sets the 1.1 requests per s at concurrency 32 to 48 (see section 1).
- The actual hit rate of the aggregated engine (its log has no batch lines).
- A like-for-like run of one configuration on both clusters.
- VR200 parity is out of reach of configuration: it needs about 6.7x.

## 8. Files

| File | What |
|---|---|
| [xplane.py](xplane.py), [xtl.py](xtl.py) | Stand-alone readers of `.xplane.pb` traces: per-event totals and a timeline |
| [steptime.py](steptime.py) | Decode step time per running-request count from `Decode batch` log lines |
| [miss.py](miss.py) | Prefill hit rate, large recomputes and host share from `Prefill batch` log lines |
| [local-profile-hooks.diff](local-profile-hooks.diff) | Local changes to the write-back tree (base `be53364f9d`): running cap, config overrides, profile capture hooks |

Dashboards: `d-026c5a6c-5efd-439d-86ef` (TPU P/D arms), `d-c48f8e92-e88b-460e-9b93` (against VR200 and GB300), `d-b463005e-9465-47a7-91b2` (per dollar, 2026-12-09: SP+EP P/D with the window fix on and off, TPU aggregated, VR200; http://go/cdk-portal/dash/d-b463005e-9465-47a7-91b2). Jobs on
gsc were run as described in [../../skills/cdk-gsc/SKILL.md](../../skills/cdk-gsc/SKILL.md).

## 9. Gap to the latest VR200 curve and what closes it (2026-12-02)

Supersedes the aggregated reference and gap figures in sections 1-3 (33,860 / 1.65x): the aggregated reference is now
`j-efba50e6-8112-4bd1-8628` and the P/D best points are the v2-decode runs of journal entry 24.

### 9.1 The curves (per accelerator, p90 interactivity >= 100, InferenceX API pulled 2026-12-02)

Snapshot: [data-inferencex-muse-2026-12-02.json](data-inferencex-muse-2026-12-02.json). The VR200 curve is still the
2026-11-19 one (six points); nothing newer is published.

| System | tok/s per accelerator | req/s per accelerator | p90 interactivity | Gap to VR200 (tok/s) |
|---|---|---|---|---|
| VR200, 4P+4D disagg, conc 264 | 165,142 | 1.178 | 120.3 | 1.00x |
| GB300, disagg 56 GPUs | 63,431 | 0.466 | 131.9 | 2.60x |
| B300, aggregated 4 | 47,916 | 0.304 | 108.1 | 3.45x |
| MI355X, aggregated 4 | 45,880 | 0.293 | 101.4 | 3.60x |
| **TPU7x aggregated 4 chips** `j-efba50e6-8112-4bd1-8628` | 43,552 | 0.263 | 115.5 | 3.79x |
| GB200, aggregated 4 | 40,842 | 0.294 | 112.4 | 4.04x |
| B200, aggregated 4 | 38,985 | 0.289 | 113.6 | 4.24x |
| **TPU7x P/D 4+4, v2 decode** `j-4c05d489-6ae1-4509-8618` | 24,864 | ~0.166 | 114.7 | 6.64x |
| TPU7x published row (2026-11-02) | 20,949 | 0.152 | 139.1 | 7.88x |

Other VR200 points: 92,457 at 277.8; 73,532 at 400.0; 46,985 at 568.2; 9,108 at 1,136. The TPU decode step floor is
about 6.5 ms for one request (3.05 accepted tokens), i.e. at most ~470 tok/s for an unloaded request: the VR200 points
at 568 and 1,136 are out of reach of the current kernel at any load.

Differences to keep in mind: TPU requests carry more input (164K aggregated run vs 139K on VR200) and hit more cache
(97.2% vs 93.9%), so req/s is the fairer column; TPU runs pin the simulated draft acceptance; a VR200 GPU and a TPU7x
chip are not equal units of silicon, power or cost (not normalised here).

### 9.2 Where the P/D run is limited (`j-4c05d489-6ae1-4509-8618`, timed window)

| Quantity | Value |
|---|---|
| Decode running requests, time-weighted mean (cap 16) | 9.2; 25% of time at <= 4, 21% at 16 |
| Requests waiting on the prefill (decode `#transfer-req`, mean) | 16.7 |
| Prefill seconds with work | >= 87% (3,138 of 3,600 in a sampled log) |
| Prefill backlog | 0.9M pending tokens mean, 6.6 queued requests mean |
| Prefill rate while running (median) | 14.0K new tok/s on 4 chips (3.5K per chip) |
| Decode output at 16 running | 1,854 tok/s on 4 chips (464 per chip) |

The prefill is the binding side; the decode has about 1.4x spare. Per accelerator, VR200 does about 20K new tok/s of
prefill per GPU (9.42 req/s x 8,520 new tokens on 4 GPUs: 5.7x ours) and 2,349 output tok/s per decode GPU (5.1x ours).
Both halves are ~5x behind, so no chip split fixes P/D: a second prefill pod (12 chips) would move the limit to the
decode at ~0.154 req/s per chip, below today's 0.166.

P/D trails the aggregated run by 1.75x at the same interactivity because the aggregated run uses the megakernel prefill
and our P/D prefill is the older write-back PP8 program (the submission tree's PP8 prefill stalls in P/D, entries 13/21).
For tok/s per chip the aggregated layout is the better TPU architecture today.

### 9.3 Levers

| # | Lever | Applies to | Expected | Status |
|---|---|---|---|---|
| 1 | v2 decode megakernel in P/D | P/D | +14.5% / +23.5% tok/s, +81% / +44% interactivity | **Measured** (entry 24) |
| 2 | q4 plan for 24 and 48 rows (5-6, 9-12 requests; 32% of P/D decode time, ~60% aggregated) | both | ~1.05x | **microbench: 1.03x at 24 rows (noise level), 1.075x at 48 rows** (entry 25); e2e not run |
| 3 | Decode cost per running request (1.17-1.18 ms slope) | both | ~1.4x if the slope reaches 0.4 ms | projected; roofline to be rederived |
| 4 | Faster aggregated prefill, merge small prefill batches (30% under 4K tokens) | aggregated | 1.25-1.3x | projected |
| 5 | Megakernel prefill inside P/D | P/D | up to the 1.75x that separates P/D from aggregated | blocked by the PP8 stall; not reopened |

Levers 2-4 multiply to about 1.9-2.0x on the aggregated point: ~85K tok/s per chip, past GB300 (63K), about half of
VR200. The remaining ~2.3x has no identified software source. The aggregated analysis is in
[../2026-12-02-musespark-agg-headroom/README.md](../2026-12-02-musespark-agg-headroom/README.md).

## 10. Update 2026-12-06: the P/D curve after the 76 GB host pool and early close

Sections 1 to 9 predate these runs. Current curve (one hour each, prefill host pool 76 GB,
`SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1`), against the same points without early close [entry 69]:

| Concurrency / cap | Job | tok/s/chip | p90 interactivity | mean TTFT | throughput | interactivity |
|---|---|---|---|---|---|---|
| 32 / 16 | `j-17d2502f-06f8-4bfd-8ca6` | 24,517 | 152.7 | 4.8 s | +4.1% | -5.0% |
| 40 / 12 | `j-39941aea-7306-45ce-b477` | 25,558 | 138.2 | 7.0 s | +0.9% | -2.5% |
| 48 / 12 | `j-160bfc56-8c2a-4568-a954` | 27,362 | 129.7 | 10.7 s | +4.1% | -1.0% |
| 44 / 16 | `j-a98daa6e-4c25-4726-9f1e` | 27,006 | 120.8 | 7.0 s | +4.5% | -3.7% |
| 48 / 16 | mean of three | 28,405 | 113.8 | 8.7 s | +4.1% | -1.7% |
| 52 / 16 | `j-52e299fb-78fa-40d8-95fa` | 27,278 | 104.9 | 12.5 s | +1.6% | -5.5% |
| 56 / 16 | `j-e1a01523-b6ab-4a26-8824` | 24,859 | 102.0 | 20.7 s | +3.1% | -1.6% |

Gaps at about 115 interactivity: aggregated 43,552 / 28,405 = 1.53x (was 1.78x at the start of the week);
VR200 165,142 / 28,405 = 5.8x.

What the week's experiments say about where the rest is [entries 66 to 69]:

- The run is a closed loop: throughput = concurrency / turn latency. Prefill batches are short because the queue
  is empty, not because of a batching limit, so batching levers are null (seven closed, listed in
  `PREFILL_PD_OPTIMIZATION.md` 4.7 and the journal).
- A small request spends about 10 s to first token, of which about 8 pipeline ticks are compute. The rest is
  ticks waiting on cross-rank votes (bootstrap about 7 ticks, transfer release about 7). Early close removed part
  of the second; the bootstrap vote is the next one.
- KV transfer ships the whole context each turn (about 5 GB per request) but takes about 2.5 s whatever the
  size: it is quantized by ticks, not limited by bytes.
- Decode DRAM offload from the prefill is not a gain in any form tried: interactivity drops 6% to 36%.

## 11. Update 2026-12-07: nothing new landed; the attribution was corrected; what the next runs measure

**Curve.** Unchanged since section 10: best point 28,405 tok/s per chip at 113.8 p90 interactivity (concurrency
48, cap 16, 76 GB pool, early close). Aggregated 43,552 at 115.5 is 1.53x away, VR200 165,142 at 120.3 is 5.8x.

**Tried today, none a gain** (journal 71 and 73; 1 h each, gains against the same-point reference):

| Change | Concurrency | tput/chip | p90 inter. | Gain tput | Gain inter. | Verdict |
|---|---|---|---|---|---|---|
| First-stage bootstrap (`j-9c730190-fd47-4f69-9539`, `j-ed53b189-2e5a-4e83-928e`) | 48 | 28,706 / 28,664 | 110.8 / 109.6 | +1.1% / +0.9% | -2.6% / -3.7% | a move along the curve; not default |
| First-stage bootstrap (`j-383c9ec7-e713-4fdf-ae5b`) | 32 | 24,901 | 148.2 | +1.6% | -2.9% | same |
| Decode host cache write-back (`j-9b61fff7-88e8-440f-bb9e`) | 52 | 24,895 | 82.0 | -8.7% | -21.8% | closed |
| Decode premapped pool 8 GiB (`j-b65524d4-bffc-4166-9221`); 16 GiB was OOM-killed | 52 | 27,073 | 102.0 | -0.8% | -2.8% | closed |
| SP + TP megakernel prefill, 1P:1D (`j-b93926af-71fa-4b4c-95d4`) | 48 | 19,908 | 117.5 | -29.9% | +3.3% | stable, slower; no case for 1P:2D |

**What was wrong in sections 5 and 9, and what is measured now** (journal 72 and 73; skill rules 32 to 39):

| Earlier statement | Status | Measured |
|---|---|---|
| The lockstep hand-off costs 1.31x on the wall | a model output, never measured | stage waits 2% to 8% of device time, and about 14% with the pipeline empty (18 s of one run) |
| Experts are bound by the fp4 dequant, not by HBM | refuted | dequant 2% to 3%; half of the call is the weight stream at 2.9 to 3.1 of 3.5 TB/s |
| A quarter of the global attention is its empty loop | refuted | DMA wait hidden under the compute; the kernel is compute-bound, QK 37% and bound by producing scores |
| Host launches keep the prefill devices fed | confirmed | 3 to 4 programs queued at every launch; gaps under 5 ms are 0.2% to 0.3% |

The prefill therefore ranks: the tick itself (global attention about half of it), then the time the pipeline
stands empty, then the hand-off. If the empty time is lack of demand, a faster tick shortens latency and does not
add throughput by itself; the next runs decide that.

**PP stage prefill program** (v0, branch `musespark-pp-prefill-mk`): one stage as one program, with a 5 minute
bench and a full op profile: 219.4 ms per 8-layer step at 172K context, 58% of it the same global attention
kernel. It is a yardstick, not a gain: numerics unchecked, not wired into serving.

**Next measurement** (`repro/submeasure.sh`, six 1 h runs at concurrency 48): two baselines with the complete
device launch log and per-iteration scheduler logs of both pods (`MUSE_DIAG_LOG`, kept on local disk and copied
out, because the archived server log keeps only its last minute); the prefill tick slowed by 25 and 50 ms
(`SGLANG_PP_TICK_DELAY_MS`); the decode step slowed by a 4 and 8 ms host sleep (`SGLANG_DECODE_STEP_DELAY_MS`).
The slopes give what one millisecond of tick or step is worth in throughput and interactivity, measured rather
than taken from the cycle model. A headroom item then reads: measured time (source, coverage, sample size) x
measured slope = expected gain, against the 3.8% run-to-run spread. Assumption to check with the two points per
side: the response is linear and the same for faster as for slower.

Blocked at the time of writing: the VM's user credentials expired twice within the hour; the runs go in when
they are back.

## 12. Update 2026-12-07 (evening): where the P/D bottleneck is, PP8 and SP+TP prefill

Setup for every number here: 1P:1D, 4 chips per pod, TP8 megakernel v2 decode with a cap of 16 running requests,
76 GB prefill host pool, early close, AgentX replay, 1 h timed, cluster gsc. "Measured" means read from a run's
logs or its published result; "inferred" means derived from measured numbers.

**Summary.** The decode sets throughput and interactivity in both configurations: its step is bound by the
megakernel on the device. The prefill's problem is the latency of one request. On PP8 that latency is structural
(pipeline depth, lockstep, vote); the SP+TP megakernel prefill removes about half of it and then runs into a
capacity limit near 52 lanes. A second prefill pod (xP1D) does not shorten a request and does not pay for its
chips.

Section 14 (2026-12-08) corrects item 4 of 12.0 and refines this summary: the SP+TP prefill is kernel-bound, and at
the best point the decode already runs at 83% to 88% of its capacity.

### 12.0 Short answers

1. **Current points and why they differ.** Best PP8 point: 28,405 tok/s per chip at 113.8 p90 interactivity (48
   lanes, TTFT 8.8 s). Best SP+TP point: 29,010 at 111.6 (52 lanes, TTFT 7.5 s); at equal load SP+TP is +0.7% to
   +5.0% throughput at 48 lanes and +6.4% on both axes at 52 (measured). The gap is not kernel speed: the PP
   kernel needs 27% less device time per token than SP+TP's (347 against 475 us at 172K context). PP8 loses it in
   the pipeline: a chunk needs 8 ticks to cross the stages (2.33 s), every stage waits for the slowest one in the
   tick, and a request waits for a cross-rank vote before it enters (3.73 s from arrival to batch formed), so a
   request waits 8.8 s for its first token while the devices run a forward only 46.5% of the time. SP+TP has no
   pipeline, and its first token comes 3 to 4.4 s earlier at 48 lanes.
2. **Bottleneck with SP+TP.** At the best point (48 lanes) the two sides are balanced on average and the decode
   binds the interactivity: it runs 10.8 of 16 slots, which is already 83% of its output at the cap, and sits at
   the cap 35% of the time (section 14.2, measured). At the cap its step is 26.7 ms, of which 24.0 ms is device
   programs; p90 interactivity is the accept length over that step. From about 52 lanes the prefill queues (TTFT
   7.5 s at 52, 13 to 17 s at 56), and in every multi-pod layout the prefill is the limit (section 14.3).
3. **SP+TP with xP1D.** Measured and closed: 4P:2D (the same ratio on 24 chips) gives 17,669 tok/s per chip at
   102.7 (`j-1ab2fbd6-5095-4149-9c64`, 104 lanes) and 16,689 at 98.1 (`j-214ca15f-d720-4353-8c52`, 128 lanes),
   39% and 42% below 1P:1D at 52 lanes, with a longer TTFT (12.6 and 21.7 s). Journal 80.
4. **What limits the SP+TP prefill.** The kernel. *Corrected 2026-12-08: this item said "not the kernel, batch
   formation takes 60.6%"; that time is the scheduler waiting for the forward in flight.* About 65% of a 567 ms
   cycle is the forward, 16% the host-to-HBM load-back, 19% small host items, and batches are 89% full (section
   14.1, measured). `write_through` on the prefill changes nothing. The SP+EP program (experts split by expert,
   not by tensor) is 14% to 16% faster per step at 172K context and 24% to 28% at context 0 (section 14.4,
   measured at the microbench; not serving yet).

### 12.1 Decode (the same engine in both configurations)

- **The step is device-bound (measured, journal 75).** At 16 running requests a step is 26.6 to 26.8 ms at 48
  lanes; the device programs take 24.0 ms of it (megakernel 20.7 ms, draft forward 2.9 ms). An 8 ms host sleep per
  step is absorbed: the iteration stays at 25.3 ms.
- **p90 interactivity is that step.** It is the accept length over the mean step at the cap, so it moves only with
  the megakernel or with the batch-change steps.
- **Batch changes cost 10% to 14% of the time at the cap (measured).** 18 to 30 ms of device idle per admission,
  and a wait of 100 to 150 ms after 6% to 30% of the admissions.
- **Occupancy.** PP8, 48 lanes: 12.2 running on average, 47% of samples at the cap, about 17 requests waiting on
  the prefill or in transfer (section 5.4). SP+TP, 44 lanes: only a one-minute live sample of
  `j-8e79af32-acee-4e57-83fc` (three log lines, all at 16 running with 2 queued); consistent with a decode at the
  cap, not an hour's measurement.

### 12.2 Prefill, PP8: latency, not device capacity

- **The devices are not full (measured, `j-a71a01b2-28de-41b8-a258`, full hour, 8 devices, 20,947 ticks).**
  Forwards 46.5% of device time, empty stage slots 20.7%, running stages waiting for the tick's longest forward
  15.5%, hand-off and host 17.3%.
- **A request's 8.84 s to first token (measured, 5,465 requests):**

| Component | Time |
|---|---|
| Arrival to batch formed (bootstrap, ring vote, queue) | 3.73 s |
| First to last chunk | 0.41 s |
| 8-tick depth of the last chunk | 2.33 s |
| Last result to first token (KV transfer, decode admission) | 2.22 s |

- **Why.** Every chunk passes 8 stages; all stages advance at the pace of the slowest; a request waits for a
  cross-rank vote before it may enter. None of this depends on kernel speed.
- **Leverage on throughput is small (measured slope, journal 75):** about -0.03% throughput and +22 ms TTFT per ms
  of tick. Removing every bubble in section 12.2 is worth about +2% at 48 lanes (inferred). The fused stage
  program raised prefill tokens/s by 5.4% and end-to-end throughput by 1.1% to 1.3% (journal 77).

### 12.3 Prefill, SP+TP megakernel (+ decode transfer limit 12): capacity near 52 lanes

No pipeline, so no 8-tick depth, no lockstep and no vote.

| Lanes | Run | tput/chip | Gain vs PP8 | p90 interactivity | Gain vs PP8 | mean TTFT | Errors |
|---|---|---|---|---|---|---|---|
| 48 | `j-36323c79-f9be-417e-b96f` | 28,394 | +0.7% | 114.7 | +2.2% | 4.3 s | 20 of 6,283 |
| 48 | `j-d0e4a536-2e51-4419-b99e` | 29,608 | +5.0% | 110.1 | -1.9% | 5.7 s | 11 of 6,178 |
| 52 | `j-a2c0adc2-5252-4a0b-908d` | 29,010 | +6.4% | 111.6 | +6.4% | 7.5 s | 28 of 6,343 |
| 56 | `j-29b2dbfa-52ed-45cb-a963` | 25,435 | +2.3% | 108.9 | +6.8% | 13.1 s | 56 of 6,229 |

PP8 references: 28,202 at 112.2 (48 lanes, TTFT 8.7 s), 27,278 at 104.9 (52), 24,859 at 102.0 (56). The two
48-lane runs differ 4% in throughput, so the margin at 48 is not determined; at 52 both axes are outside noise.

- **The limit is now capacity.** TTFT rises from 7.5 s at 52 lanes to 13.1 s at 56: the prefill queues.
- **Open defect.** The decode rejects a closing pull above 256 pages (journal 78); it costs the errored requests
  above and aborts a run when it hits in warmup. Fix under test: decode `SGLANG_RAIDEN_MAX_BLOCKS=3072`
  (`j-8e79af32-acee-4e57-83fc`, `j-c8c31062-eff3-4587-a49d`).
- **Measured 2026-12-08 (section 14.1):** the limit is the forward, about two thirds of the prefill's cycle; the
  kernel's own split at 172K is global attention 43%, experts 33%.

### 12.4 P:D ratio

- **xP1D: measured and closed (journal 80, section 14.3).** 4P:2D gives 17,669 tok/s per chip at 102.7 (104 lanes)
  and 16,689 at 98.1 (128 lanes), 39% and 42% below 1P:1D. The 2P:2D control (22,020 at 104.4) shows that about 24%
  of that is the cost of a second pod per role at an unchanged ratio. (The arithmetic of journal 35, on the
  2026-12-02 configuration, had predicted 22.9K against 24.9K.)
- **1PxD: measured (section 14.3).** 4P:6D gives 19,684 tok/s per chip at 157.8: 32% less throughput than 1P:1D
  for 41% more interactivity; the four prefills are saturated and the six decodes run 3 to 5 of 16. The 2P:4D
  runs `j-98e246a0-f319-4bc5-ab19` (120 lanes), `j-36ee7c78-5dfb-4678-aa85` (144) and
  `j-00e05363-1706-4678-a65d` (168) failed in warmup with the prefill queue 22.8 deep; the cause of the failed
  transfer rooms was not determined.

### 12.5 What follows

1. Decode: the megakernel step and the batch-change steps are where both throughput and interactivity are set.
2. SP+TP prefill: the split is taken (section 14.1) and says kernel work, starting with SP+EP experts.
3. PP8 prefill: bubbles are bounded at about +2%; not the place for further work unless SP+TP is rejected.
4. Current state and order of work: section 14.5.

### 12.6 Why PP8's bottleneck is pipeline latency and not kernel time

**How a request moves.** The PP8 prefill is 8 devices in a ring, each holding 7 to 8 layers. A chunk of up to
4,096 tokens runs one stage per tick, so its result exists 8 ticks after it enters. All 8 stages hand off
together, so a tick lasts as long as the slowest forward in it. A request may enter only after the ranks have
agreed on it (ring vote), and its KV moves to the decode after the last chunk. Kernel time appears in exactly
one place: the length of a tick.

**Where the 8.84 s to first token goes** (48 lanes, `j-a71a01b2-28de-41b8-a258`, measured):

| Part of TTFT | Time | Depends on kernel time? |
|---|---|---|
| Arrival to batch formed: bootstrap, ring vote (0.95 s), queue | 3.73 s | only through the tick the vote rides on |
| First to last chunk | 0.41 s | yes |
| 8 ticks of pipeline depth for the last chunk | 2.33 s | partly: a tick is 181 ms, of which 31 ms is waiting for the slowest stage and 29 ms is a late host launch |
| Last result to first token: KV transfer, decode admission | 2.22 s | no |

About two thirds of a tick is the stage's own forward, and ticks are less than half of TTFT. So a kernel that is
10% faster shortens a tick by about 12 ms, not TTFT by 10%.

**What that is worth, measured.** The benchmark is a closed loop: throughput = lanes / time per turn, and a turn
is TTFT plus decode plus the replay's own gaps. Slowing the tick by 25 and 50 ms (`j-765e4281-8adb-4142-81f6`,
`j-fa3a2dae-22c8-49c0-887e`) cost 0.5% and 1.5% of throughput: about 0.03% per ms of tick and 22 ms of TTFT per
ms of tick. The same slope read forwards: the 10% faster kernel is about +0.4% throughput (inferred from the
slope). The direct test agrees: the fused stage program raised prefill tokens/s by 5.4% and end-to-end throughput
by 1.1% to 1.3%, with TTFT 1.0 s shorter (journal 77).

**It is not a capacity limit either.** Over the hour the devices run a forward 46.5% of the time and 20.7% is
empty stage slots; 78% of batches hold one request. The prefill is not short of device time, so a faster kernel
has no queue to drain at 48 lanes. A queue does form at 56 lanes (TTFT 20.4 s), but there the decode is already
past its best point.

**The check that would falsify this:** if kernel time were the limit, the SP+TP prefill, whose kernel needs 37%
more device time per token at 172K context (475 against 347 us, journal 75), would serve fewer tokens. It serves
as many or more (section 12.3) with TTFT 3 to 4.4 s shorter at 48 lanes, because it has no pipeline depth, no
lockstep and no vote.

## 13. Aggregated against P/D: where the gap is, and whether P/D can beat aggregated (2026-12-07)

Runs compared. Aggregated: `j-efba50e6-8112-4bd1-8628` (4 chips, TP8, megakernel v2 for prefill and decode, cap
20, 32 lanes, 2026-12-02; accounting from `../2026-12-02-musespark-agg-headroom/README.md`). P/D:
`j-8e79af32-acee-4e57-83fc` (4 + 4 chips, SP+TP megakernel prefill, megakernel v2 decode, cap 16, 44 lanes,
journal 79). Different images and dates; requests carry 165K tokens in the aggregated run and about 152K in the
P/D run, so requests per second is the fairer unit.

### 13.1 The gap

| | Aggregated | P/D | Gap |
|---|---|---|---|
| tok/s per chip | 43,552 | 28,840 | 1.51x |
| p90 interactivity | 115.5 | 115.9 | equal |
| requests/s per chip | 0.263 | about 0.19 (5,484 completed in 3,600 s on 8 chips) | 1.38x |
| chip-seconds per request | 3.8 | 5.25 | 1.38x |
| mean TTFT | 6.05 s (median 1.7 s) | 4.0 s | |

### 13.2 Where P/D's extra 1.45 chip-seconds per request go

| Per request | Aggregated | P/D | Basis |
|---|---|---|---|
| Decode work | 2.3 to 2.8 chip-s | about 2.2 of the 2.63 its pod has | P/D: 1,538 tok/s generated of 1,884 at the cap (82%), measured |
| Prefill work | 1.0 to 1.5 chip-s (by difference) | about 1.3 of the 2.63 its pod has | P/D: 7,904 new tok/s served against about 16.5K tok/s while running (microbench, 172K context), inferred |
| Decode pod not used | none | about 0.5 chip-s | decode below the cap 74% of samples |
| Prefill pod not used | none | about 1.3 chip-s | inferred from the row above |

The work per request is about the same in both layouts (3.5 against 3.3 to 4.3 chip-seconds): the engines are the
same kernels. The gap is chips that wait. In the aggregated engine a chip that has no prefill to do decodes, and
the reverse; in P/D each pod keeps its own slack for bursts, and the load is bursty (decode at the cap 26% of
samples and at half or less 35%; prefill queue non-empty at 28% of batches). Neither pod can be driven closer to
full: above 52 lanes the prefill queues (TTFT 13.1 s at 56) and more time at the decode cap lowers p90
interactivity.

What P/D pays on top, and what it gets back: the KV of the whole context moves to the decode every turn (3.1
requests in transfer on average); in return decode steps are never interrupted by a prefill batch, which in the
aggregated run costs interactivity (median 146 against an estimated 228 without prefill on the same chips).

### 13.3 Roofline: can P/D beat aggregated?

Let p and d be the prefill and decode chip-seconds one request needs, and u the fraction of a pod's time that can
be used at the target latency. Aggregated: `req/s per chip = 1 / (p + d)`, one pool, u near 1. P/D with Np
prefill and Nd decode chips: `min(Np * u_p / p, Nd * u_d / d) / (Np + Nd)`.

1. **With the same kernels the best case is a tie.** At the balanced ratio Np : Nd = p : d and u = 1 the P/D
   formula reduces to 1 / (p + d). P/D has no term that beats it.
2. **The balanced ratio is about 1 : 2, not 1 : 1.** p is about 1.3 and d about 2.2 chip-seconds. At 1P:1D the
   prefill pod is half idle by construction.
3. **P/D's two real advantages are worth about +10% at u = 1 (inferred).** A decode that is never interrupted can
   stay at the cap, where a step costs 1.71 ms per request against 1.99 at the mean of 10.5: d falls to about 2.2.
   With p = 1.26 (5,200 new tokens at 16.5K tok/s on 4 chips): 3.5 chip-seconds, 0.286 requests/s per chip against
   0.263.
4. **u is not 1 for separate pools.** At u = 0.80 to 0.85, which is what the decode reaches today, the same
   arithmetic gives 0.23 to 0.24: 8% to 13% below aggregated.
5. **Measured at the 1 : 2 ratio:** 2P:4D with 72 lanes per prefill fails with a prefill queue of 22.8 requests
   (journal 79). One SP+TP prefill at its present speed cannot feed two decodes.

So P/D on 8 to 12 chips with today's kernels does not beat aggregated; its ceiling is about +10% and its
realistic outcome is below. Three things can change that, each of which raises a term the aggregated layout
cannot raise:

- **A prefill engine faster than the one aggregated can run.** P/D may give the prefill its own parallelism. The
  PP stage kernel needs 27% less device time per token than SP+TP (347 against 475 us at 172K), but the PP8
  pipeline loses it (section 12.6); SPEP claims 13% at 128K (upstream PR 2655, being measured). Each 10% off p is
  about 3.5% on the balanced point.
- **Larger pools.** With several prefill and decode pods behind a router the bursts average out and u rises. This
  is how the VR200 curve is built (4P + 4D, 264 lanes). It needs the multi-pod layouts to be stable first
  (journal 79).
- **A decode kernel whose cost per request falls with the batch**, so that a full, uninterrupted decode is worth
  more than the +10% above.

Until one of these lands, aggregated is the better layout per chip on TPU7x, and the P/D work pays off mainly as
shared kernels (megakernel v2 decode, staging and transfer fixes) and as the basis for scale-out.

## 14. Update 2026-12-08: the prefill is kernel-bound, the best point is bound by decode utilisation, ratios, SP+EP

> **Corrected by section 15 (2026-12-08 22:00 UTC).** "The prefill is kernel-bound" (title, 14.1, lever order in
> 14.5) is wrong: measured on the device itself, the saturated prefill computes 51% to 55% of the time and spends a
> third of the hour blocked in the host-to-HBM load-back with the device idle. The decode statements stand.

Setup as in section 12 unless stated. New since section 13: sub-span timing of the prefill scheduler, a
`write_through` A/B, multi-pod ratios, the SP+EP prefill program at the microbench, and a non-preemptible queue
(gsc namespace `priority-dev`; its 120-minute limit allows a timed phase of 2,700 s). Journal entries 81 and 82;
lessons in `LESSONS.md`.

### 14.1 SP+TP prefill: two thirds of the cycle is the forward

`j-e807b47f-01b0-47b5-81c2`, 56 lanes, prefill rank 0, 4,837 batches, 7,268 new tokens per batch (89% of 8,192),
567 ms per batch (measured):

| Span of the scheduler thread | ms per batch | Share |
|---|---|---|
| `prepare_for_extend` (creates device tensors; queues behind the forward in flight) | 201.6 | 35.5% |
| Result sync | 165.1 | 29.1% |
| `init_load_back` (host to HBM) | 89.2 | 15.7% |
| KV send queue | 26.7 | 4.7% |
| Everything else (cache events, dispatch, chunking, idle) | about 84 | about 15% |

- The first two spans are the wait for the forward (inferred): they trade against each other cycle by cycle
  (394 ms comes with 12 ms, 3 ms with 259 ms), and in warmup with an empty pool the result sync is 19 us while
  `prepare_for_extend` is 380 to 400 ms. Their sum, 367 ms, matches the microbench's 365 ms for 8,192 rows.
- The removable host part is the load-back (net about 100 ms per batch, on the 36% of batches that load back)
  plus small items: at most about +15% to +19% prefill rate (modelled).
- `hicache_write_policy=write_through` on the prefill, 56 lanes (measured): no effect, closed.

| Run | Policy | tput/chip | p90 interactivity | mean TTFT |
|---|---|---|---|---|
| `j-e34e0ecc-706b-4cd3-bb75` | write_back | 26,333 | 100.7 | 16.8 s |
| `j-e807b47f-01b0-47b5-81c2` | write_back, sub-span log on | 26,269 | 103.2 | 17.1 s |
| `j-56180eb8-fe15-4e57-9f12` | write_through | 26,274 | 99.7 | 16.5 s |
| `j-a4d52672-6522-4345-899a` | write_through, sub-span log on | 26,480 | 101.3 | 16.4 s |
| Gain of write_through (means of two) | | +0.3% | -1.4% | -0.5 s |

### 14.2 The best 1P:1D point: balanced on average, bound by decode utilisation

`alisa-sptp-c48` (JobSet in `priority-dev`, SP+TP, 48 lanes, 2,700 s timed): 29,894 tok/s per chip at 113.2, mean
TTFT 5.0 s, 2 errors (measured). The cdk control over 3,600 s is 29,839 at 109.4, TTFT 6.0 s
(`j-c8c31062-eff3-4587-a49d`): the same point within run-to-run spread.

| | Value (measured, timed window) |
|---|---|
| Prefill: batches/s, cycle | 1.64, 610 ms |
| Prefill: new tok/s, new tokens per batch | 8,407, 5,129 (63% of 8,192) |
| Prefill: queue, idle | 1.3 requests, 5.8% |
| Decode: running (mean) | 10.8 of 16 |
| Decode: at the cap / at 8 or fewer | 35% / 36% of samples |
| Decode: gen tok/s at 4 / 8 / 12 / 16 running | 1,211 / 1,478 / 1,672 / 1,866 |
| Decode: gen tok/s (mean) | 1,553 |

- **Slots are not capacity.** Output is sublinear in running requests: half the slots give 79% of the output at
  the cap. The mean of 10.8 running is 83% of the output at the cap; in requests, 1.611 req/s arrive and the
  decode can finish about 1.83 req/s at the cap (modelled from 1,017 output tokens per request): 88%.
- **The occupancy is bimodal because congestion sustains itself** (inferred): a stream runs at 185 tok/s with 8
  running and at 117 tok/s with 16, so requests leave more slowly exactly when the decode is full; arrivals come
  in groups of 2 to 3 from one prefill batch.
- **p90 interactivity (113) is set by the third of the time at the cap.**
- **Consequence (inferred; the SP+EP serving run will test it):** at this point a faster prefill lowers TTFT,
  which in a closed loop raises the request rate at a fixed number of lanes and pushes the decode to the cap more
  often: throughput rises a little and p90 interactivity falls. That is a move along the curve. The curve itself
  moves with a cheaper decode step at 9 to 16 running requests, or with smoother arrivals.

### 14.3 P:D ratios (SP+TP, measured, 1 h timed, cdk)

| P:D | Lanes | Chips | Run | tput/chip | vs 1P:1D | p90 interactivity | vs 1P:1D | mean TTFT |
|---|---|---|---|---|---|---|---|---|
| 1:1 | 52 | 8 | `j-a2c0adc2-5252-4a0b-908d` | 29,010 | - | 111.6 | - | 7.5 s |
| 2:2 | 104 | 16 | `j-b53fb9d3-3e5b-4747-bdf7` | 22,020 | -24.1% | 104.4 | -6.5% | 22.2 s |
| 4:2 | 104 | 24 | `j-1ab2fbd6-5095-4149-9c64` | 17,669 | -39.1% | 102.7 | -8.0% | 12.6 s |
| 4:2 | 128 | 24 | `j-214ca15f-d720-4353-8c52` | 16,689 | -42.5% | 98.1 | -12.1% | 21.7 s |
| 4:6 | 208 | 40 | `j-7a2bcefb-c558-4bf1-becd` | 19,684 | -32.1% | 157.8 | +41.4% | 20.5 s |

- **No ratio beats 1P:1D per chip.** A second pod per role costs 24% at an unchanged ratio (2:2), so part of every
  multi-pod loss is the multi-pod path, not the ratio.
- **4P:6D trace (`j-7a2bcefb-c558-4bf1-becd`).** The four prefills are saturated and uneven: queue depth 16.7 /
  7.6 / 16.3 / 3.5 requests, idle 1% to 12%. The six decodes are balanced among themselves and underfed: 3.0 to
  4.9 running of 16, never at the cap, about 10 requests each waiting for KV from a prefill, 880 to 1,112 gen
  tok/s each. The router picks engines by a hash of the session id and never reads load.
- **Capacities per pod (measured):** one saturated prefill about 1.43 req/s; one decode about 1.5 req/s at 1P:1D
  and about 1.8 at the cap. The balance is near 1:1 to 1.25:1 today. The work ratio (1.3 prefill to 2.2 decode
  chip-seconds per request, section 13) says 3:5, which becomes right only when the prefill stops spending 2.8
  chip-seconds on 1.3 of work.
- A count-balanced session pin for the router is written and unit-tested (local commit `f95650aee5` on the
  serving tree, switch `SGLANG_MINI_LB_SESSION_BALANCE_WINDOW_S`). It has not run end to end: the multi-pod runs
  were preempted during the weight copy on the cdk shared queue and move to `priority-dev`.

### 14.4 Prefill parallelism: SP+EP at the microbench

Under expert TP every rank processes every row of the MoE; under EP a row goes only to the rank that holds its
expert. Upstream PR 2655's SP+EP program against SP+TP, same tree and image, one host, 8 layers of which 2
global, ms per step (measured; SP+TP `j-1f1a7875-546e-450e-8db4`, `j-08fbc833-d83f-4a32-9f46`; SP+EP
`j-cbd3f7dc-7534-4e9e-8ff8`, `j-28cc03f1-6336-4a6d-ab98`):

| Rows | Context | SP+TP | SP+EP | Gain |
|---|---|---|---|---|
| 4,096 | 0 | 18.87 | 14.33 | -24.1% |
| 4,096 | 128K | 29.56 | 25.20 | -14.8% |
| 4,096 | 172K | 33.59 | 29.02 | -13.6% |
| 4,096 | 580K | 67.53 | 62.88 | -6.9% |
| 8,192 | 0 | 33.29 | 23.83 | -28.4% |
| 8,192 | 128K | 55.26 | 45.26 | -18.1% |
| 8,192 | 172K | 62.85 | 52.96 | -15.7% |
| 8,192 | 580K | 130.09 | 120.15 | -7.6% |

- It compiles on our image only with the side-effect mark removed from two Pallas calls
  (`SGLANG_TPU_MUSE_SP_SIDE_EFFECTS=0`, local commit `1ba231e68d`). **There is no numerics check for the EP weight
  layout** (the reference reads TP slices), so these are speeds of a program whose outputs are not yet verified.
- In serving: PR 2655's program does not serve yet from its base; the serving tree's older SP+EP program (about
  2% faster than SP+TP at the microbench) does, and is 4.4% slower end to end (section 14.7).
- xprof of the SP+EP step at 4,096 rows: global attention 0.26 / 14.35 / 47.53 ms of 13.70 / 28.55 / 62.46 at
  context 0 / 172K / 580K (1.9% / 50.3% / 76.1%). Eight parameter variants of the attention kernel (key chunk,
  compute block, operand roles, fp8 feed, tile orientation) all lose or tie: its parameters are at their optimum,
  and what is left needs a structural rewrite or compiler support (`ANVIL_SPEP_PREFILL_KERNEL.md`).
- **PP does not change the roofline.** Total device work is the same for any split of 8 devices; PP buys a
  cheaper kernel per device group and pays in pipeline utilisation and latency. In the unit of the table above
  (4,096 rows, 172K): PP8 22.9 at 46.5% useful time = 49.3 effective (measured); SP+TP 33.2; SP+EP 29.0; PP2 x
  (TP4 attention + EP4 experts) 24.6 to 28.3 at a utilisation nobody has measured, within about 7% of SP+EP either
  way (inferred; a 4-device program does not exist, the megakernel prefill only builds at 8 devices).

### 14.5 What moves the curve now, in order

| # | Lever | What it moves | Evidence | State |
|---|---|---|---|---|
| 1 | Decode step at 9 to 16 running requests | interactivity and throughput at the best point | sections 14.2, 14.8. One exact gain found (-3.0% to -3.5% at 5-6 and 9-12 requests, bit-identical); the step at 16 requests is at its traffic bound and no knob moves it | landed: exact switch on by default (journal 84); nothing left to tune at 16 requests |
| 2 | SP+EP prefill in serving | TTFT; throughput above 52 lanes and in multi-pod layouts | sections 14.4, 14.7 | serves (side package in the serving tree); no gain at 48 lanes, to be measured where the prefill is the limit |
| 3 | Global attention of the prefill | half of the SP+EP step at 172K | section 14.4 | handed to a rewrite |
| 4 | Load-balanced routing for multi-pod layouts | prerequisite for any ratio other than 1:1 | section 14.3 | written, not measured |
| 5 | Host-to-HBM load-back on the prefill | up to about +15% prefill rate | section 14.1 | not started |

### 14.6 Distance to aggregated and to VR200

| | tput/chip | p90 interactivity | Best P/D as a share |
|---|---|---|---|
| TPU P/D, best (`alisa-sptp-c48`; cdk `j-c8c31062-eff3-4587-a49d` is the same point) | 29,894 | 113.2 | - |
| TPU aggregated (`j-efba50e6-8112-4bd1-8628`) | 43,552 | 115.5 | 69% |
| VR200 | 165,142 | 120.3 | 18% |

- **Aggregated.** P/D spends 5.25 chip-seconds per request against 3.8 (section 13); the work itself is 3.5. The
  difference is idle or inefficient chips: the prefill spends 2.8 on 1.3 of work, the decode 2.4 on 2.2. Reaching
  3.5 would put P/D at about 44K to 48K tok/s per chip, level with or up to 10% above aggregated (modelled).
  Levers 1 to 5 are the path; none of them alone closes the 31%.
- **VR200.** 5.5x above the best P/D point and 3.8x above aggregated. Parallelism and ratios are worth tens of
  percent; this gap needs multiples at the kernel (prefill global attention, decode megakernel step).

### 14.7 SP+EP in serving (2026-12-08 13:00 UTC)

**PR 2655's SP+EP program does not serve in our setup; none of the breaks is in the program itself.** Its base
(main at the PR's parent) does not bring up Muse Spark P/D on our images:

| # | Failure | Cause | State |
|---|---|---|---|
| 1 | `torch.cuda.Stream requires CUDA support` | the upstream GPU model class was selected | fixed locally |
| 2 | `does not support NVFP4 quantization` | upstream and TPU model register the same architecture name | fixed by `SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_tpu.models` |
| 3 | `QKVParallelLinear.__init__() got an unexpected keyword argument 'tp_rank'` | TPU model passes arguments the layers dropped | fixed locally |
| 4 | `'TpuModelOptNvFp4FusedMoEMethod' object has no attribute '_moe_runner_backend'` | TPU adapter skips a parent setup | fixed locally |
| 5 | `Model architecture MuseSparkForConditionalGeneration already registered` | lazy registration collides | fixed locally |
| 6 | JAX 0.11.2: `CompileTimeScopedVmemOom` on `_fused_rope_write` in the draft worker's warmup | draft-model KV writer; the same file compiles in our serving tree on JAX 0.10.2 | open |
| 7 | JAX 0.10.2: `cannot import name 'tpu_info' from 'jax._src'` (`sglang_tpu/pallas_export.py`) | the tree uses JAX 0.11 private APIs | open |

- The image is not the cause: `anvil-jax0112-97afaea9` and `muse-disagg` carry the same libtpu 0.0.50 and torch_tpu
  0.2.1.dev20261028; only JAX and the baked tree differ.
- With fixes 1 to 5 (local branch `musespark-spep-serving-compat`, `fc8f4758cc`) the prefill loads the TPU model
  and its weights and dies at 6 or 7 before an extend program compiles.
- Porting only the spep files into the serving tree is not small: the PR's spep calls main's sptp dense path, and
  a three-way merge of the seven PR files gives 37 conflict hunks in six of them.
- Needed: the image and launch configuration in which the PR author serves Muse Spark P/D from that base (in
  particular how the draft KV write compiles on JAX 0.11.2), or a rebase of the spep change onto a base that serves.
- *Update, journal 85:* the PR base's P/D protocol also does not match our decode, so the PR's megakernel was put
  into the serving tree as a side package instead (`SGLANG_TPU_MUSE_MK_SPEP_PR=1`, local branch `musesub2-spep-pr`,
  `80fc5e9b21`). It serves end to end with the default KV pool: `alisa-spep-pr-a` 29,588 tok/s per chip at 110.6,
  TTFT 5.32 s, 3 errors, against SP+TP 29,894 at 113.2, TTFT 5.03 s (-1.0% / -2.3% / +5.8%, inside the spread).
  The forward wait per prefill batch drops about 5% (467 to 444 ms), not the microbench's 14% to 16%; at 48 lanes
  the prefill is not the limit, so nothing moves end to end. Its place is above 52 lanes and in multi-pod layouts,
  which are not measured yet.

**The serving tree's older SP+EP prefill serves end to end** (`alisa-spep-old48d`, `priority-dev`, 48 lanes, 2,700 s,
EP experts on the prefill, TP8 megakernel-v2 decode; control `alisa-sptp-c48`; both columns from one extraction):

| | SP+TP | old SP+EP | Gain |
|---|---|---|---|
| tok/s per chip | 29,894 | 28,589 | -4.4% |
| p90 interactivity | 113.2 | 113.7 | +0.4% |
| mean TTFT | 5.03 s | 6.76 s | +34% |
| p90 TTFT | 11.36 s | 13.81 s | +22% |
| errors | 2 | 2 | 0 |
| Prefill: new tok/s | 8,432 | 8,202 | -2.7% |
| Prefill: batches/s | 1.64 | 1.42 | -13% |
| Prefill: new tokens per batch | 5,131 | 5,773 | +13% |
| Prefill: queue (mean) | 1.3 | 2.3 | +77% |
| Prefill: host-loaded share of cached tokens | 29% | 43% | +14 points |
| Decode: running (mean) | 10.8 | 9.9 | -8% |
| Decode: at the cap | 35% | 28% | -7 points |
| Decode: waiting for transfer | 3.7 | 5.6 | +51% |
| Decode: gen tok/s | 1,552 | 1,484 | -4.4% |

- The EP prefill path works with our decode: EP weight layout, Raiden transfer, draft KV; startup checks pass, 2
  errors as in the control, mean output 1,009 against 1,017 tokens.
- It is not a win: -4.4% throughput at equal interactivity, at the edge of the run-to-run spread at 48 lanes (the
  cdk points span 28,394 to 29,839). Its kernel is only about 2% faster, and there is a confound: the prefill KV
  pool had to shrink from 5,138,432 to 4,200,000 tokens (-18%) for the EP extend program to load (4.98 GB needed,
  4.14 GB free), which raised host load-back from 29% to 43% of cached tokens. The two effects were not separated,
  and the minimum shrink was not determined.
- Carry-over for the PR program: an SP+EP prefill in this tree pays that memory first, so its kernel gain has to
  be netted against more load-back.

### 14.8 Decode step per running request (microbench, 2026-12-08)

8 layers (2 global), 4 verify tokens, wall ms per step (measured; job-to-job spread about 3%):

| Running | 2K | 80K | 150K |
|---|---|---|---|
| 4 | 2.10 | 2.12 | 2.26 |
| 8 | 2.77 | 2.94 | 3.02 |
| 12 | 3.40 | 3.69 | 3.84 |
| 16 | 3.64 | 3.94 | 4.12 |

Where the step grows from 8 to 16 running (megakernel device time at 150K, `j-6988eb28-0089-4971-9bee`):

| Part | 8 running | 16 running | Difference | Share |
|---|---|---|---|---|
| Megakernel | 2.230 | 3.352 | +1.122 | |
| MoE | 1.711 | 2.361 | +0.650 | 58% |
| Attention, context part (150K minus 2K) | 0.235 | 0.477 | +0.242 | 22% |
| Attention, the rest (window layers, folds) | 0.268 | 0.460 | +0.192 | 17% |

- Scaled to 62 layers the megakernel is 26.0 ms at 16 running (serving: 26.6 to 26.8) and the slope is 1.09 ms per
  request. The slope is traffic: more requests touch more distinct experts and each is streamed whole (fp4 expert
  pairs at about 3.4 TB/s of weight bytes), and more KV. Seven knobs at 12 and 16 running lose or tie
  (`LESSONS.md` C.13). The 0.4 ms per request assumed in section 6 is not reachable by tuning this kernel.
- **One exact gain.** The tuned 4-token plan applied at 16 / 32 / 64 padded rows only, so 5, 6 and 9 to 12
  requests (24 and 48 rows; 25% of the decode samples at the best point) ran an untuned plan.
  `SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48` (serving tree `0c587edb2b`, default off) turns on the scheduling parts
  there (paired expert arms, depth-5 expert ring, group-end sends) without the two parts that change outputs
  (fp8 QK, pipelined attention tail):

| Requests | Untuned | Exact rows | Gain |
|---|---|---|---|
| 5 | 2.564 | 2.488 | -3.0% |
| 6 | 2.734 | 2.691 | -1.6% |
| 9 | 3.405 | 3.333 | -2.1% |
| 10 | 3.580 | 3.471 | -3.0% |
| 11 | 3.689 | 3.561 | -3.5% |
| 12 | 3.896 | 3.711 | -4.7% |
| 8 | 2.992 | 2.991 | 0.0% |
| 16 | 4.136 | 4.135 | 0.0% |

  Outputs are bit-identical to the untuned plan on all 8 ranks at all six buckets (seeded random weights). Expected
  in serving: mean step about -0.8%, p90 interactivity unchanged because the 16-request step is unchanged
  (modelled).
- **End-to-end A/B on cdk (measured, 48 lanes, 3,600 s):** control `j-9f91e777-6263-44e9-b65e` 29,912 tok/s per
  chip at 111.7, TTFT 5.96 s; exact rows `j-4e0b66eb-aaac-40d6-a01b` 29,973 at 108.7, TTFT 6.23 s (+0.2% / -2.7% /
  +4.6%, inside the run-to-run spread). In the decode logs the changed buckets gain +1.74% in gen tok/s and the
  unchanged ones lose 0.44%: a differential of +2.2 points, in line with the microbench. The 16-request bucket,
  which the switch does not touch, is 1.2% slower in the treatment run, so the lower p90 interactivity is run
  variation. No regression attributable; the switch is on by default in `repro/submktp.sh` since `29e5545`.
- **What this means for the curve (inferred).** At the cap the decode moves weight bytes at about the rate the
  hardware allows, so p90 interactivity at the best point is set by bytes per accepted token: more accepted tokens
  per step, fewer distinct experts per step, or less time spent at the cap. Kernel tuning of this megakernel is
  exhausted for the 16-request step.

### 14.9 SP+EP prefill kernel, round 3: routing skew, expert placement, memory, JAX 0.10.2 (2026-12-08)

4,096 rows, 8 layers, ms per step at context 0 / 172K (measured unless labelled).

**Routing skew.** The bench routes near-uniformly. `MUSE_PP_ROUTE_SKEW` adds a per-expert bias (its std) to router
scores whose own std is about 0.17; effective experts of 256: 216 at skew 0, 135 at 0.05, 57 at 0.1, 30 at 0.2, 14
at 0.5 (modelled).

| Skew | SP+EP | SP+TP | SP+EP gain | all-to-all wait per step (mean rank) |
|---|---|---|---|---|
| 0 | 14.24 / 29.16 | 18.73 / 33.71 | -24.0% / -13.5% | 0.49 |
| 0.1 | 15.20 / 30.21 | 20.52 / 34.89 | -25.9% / -13.4% | 1.40 |
| 0.5 | 16.71 / 31.79 | 18.60 / 33.70 | -10.2% / -5.7% | 4.08 |
| 1.0 | 17.05 / 32.19 | 18.86 / 33.81 | -9.6% / -4.8% | 4.02 |

- SP+EP slows with skew because lightly loaded ranks wait for the loaded ones; the expert kernels themselves get
  cheaper. SP+TP is flat (its 20.52 at skew 0.1 is one unexplained sample, so the -25.9% there is not reliable).
- Which skew is realistic has not been measured. A histogram of expert ids from a serving run would settle it.

**Kept change: popularity-aware expert placement.** Experts are dealt to ranks hottest first in snake order and the
weights move with the ids (env-gated, default off). Bit-identical to contiguous placement on all 8 ranks.

| Shape, skew | Contiguous | Placed | Gain |
|---|---|---|---|
| 4,096 rows, 0 | 14.24 / 29.16 | 14.20 / 29.39 | -0.3% / +0.8% |
| 4,096 rows, 0.1 | 15.23 / 30.08 | 14.62 / 29.14 | -4.0% / -3.1% |
| 4,096 rows, 0.2 | 15.87 / 30.89 | 14.44 / 29.17 | -9.0% / -5.6% |
| 8,192 rows, 0.1 | 26.16 / 55.67 | 24.52 / 53.86 | -6.3% / -3.3% |

Microbench only: serving needs the weights re-laid out at load and a per-layer popularity table.

**Memory.** Beyond weights and KV, SP+EP retains 1.04 GB per device at 4,096 rows and 1.84 GB at 8,192, about 0.65
and 1.24 GB more than SP+TP (the SP+TP figure is inferred). Its large buffers are sized for all pairs landing on
one rank (`cap` about rows x top-k, 8x the balanced need): receive buffer, combine source, w13 output, return
buffer. A cap at twice the balanced need would save about 0.53 / 1.06 GB but needs an overflow path (modelled).

**JAX 0.10.2.** With two small shims (a `tpu_info` fallback and a ref memory-space helper in
`sglang_tpu/pallas_export.py` and `batched_rpa/kernel.py`) the PR tree imports and runs on JAX 0.10.2 at the same
speed: 4,096 rows 14.51 / 25.25 / 29.22 / 63.16 against SP+TP 18.74 / 29.72 / 33.73 / 67.42 at context 0 / 128K /
172K / 580K (-22.6% / -15.0% / -13.4% / -6.3%); 8,192 rows -28.9% / -18.4% / -15.4% / -7.4%.

**Where the step waits** (context 0, 13.7 ms, region trace; the Muse scopes need `SGLANG_TPU_MK_TRACE_REGIONS=1`):
about 3 ms is waiting: gather relay stages 1.51, expert input waits 0.86 (plus about 1.0 of per-call overhead over
80 calls), EP return and chunk waits 0.41 to 0.47, o proj arrival 0.25. Sized, not built: a fused w13 -> w2 expert
kernel (removes per-call overhead and one 283 / 552 MB buffer), a smaller `cap` with an overflow path, the qkvg
per-head-slice exchange (+8.19 GB of weights per device for 20 MB less gather per layer).

Consequences for serving (inferred): (1) the JAX 0.10.2 result removes break 7 of section 14.7; (2) the memory
figure is what the older SP+EP lacked there (0.84 GB short). If the device KV pool is on the order of 40 GB (a
rough estimate, not read from the server), that is about 2% of the pool, so the 18% pool cut of that run was
probably far larger than needed and its 4.4% loss is not a fair measure of an EP prefill.

**Round 4 (same day).** (1) The EP buffers can be half-size with an exact fallback: `SGLANG_TPU_MUSE_EP_SPLIT_CAP=loop`
keeps 322 MB less per device at 4,096 rows and 658 MB less at 8,192 (1.036 -> 0.714 GB and 1.842 -> 1.184 GB), step
time unchanged (+0.2% / -0.5%), outputs bit-identical on all 8 ranks; that is about half of the extra memory SP+EP
needs over SP+TP. (2) A routing-histogram dump for serving exists (`SGLANG_TPU_MUSE_ROUTE_HIST`, serving tree
`60af01ef4a`), so the realistic skew can be read from a run (`j-905ca274-0cfa-43fc-85d3` is the first). (3) A fused
w13 -> w2 expert kernel is not a change of `gmm_v2` but a new kernel (loop order, second weight stream, weights held
across row tiles). (4) Popularity-aware placement in serving is designed, not built: a per-layer permutation from
measured counts, a membership test in the EP weight reader, and one gather of the router's ids.

## 15. Update 2026-12-08 (late): the prefill device is idle half of the time; real routing; revised order of work

New measurements: device-busy share of both servers from their own executable logs, the scheduler span each idle
gap falls in, real expert routing of the AgentX workload, SP+EP's forward measured on the serving device. Journal
entry 86; lessons A.0, A.0b, C.25, C.26, E.10, F.18, F.19. Scripts: `repro/dev_busy.py`, `repro/dev_gaps.py`,
`repro/pd_trace.py`, `repro/collect_gcs.sh`, `repro/route_hist.py`, `repro/ep_place.py`.

### 15.1 Device-level accounting (measured)

One device per server, time each executable ran on it (the device runs its queue in order, so the k-th start
pairs with the k-th completion), timed window only.

| Server, run | Lanes | Device busy | Forwards | Wall per forward | Mean forward (8,192 / 4,096 rows) |
|---|---|---|---|---|---|
| Prefill SP+TP, `j-e807b47f-01b0-47b5-81c2` | 56 | 51.1% | 4,441 | 804 ms | 444 / 240 ms |
| Prefill SP+TP, `j-e34e0ecc-706b-4cd3-bb75` | 56 | 55.3% | 4,559 | 783 ms | 464 / 268 ms |
| Prefill SP+TP, `alisa-sptp-c48` | 48 | 57.4% | 4,446 | 607 ms | 420 / 226 ms |
| Prefill SP+EP (PR program), `alisa-spep-pr-a` | 48 | 51.4% | 4,286 | 623 ms | 396 / 203 ms |
| Decode, `alisa-sptp-c48` | 48 | 90.7% | about 129,000 steps | - | 16 requests: 19.84 + 3.30 ms |

- **The decode is the device-bound side** (90.7%; host gaps between executables 8.2%). Half of its steps run the
  16-request program.
- **The prefill is not.** At 56 lanes, with requests waiting 17 s for a first token, its device computes about
  half of the time. The forward work is 1.29 chip-seconds per request (4,441 forwards x 406 ms x 4 chips / 5,587
  requests), on a pod that spends 2.6.

### 15.2 Where the prefill's idle time goes (`j-e807b47f-01b0-47b5-81c2`, measured)

| Device idle (47.5% of the hour, 2,792 gaps, mean 613 ms, p90 1.5 s) | Share of idle | Share of the hour |
|---|---|---|
| inside `get_next_batch_to_run` | 74.2% | 35.3% |
| short polling iterations (nothing admissible) | 24.3% | 11.5% |
| everything else | 1.5% | 0.7% |

Inside `get_next_batch_to_run` (62.6% of the hour): `init_load_back` **32.5% of the hour** (2,452 events over the
run, mean 547 ms, p90 970 ms), `prepare_for_extend` 26.2% (this one is the wait behind the forward in flight: a
forward is executing during 43% of `get_next_batch_to_run`). The load-back share grows during the run: 23% of wall
time in the first loaded ten minutes, 40% in the last.

- **Mechanism (read in the code, experiment running).** The overlap loop already issues the host-to-HBM copy of
  batch N+1 while forward N runs. What blocks is the eviction that makes room: under `write_back` the victims are
  copied to host at eviction time, synchronously on the scheduler thread. A copy-ahead window keeps the next
  victims backed up so that evictions do not wait; it is active here (the Python tree core is used on TPU) with its
  default of 4 chunks = 32,768 tokens, tuned on another model. A load-back batch here is 207K tokens on average
  (median 136K, p90 514K).
- **Why `write_through` changed nothing (14.1).** The host copy of a session that was loaded back is reclaimed
  as a duplicate; the session is written to host again at its next eviction under either policy.
- **Experiment 1, a larger copy-ahead window: fails at the system level, closed** (measured;
  `SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS=262144` on the prefill, 56 lanes, `j-32fda4cf-804a-4bc7-a074`
  against the control `j-b150325d-06e8-4934-b70b`, same trace):

  | | Control (window 32,768) | Window 262,144 | Change |
  |---|---|---|---|
  | Fence device syncs, warmup, per 120 s (`alisa-ca0-c56` / `alisa-ca262k-c56`) | 95 to 105 s | 0.6 to 2.5 s | gone |
  | Prefill device busy, same quarter hour | 51.7% | 69.2% | +17.5 points |
  | New tokens per batch | 6,479 | 4,088 | -36.9% |
  | Batches of 2,560 new tokens or fewer | 17% | 51% | +34 points |
  | Batches with the device pool 98% or more unevictable | 0% | 58% | +58 points |
  | Requests completed at minute 30 of the timed hour | 2,810 | 2,145 | -23.7% |
  | Full hour: throughput per chip | 26,263 | 18,609 | -29.1% |
  | Full hour: p90 interactivity | 100.4 | 109.2 | +8.7% |
  | Full hour: mean TTFT | 17.1 s | 30.9 s | +81% |
  | Full hour: prefix hit rate at the prefill | 0.9600 | 0.9456 | -1.4 points |

  The synchronous wait goes, as predicted, but nodes whose copy is in flight stay locked, the pool is unevictable
  most of the time and the admission cuts chunks to what it can get. A busy device running quarter-size batches
  delivers less than a half-idle one running full batches; the decode then starves. The run with a 524,288
  window (`j-ebed4329-0e29-491e-b0b3`) was cancelled.
- **What actually forces the full write-back** (read in `unified_tree_core.py`; pool sizes measured from startup
  lines): the prefill's device pool is 5.14M full-context tokens, the host tier about 20M, the working set at 56
  lanes about 7.2M. The host tier has room for the live sessions 2.5 times over, but under `write_back` host
  pressure reclaims "duplicates" first (host copies of sessions that are also on device) before it evicts by
  age. Once finished trajectories have filled the host tier, every session that is loaded back loses its host
  copy and must be copied to host in full at its next eviction.
- **Experiment 2** (prediction and falsifiers in `LESSONS.md`, section A): `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`
  on the prefill, 56 lanes, `j-f2a6273f-9144-48eb-8d8c`. Expected: write-back volume falls from about 123K to
  about 8K tok/s, `init_load_back` from a third of the hour to under 10%, batches stay full-size.
  *Result (measured, one hour, control `j-b150325d-06e8-4934-b70b`):* the mechanism holds and the switch is not a
  gain. `get_next_batch_to_run` 472 -> 195 ms per batch (-59%), wall per batch 774 -> 570 ms (-26%), prefill device
  busy 57.5% -> 79.8%; but the prefix hit rate falls 0.9600 -> 0.9424 (new tokens per client request 5,460 ->
  7,935, +45%; the loss is in tails of 8K to 64K tokens, whole prefixes are kept). End to end 26,263 -> 26,106
  tok/s per chip (-0.6%), p90 interactivity 100.4 -> 97.0 (-3.4%), requests 5,535 -> 5,431 (-1.9%). Full table in
  `LESSONS.md` section A. The shorter cycle is worth about a third more prefill capacity if the hit rate can be
  kept; that is the next change to find, and it matters for the decode-rich ratios more than for 1P:1D.

### 15.3 Real expert routing, and what placement is worth (measured)

`j-f007be7c-4a6b-45d1-a74c` (SP+TP, 48 lanes, `SGLANG_TPU_MUSE_ROUTE_HIST=20`): 172 batches of 8,192 live rows, 62
layers.

| | Value |
|---|---|
| Effective experts of 256 (mean over layers; layer 0 / layer 60) | 61 (129 / 23) |
| Hottest expert over the mean expert | 14.3x |
| Busiest rank over mean rank, contiguous blocks (SP+EP today) | 1.53 (p90 1.54) |
| Same, snake by popularity | 1.17 |
| Same, greedy table (`repro/ep_place.py`) | 1.07 (p90 1.11); built on the first half, scored on the second: 1.07 |
| Closest bench skew (`MUSE_PP_ROUTE_SKEW`) | 0.1 to 0.15 |

Microbench at that skew (8,192 rows, 8 layers, ms per step, context 0 / 172K):

| Skew | SP+EP contiguous | SP+EP placed (snake) | Gain | SP+EP contiguous vs SP+TP (33.29 / 62.85) |
|---|---|---|---|---|
| 0.02 (default) | 23.83 / 52.96 | - | - | -28.4% / -15.7% |
| 0.1 | 26.13 / 55.46 | 24.35 / 53.61 | -6.8% / -3.3% | -21.5% / -11.8% |
| 0.15 | 27.27 / 56.74 | 25.02 / 54.24 | -8.2% / -4.4% | -18.1% / -9.7% |

Runs: `j-d35e5430-1069-4bf8-951a`, `j-93dc24d9-dccb-42ba-92c5`, `j-e88b3648-ad7b-4f35-b94d`,
`j-8ae51950-939f-425d-91ed`. SP+TP was measured at the default skew only (its work does not depend on routing).

- Serving form of the placement: `SGLANG_TPU_MUSE_EP_PLACE_FILE` (local branch `musesub2-spep-pr`, `db726f8183`),
  table `repro/ep_place_agentx_tp8.json`. First end-to-end run `j-11cec81e-190e-489e-8d5a` with fixed-prompt output
  comparison against `j-5f456624-da4e-4a3c-934b`. *Results: pending.*

### 15.4 SP+EP's forward on the serving device (measured, 48 lanes, `alisa-sptp-c48` -> `alisa-spep-pr-a`)

| Forward | SP+TP mean / p50 / p10 / p90 (ms) | SP+EP | Gain |
|---|---|---|---|
| 8,192 rows | 420 / 377 / 289 / 596 | 396 / 349 / 263 / 585 | -5.8% / -7.5% / -9.1% / -1.8% |
| 4,096 rows | 226 / 202 / 180 / 294 | 203 / 175 / 153 / 285 | -9.8% / -13.2% / -14.9% / -3.0% |

This agrees with the microbench at the real skew. The "-4.9%" of section 14.7 came from stage timers that include
the load-back. End to end nothing moved at 48 lanes because the prefill device is idle half of the time there.

**SP+EP is not a servable configuration yet (2026-12-08 23:00 UTC):**
- *56 lanes* (`j-e24f79b0-b944-403e-86a5`, measured to minute 55.5): wall per prefill forward 704 ms against 804 /
  783 (-12.4% / -10.1%), new tokens per second at the prefill +5.0%, decode output -0.4%, throughput per chip
  about 26,900 against 26,269 / 26,333 (about +2.3%). The prefill delivers more and the decode does not.
- *Its prefill is OOM-killed on long runs:* exit code 137 `OOMKilled` in `j-98aff632-15ab-4bb9-b02c` after about
  62 minutes of load and the same abrupt end in `j-e24f79b0-b944-403e-86a5` after about 94. The SP+EP prefill pod
  holds 847 GiB against 819 to 823 GiB for SP+TP, under a 900 GiB limit.
- *Outputs:* the first fixed-prompt comparison used the benchmark's simulated acceptance, under which the decode
  emits placeholder text for any prefill, and showed nothing. With real acceptance, SP+EP with the placement
  table answers the three fixed prompts correctly, the 5,216-token retrieval prompt word for word like SP+TP
  (`j-e2e1c0f9-178c-402c-bdd2` against `j-6802f9f4-132e-4399-a269`; measured). SP+EP without the table
  (`j-84bba2d5-7c66-4a58-9ce3`) gives the same three correct answers; its texts and the table run's agree for the
  first 68, 90 and 500 characters and then differ in wording, at the same fork where two SP+TP builds differed.
  That is a three-prompt check, not an accuracy evaluation, and it does not show the placement to be
  bit-identical in serving (the microbench does): the same serving configuration has never been run twice with
  real acceptance.

### 15.5 Revised order of work

| # | Lever | Size | State |
|---|---|---|---|
| 1 | Unblock the prefill load-back (keep host copies of device-resident sessions so that an eviction writes only what is new; the copy-ahead window does not do it) | up to +48% prefill capacity (modelled upper bound) | copy-ahead closed; skip-reclaim run in flight |
| 2 | Ratio near 1P:2D with the balanced router (2P:4D on gsc; 1P:3D for the high-interactivity end) | ceiling about 0.26 req/s per chip against 0.206 today, +25% (modelled) | after 1 |
| 3 | SP+EP prefill with the placement table | forward -7% to -13%, placement another -3% to -4% | not servable yet: OOM-killed on long runs (25 GiB too much host memory); three-prompt output check passed |
| 4 | Prefill global attention rewrite | half of the SP+EP step at long context | handed over (`ANVIL_SPEP_PREFILL_KERNEL.md`) |
| 5 | Decode step | at its bound at 16 requests; host gaps are 8.2% of decode time | open |

Why 1 and 2 come first: at 1P:1D the four decode chips are full and the four prefill chips are half idle; a faster
prefill forward does not change that, and every multi-pod ratio tried so far (14.3) multiplied prefill pods that
were idle half of the time.

How the two sides take turns at 1P:1D, 56 lanes (`j-e807b47f-01b0-47b5-81c2`, measured): the decode is at its cap
of 16 for 62.1% of the hour (1,807 generated tok/s), below it with its window of 12 requests all still at the
prefill for 27.3% (1,341 tok/s), and below it with a short window for 10.6%. The decode's `#transfer-req` is that
window: a request enters it when the decode sends its pull request, and the prefill does not start a request
before that, so the prefill never sees more than `SGLANG_DECODE_MAX_TRANSFER_REQS` = 12 requests of one decode.
A perfect prefill at 1P:1D therefore buys at most the 27.3% state back, about +7% decode output; the rest of the
prefill's spare capacity needs a second decode to be used.


## 16. Update 2026-12-09: SP+EP with placement serves a whole hour; why the prefill and the multi-pod layouts lose; the decode's idle time; the ratio sweep

Measured unless marked. Details, tables with every run and the predictions written before each run are in
`LESSONS.md` (A, B.6, B.7, C.13b, C.13c, D.12, E.14).

### 16.1 Where each lever stands after tonight

| Lever (15.5) | Result | Reading |
|---|---|---|
| 1. Keep host copies of device-resident sessions (`j-f2a6273f-9144-48eb-8d8c`) | 26,263 -> 26,106 tok/s per chip (-0.6%), p90 interactivity 100.4 -> 97.0 (-3.4%) | The mechanism is confirmed: the blocking wait in `get_next_batch_to_run` falls 472 -> 195 ms per batch and the prefill device goes from 57.5% to 79.8% busy. The gain is spent again: hit rate 0.9600 -> 0.9424 (+45% new tokens per request, in tails of 8K to 64K tokens; whole prefixes are kept). The KV free fence waited 552 s in that run; the control did not log the fence, so that is not a comparison. Open: find the path that drops live tails |
| 3. SP+EP with the placement table, 56 lanes (`j-11cec81e-190e-489e-8d5a`) | 26,263 -> 26,668 (+1.5%), 100.4 -> 97.7 (-2.7%), TTFT 17.1 -> 16.0 s | The 8,192-row forward is 488 -> 364 ms on the device (-25%; without the table 439), the device 46.7% busy. The decode is at its cap 62% of the hour, so the faster forward is capacity 1P:1D cannot use. Served a whole hour without the OOM of the earlier runs; one survivor in three, so the ratio runs use a 72 GB host cache |
| 2. Ratios | in progress, 16.4 | A cause of the multi-pod loss was found first, 16.2 |
| 5. Decode | 16.3 | Not materially improvable by tuning or by removing idle time |

### 16.2 Two prefills lose because sub-agents were routed by their own id

The replay has 204 trajectories and 1,846 conversations: 58% of the requests come from sub-agent conversations
(3.8 requests each, mean input 92K tokens) that carry their own `X-Correlation-ID` and share a prefix with their
trajectory; the client busts the cache per trajectory. The router keyed on the conversation id, so with two
prefills a sub-agent reached the prefill that holds its prefix half of the time.

| Run | Routing | Prefill hit rate | New tokens per client request | tok/s per chip |
|---|---|---|---|---|
| 1P:1D, 56 lanes | - | 0.959 | 5,546 | 26,668 |
| 2P:2D, 104 lanes `j-b53fb9d3-3e5b-4747-bdf7` | hash of the conversation id | 0.951 / 0.942 | 5,980 (+7.8%) | 22,020 |
| 2P:2D, 104 lanes `j-8ec1e6fe-0790-49ba-a7e8` | count-balanced pins per conversation | 0.936 / 0.925 | 8,116 (+46%) | 19,701 (-10.5%) |

The balanced pins of section 14.3 made it worse: they even out conversations, which sends each new sub-agent to
the emptier engine. Fix, in the serving trees (`d3e51e712c`, `583a1182d8`) with unit tests: the client sends the
parent's id on sub-agent conversations (recipe hook `CLIENT_ENV`), the router routes by the root of the
conversation tree (`SGLANG_MINI_LB_SESSION_PARENT_HEADER`), and the pins count trajectories. Its effect is being
measured at 2P:2D against the hash.

### 16.3 Can the decode be made faster?

- **Tuning:** no. Cap sweeps move along the curve; seven kernel knobs at 12 and 16 requests lose or tie; the one
  exact gain (-1.6% to -4.7% at 5 to 12 requests) is in (14.8).
- **Expert parallelism on the decode:** exists in the tree, not a speed lever (read, not measured). The decode is
  bound by weight bytes; under EP the busiest rank reads 1.09x to 1.19x what a TP rank reads, and the tuned
  4-token plan is TP-only. The tree's own sweep puts it level with TP at 64 rows.
- **Idle time:** the device is 89.1% busy. Of the idle 10.9%, 3.0 points are host gaps inside steps, 5.0 are the
  admission of joining requests, 2.9 are starvation while the prefill serves one long uncached request alone
  (30 to 60 consecutive single-request batches with 11 requests waiting). None of the three is a lever of more
  than a few percent, and the last one is a TTFT lever, not a curve lever, at 1P:1D.
- **What is left:** fewer weight bytes per accepted token (a structural change to the step), or more decode chips
  per prefill, which is the ratio sweep.

### 16.4 Ratio sweep with the SP+EP prefill (measured 2026-12-09)

All with the placement table, 48 lanes per prefill, 72 GB host cache, one hour timed. gsc slices are two hosts, so
pod counts are even: 2:3 runs as 4P:6D and 3:4 as 6P:8D. Predictions were written before the runs (model: one
prefill gives 1.9 to 2.1 req/s when the decode is not the limit, one decode takes 1.5 to 1.8, so a prefill feeds
about 1.2 decodes and no ratio should beat 1P:1D per chip on the curve; falsifier: any point above the 1P:1D
curve at its interactivity).

| Ratio | Layout / lanes | Chips | Run | Predicted tok/s per chip | Predicted p90 interactivity | Measured tok/s per chip at p90 interactivity | Against the prediction |
|---|---|---|---|---|---|---|---|
| 1:1 | 1P:1D / 32 | 8 | `j-4df5b01d-7697-4eb9-84b6` | 23.5K to 25.5K | 145 to 155 | 26,814 at 125.8 | throughput +5% above the range, interactivity 13% below it |
| 1:1 | 1P:1D / 40, duplicates kept | 8 | `j-1295772e-8d77-473d-9ec1` | - | - | 28,648 at 117.8 | (added later) |
| 1:1 | 1P:1D / 48 | 8 | `j-3dcb2275-91ab-42e0-919b` | 29.3K to 30.3K | 108 to 113 | 29,984 at 105.3 | throughput inside, interactivity 3% below |
| 1:1 | 1P:1D / 56 | 8 | `j-11cec81e-190e-489e-8d5a` (76 GB) | - | - | 26,668 at 97.7 | - |
| 1:1 | 2P:2D / 96, hash of the conversation id | 16 | `j-13195069-7222-4128-83ea` | 22.0K to 24.5K | 105 to 112 | no result (server pod lost in warmup) | - |
| 1:1 | 2P:2D / 96, pins per trajectory | 16 | `j-53793fe8-643c-47c1-9679` | +10% to +20% on the hash run | - | 24,483 at 104.5 | top of the hash run's predicted range; the pins did not restore the hit rate (0.9475 / 0.9527) |
| 3:4 | 6P:8D / 288 | 56 | `j-1b1c302c-e192-4691-a1d0` | 22K to 25K | 120 to 135 | no result (server pod killed in warmup, exit 137) | - |
| 2:3 | 4P:6D / 192 | 40 | `j-bfae81e3-8470-4345-a31e` | 20.5K to 23.5K | 135 to 150 | 19,580 at 155.5 | throughput 4% below the range |
| 3:5 | 3P:5D / 144 | 32 | `j-527f9ff3-fcc2-40c8-ba62` | 19.5K to 22.5K | 140 to 155 | 18,614 at 136.8 | throughput 5% below, interactivity 2% below |
| 1:2 | 2P:4D / 96 | 24 | `j-8a8371ab-24dd-484d-b057` | 19.6K to 21.9K | 125 to 145 | 17,273 at 202.7 | throughput 12% below; the decodes are under-fed (interactivity 40% above the range) |

Reading: the model's main statement held (no ratio is above the 1P:1D curve at its interactivity), and every
layout with more than one prefill came in at or below the bottom of its range. The reason is the same in all of
them: a prefill delivers 205K to 240K tokens per second whatever is behind it (1P:1D at 48 lanes 240K, 56 lanes
208K, 2P:4D 207K per prefill), and with several prefills each one's hit rate is 0.92 to 0.954 against 0.965 to
0.971 alone. So adding decodes to a prefill does not raise what the prefill delivers; it only lowers the load of
each decode. The curve to beat stays 1P:1D: 26.8K at 125.8, 28.6K at 117.8, 30.0K at 105.3 tok/s per chip, against
the aggregated 43,552 at 115.5.

### 16.5 What "P/D equal to aggregated per chip" needs, in numbers (2026-12-09)

At the aggregated reference's interactivity (about 116), 1P:1D gives 28.6K per chip at 40 lanes: 229K tokens per
second on 8 chips, against 348K for two aggregated hosts. At that point (measured, `j-1295772e-8d77-473d-9ec1`):

- the decode host generates 1,472 tok/s with 9.2 requests running and is busy 89% of the time: it is the host that
  sets the interactivity, and it carries 40 lanes;
- the prefill host is busy 47.8% of the hour and has no work for 46.5% of it.

So at equal interactivity the idle half of the prefill host is the chip time P/D wastes, and the only way to use
it is a second decode behind the same prefill (1P:2D, 12 chips, 80 lanes): 458K tokens per second if the prefill
delivers twice what it does now, 38.2K per chip, 88% of aggregated. A third decode (1P:3D) would reach 44K per chip
but needs 705K tokens per second from one prefill, more than its kernel computes at a 0.96 hit rate. The prefill
host's delivery, not the ratio, is the lever, and today it stops at 205K to 240K because of the cache work around
each batch:

1. Its device pool holds 5.1M tokens; 80 lanes are a working set of about 10.4M. Every turn of a session that is
   not on device is a load-back of its whole prefix (about 130K tokens, 547 ms measured mean), and each load-back
   evicts as much.
2. Each eviction needs a host copy of the victim. The default policy drops host copies of device-resident
   sessions under host pressure, so each eviction copies the victim again, synchronously (prefill device busy
   49.5% at 56 lanes). Keeping the copies removes the wait (busy 78% to 86%) and costs host room, and the hit rate
   falls from 0.9575 to 0.9375, and to 0.929 under `write_through` (`LESSONS.md` I). Host slots are fixed (72 GB of a 900 GB host per rank is
   already 576 GB plus the window pool), so this is a trade, not a bug: stall or lose retention.
3. 46 requests an hour recompute 5.6M tokens of prefix whose full KV is in the cache, because no node on their
   path has a usable sliding-window copy (17% of the hour's new tokens; `LESSONS.md` J). This one is a loss under
   every policy and is being traced with a log-only diagnostic (`j-f2eb8f6c-241f-4237-a227`).

An aggregated host does not pay 1 and 2 at 32 lanes: measured in `j-34ab7828-8c77-454d-aa22` (section 16.7), 86%
of its cached tokens are served from device and the device is busy 95.3% of the hour.

### 16.6 A cache loss found and fixed: prefixes whose full KV is cached and cannot be used (2026-12-09)

**What was lost.** At 56 lanes, 46 requests an hour recompute 5.6M tokens of prefix whose full KV is in the
prefill's cache: 17% of all tokens the prefill computes in the hour. In 41 of the 46 the usable prefix is 0, so a
session of 100K to 650K tokens is computed again from its first token (the largest: 652,544 cached tokens of a
686,363-token request). The loss is the same under every eviction policy tried (34 to 46 requests an hour), and
each of these requests occupies the prefill for 10 to 80 batches, which is also what starves the decode behind
single-request chunk trains.

**Why** (measured with a log-only diagnostic, `j-f2eb8f6c-241f-4237-a227`; `LESSONS.md` J.8). The model has
sliding-window layers, so a cached prefix can be resumed only at a point where the last 2,048 tokens of
sliding-window KV are also cached. The prefill stores that window per chunk (a 2,048-token slice per 8,192
tokens, 25% of everything it computes) in a host pool of about 900 windows, which therefore turns over in about
13 minutes, and the pool frees one slice at a time in insertion order: the slice of an earlier point on a
session's path before the slice of a later one. When the last node of a session is shorter than a window, or
holds no window KV, it depends on the slice before it; that slice is freed first, and nothing on the path can end
a match any more although all of the full KV is still there. In the first 17 minutes of traffic 39 requests lost
4.42M tokens this way; 35 of them (96% of the tokens) trace to a slice freed by this pool, 1 to the device-side
window walk dropping a slice without a backup, and none to a prompt that diverges inside a cached node.

**Fix** (branch `musesub2-spep-swafix`, two default-off switches, unit tests reproduce the loss and its
removal; ported with its tests to the `main`-based branch):
`SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1` makes host pressure free first the slices that no resume point needs any
more and skip the ones that are still needed; `SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1` makes the device-side walk
back up a needed slice before dropping it.

**End to end** (56 lanes, one hour each, same tree and diagnostics, measured):

| | Control `j-17ff2577-9b8b-418a-9660` | Both switches `j-c1d979e8-2e2d-4ed4-9912` | Change |
|---|---|---|---|
| tok/s per chip | 27,210 | 28,105 | +3.3% |
| p90 interactivity | 102.8 | 101.6 | -1.2% |
| requests completed | 5,749 | 5,960 | +3.7% |
| mean TTFT | 15.03 s | 14.34 s | -4.6% |
| prefix hit rate | 0.9586 | 0.9626 | +0.40 points |
| cached full KV not used, M tokens (requests recomputed from token 0) | 4.90 (36) | 2.21 (12) | -55% (-67%) |
| new tokens computed per second | 9,213 | 8,469 | -8.1% |
| scheduler wait per prefill batch | 401 ms | 385 ms | -3.8% |

More requests from fewer computed tokens, with no cost elsewhere. The prediction held on throughput (+2% to +6%)
and missed on the size of the removal (predicted under 1.0M tokens left and a hit rate of 0.966): over the hour a
second shape of the same loss matters, which the first version of the rule did not cover. The rule is refined
(`33d40ff8bc`). With it, 48 lanes give **31,082 tok/s per chip at 109.0** (`j-b60c6f3f-8ed8-43b9-ba0c`: hit rate
0.9688, 0.87M tokens of cached full KV not used, mean TTFT 4.7 s), the best P/D point so far on both axes (the
earlier 48-lane point, on the tree without the team's five fixes, was 29,984 at 105.3); the same-tree control
`j-abadce22-1d2e-4729-8dba` is running.
A third switch that removes the synchronous backups of the same walk (`SGLANG_HICACHE_SWA_SKIP_SUPERSEDED_BACKUP`)
is in its first run (`j-670f21fc-50f4-4ac5-89f5`).

### 16.7 The aggregated engine measured with the device log (2026-12-09)

`j-34ab7828-8c77-454d-aa22`: the submission image and driver at 32 lanes on 4 chips, on gsc: **43,399 tok/s per chip
at 113.7** (reference 43,552 at 115.5), device busy **95.3%**, hit rate 0.9728 with 86% of cached tokens served
from device, 7.7 requests decoding on average, 4,725 new tokens per second. Against 1P:1D at the same
interactivity (40 lanes, 28,381 at 117.6: prefill busy 47.2%, decode busy 92.8%, hit rate 0.9685):

| Chip-seconds per completed request | Aggregated | P/D 1P:1D, 40 lanes |
|---|---|---|
| decoding | about 2.9 | 2.63 |
| prefilling (device busy) | about 0.8 | 1.34 |
| prefill host idle | - | 1.49 |
| total | 3.81 | 5.66 |

The decode host is as efficient as the aggregated engine's decoding. P/D loses the prefill host's idle half (it
has no work 43% to 47% of the hour at the load one decode host can take at this interactivity) and 0.5
chip-seconds of extra prefill work per request (smaller batches, 15% more tokens to compute). Using the idle
half means a second decode host behind the same prefill, which doubles the lanes on a device pool that holds one
decode host's working set: that is the cache problem sections 16.5 and 16.6 work on.

### 16.8 The window fix on the same tree, per dollar, and what is left to the aggregated engine (2026-12-09)

Dash: `d-b463005e-9465-47a7-91b2` (http://go/cdk-portal/dash/d-b463005e-9465-47a7-91b2): the P/D sheets with the
fix on and off, the TPU aggregated runs and the VR200 curve, with the portal's `million_token_per_dollar` against
p90 interactivity. The per-dollar column below is computed here by the portal's rule (tok/s per chip x 3600 /
10^6 / price per chip-hour; TPU7x $1.21, VR200 $3.61), not read from the portal.

| System | Job | Lanes | Tok/s per chip | p90 interactivity | M tokens per $ | Against aggregated |
|---|---|---|---|---|---|---|
| P/D 1P:1D, fix on | `j-b60c6f3f-8ed8-43b9-ba0c` | 48 | 31,082 | 109.0 | 92.5 | 72% |
| P/D 1P:1D, fix off | `j-abadce22-1d2e-4729-8dba` | 48 | 29,893 | 106.0 | 88.9 | 69% |
| Gain of the fix | | | +4.0% | +2.8% | +4.0% | |
| P/D 1P:1D, fix on (first predicate) | `j-c1d979e8-2e2d-4ed4-9912` | 56 | 28,105 | 101.6 | 83.6 | 65% |
| P/D 1P:1D, fix off | `j-17ff2577-9b8b-418a-9660` | 56 | 27,210 | 102.8 | 81.0 | 63% |
| Gain of the fix | | | +3.3% | -1.2% | +3.3% | |
| P/D 1P:1D, fix off | `j-8caf78c4-37da-438f-a115` | 40 | 28,381 | 117.6 | 84.4 | 65% |
| TPU aggregated | `j-34ab7828-8c77-454d-aa22` | 32 | 43,399 | 113.7 | 129.1 | 100% |
| VR200, 4 GPUs (sheet of 2026-11-03) | `j-f7a07815-5bd3-4ec1-9ca2` | 96 | 137,647 | 106.8 | 137.3 | 106% |

At 48 lanes the fix also cuts mean TTFT 19.9% (5.88 s to 4.71 s), raises the hit rate from 0.9656 to 0.9688 and
cuts the cached full KV that could not be used from 3.43M to 0.87M tokens in the hour. The third switch (no
synchronous backup for a superseded slice) is closed: -1.2% and -1.4% tokens against the two-switch run at 48 and
56 lanes; the backups it removes were 0.6% to 1.4% of the prefill's time (`LESSONS.md` L.7, L.9).

What separates the best P/D point from the aggregated engine (chip-seconds per completed request, measured):

| | Aggregated, 32 lanes | P/D 1P:1D, 48 lanes, fix on | Difference |
|---|---|---|---|
| all | 3.79 | 4.87 | +1.07 |
| decode computing | about 2.8 | 2.23 | -0.57 |
| prefill computing | about 0.8 | 1.21 | +0.41 |
| idle | 0.18 | 1.22 prefill + 0.20 decode | +1.24 |

The prefill host is idle 50.3% of the hour, a quarter of the pair's chip time and more than the whole gap. A
second decode host behind the same prefill would use it, and at today's prefill cost (1.21 per request) that
loads the prefill to 99.5%: it only works with a cheaper prefill per request.

**Measured next (1P:3D, 80 lanes on one prefill host, `j-45d7ab18-e11a-4543-acd4`): the idle half is not usable
capacity.** The prefill delivered 158K tokens per second against 249K at 48 lanes: 9,854 tok/s per chip at p90
297.8 on 16 chips, mean TTFT 60.8 s. The hit rate fell from 0.9688 to 0.9222, and 60% of everything the prefill
computed (26.0M of 43.2M tokens) was requests with no cached KV at all: whole conversations had left the cache.
82% of the remaining hits came back from host through the scheduler (522 ms per batch waiting, device busy 63%).

What follows for the comparison with the aggregated engine:

- Tokens per lane are set by the trace (about 5.2K per second per lane while the engines keep up), so throughput
  per chip is lanes per chip: aggregated 8.0 (32 lanes on 4 chips), P/D 1P:1D 6.0 (48 on 8).
- Decode hosts added behind a prefill add chips, not lanes (2P:4D: 4.0 lanes per chip). Lanes added to a prefill
  run out of cache between 56 and 80.
- **The deciding number is how many lanes one prefill host's cache carries at a hit rate of 0.965 or more: 48
  today.** At 64, a 3P:4D layout (192 lanes on 28 chips) would be at about 86% of aggregated per chip; equal to
  aggregated needs 64 lanes per prefill *and* per decode, which the decode cannot give at this interactivity.
- So on this workload P/D on TPU7x does not reach the aggregated engine per chip by cache management alone; the
  cache work is worth what it measures (+4.0% tokens, -20% TTFT at 48 lanes) and the next step that can move the
  ceiling is cache capacity per prefill host (`LESSONS.md` L.12).

### 16.9 The same stack on main (2026-12-09, in progress)

Two branches on the fork, on main `252f89ec5d`, no pull request: `muse-main-combined` (main + the cache fixes +
the three decode kernel ports + the window fix + the placement table + a megakernel P/D profile; the branch to
keep) and `muse-main-pd` (the same without the decode kernel ports; the control). **No end-to-end point exists on
main yet.** The first bring-up found a start-up crash of the megakernel prefill in P/D mode (fixed); the second
served 227 requests and then lost the decode engine to a device halt 8 minutes into the timed phase. Details and
the runs looking for the cause: `MAIN_PORT.md`, "Item 6, serving bring-up on gsc".

Capacity: the first submission of fourteen runs was preempted after 20 minutes when a 1,472-chip booking took back
what the cdk queue had borrowed; the queue is now about twice oversubscribed. The 40 and 56-chip layouts need a
booking to finish (`LESSONS.md` D.12).

### 16.10 Update 2026-12-10: backups that overlap the running forward (PR 2767), and the main decode halt

**Backups past the write horizon (draft PR `sgl-project/sglang-torchtpu#2767`, switch
`SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON`, default off).** The prefill scheduler's largest stall was the
device-to-host backup of evicted prefixes: every backup was held by the KV free fence until the forwards in
flight had finished, then copied with nothing running. A backup whose nodes were last written before the oldest
running forward was formed cannot be touched by any running forward, so it is now issued at once and overlaps
the forward.

| 1P:1D, same tree, same day, timed window | Lanes | Switch off | Switch on | Change |
|---|---|---|---|---|
| Scheduler blocked on device-to-host copies | 56 | 30.9% of wall | 13.4% | -17.5 points |
| | 48 | 23.3% | 10.6% | -12.8 points |
| Per synchronous backup wait | 56 | 8.4 ms | 3.8 ms | -55% |
| | 48 | 8.4 ms | 4.1 ms | -51% |
| KV free fence device syncs | 56 | 789 | 69 | -91% |
| | 48 | 1,604 | 136 | -92% |
| Host load-back, share of wall | 56 | 20.5% | 15.2% | -5.3 points |
| | 48 | 14.8% | 11.1% | -3.7 points |
| Prefix hit rate | 48 | 96.90% | 96.86% | -0.03 points |
| tok/s per chip | 56 | 26,291 | 26,437 | +0.6% |
| | 48 | 30,342 | 30,940 | +2.0% |
| p90 interactivity | 56 | 106.3 | 107.1 | +0.8% |
| | 48 | 105.5 | 107.3 | +1.7% |
| Mean TTFT | 48 | 5.33 s | 4.77 s | -10.4% |

Jobs: 56 lanes `j-c795035b-25b9-4ad6-8e5a` / `j-e9b81aa9-7633-4627-af4a`; 48 lanes, one hour each,
`j-6a1f19f6-c6b7-4c4b-bb55` / `j-7551f550-7752-47e3-be42`. Safety: 62 unit tests including three that compare
the copied KV with the written KV; an audit run with 503,568 unfenced backups and none copying a slot a running
forward writes (`j-bb156840-4a42-46cd-8ee2`); a known-answer validation whose right and wrong answers are the
same with the switch off and on (`j-b0e11817-af4c-4751-8cd8` / `j-2de9d578-4bb0-4fb7-a418`).

Reading: the mechanism is measured at both loads and is not in doubt. The end-to-end numbers move the right way
by about the spread between runs (a run of the 48-lane control's settings a day earlier gave 31,082 at 109.0),
so **no end-to-end gain is claimed on 1P:1D**: the decode sets the pace there, and prefill time that is freed
turns into prefill idle time. The change is worth having where the prefill is the limit (more decode per
prefill, or a faster decode), and it removes the largest single item from the list of prefill stalls. What is
left on that list, in order: host load-back of a cached prefix (11 to 15% of wall, bandwidth-bound at about
275K tokens/s), then the copies still made synchronously.

**Main.** Still no end-to-end point. The megakernel decode on main halts on device at the first step in which
newly arrived requests run while the engine is busy; arrivals into an idle engine are served (34 of 34). Ruled
out by experiment: the three decode kernel ports, 4 against 8 draft tokens, the decode radix cache, megakernel
bounds checks, commit #2708, request length, two requests arriving together, and disagreement between ranks.
Open: whether it needs a step in flight (overlap scheduling), under test in `j-41374c29-3c06-46c2-bab4`.
Details and the mistakes made on the way: `MAIN_PORT.md`.

### 16.11 Update 2026-12-10 evening: where the 48-lane point stands against aggregated, step by step

Full tables in LESSONS M (the second section of that letter). `j-6a1f19f6-c6b7-4c4b-bb55` (1P:1D, 48 lanes,
30,342 tok/s per chip at p90 105.5) against the aggregated `j-34ab7828-8c77-454d-aa22` (43,399 at 113.7):

| Chip-seconds per completed request | P/D | Aggregated | Difference |
|---|---|---|---|
| prefill compute | 1.23 | 1.11 | +0.12 |
| decode compute | 2.28 | 2.50 | -0.22 |
| idle devices | 1.45 (prefill 1.24, decode 0.20) | 0.18 | +1.27 |
| total | 4.96 | 3.79 | +1.16 (+31%) |

- The pair's compute per request is now below the aggregated engine's. The whole gap is the prefill device
  standing idle 50.2% of the hour; the decode device is 91.9% busy and at its cap of 16 on 44% of samples.
- **What does not close it** (all measured): a second or third decode host behind one prefill (16.4, LESSONS
  L.12: at 80 lanes one prefill runs out of cache, hit rate 0.922, TTFT 61 s, 9,854 per chip); two prefills
  (the cache splits); removing the prefill's backup waits alone (PR 2767: TTFT -10%, tokens within the spread,
  because the decode is the limit at 48 lanes).
- **What is left that can**, in order of expected size:
  1. A faster decode step on the same 4 chips: the pair is decode-bound, so decode speed converts one to one
     until the prefill becomes the limit near 1.5 times today's rate. This is the megakernel decode on main; it
     is blocked by the device halt at busy joins (16.10, MAIN_PORT), which is why that bug has the priority.
  2. More cache per prefill host, so one prefill can carry 64 to 72 lanes: the 80-lane run failed on capacity,
     not on compute (device 63% busy). Host tier size and the load-back path (14.8% of the prefill's hour at 48
     lanes) are the levers; PR 2767 becomes worth its 12 points of scheduler time only in that regime.
  3. With both, a layout with more decode chips per prefill starts to pay; without them it does not.
- VR200 (137,647 per chip at 106.8) stays 4.5 times above the best P/D point per chip and 1.5 times per dollar
  at the list prices used here (16.8); nothing in this list reaches it.

## 17. Update 2026-12-11: P/D on main passes the submission run; the decode-DRAM offload works with the draft; where the gap to aggregated and to VR200 stands

Day log with every run, prediction and mistake: `MAIN_PORT.md` (entries of 2026-12-11). Branches on the fork:
`muse-main-best` and `muse-main-best-offload`.

### 17.1 The best points (1P:1D, 8 chips, one hour, AgentX)

| Step | Run | Tok/s per chip | p90 / median interactivity | Req/s | Gain in tok/s on the submission run | Gain in p90 interactivity |
|---|---|---|---|---|---|---|
| Submission run (image of 2026-11-05), 48 lanes | `j-6a1f19f6-c6b7-4c4b-bb55` | 30,342 | 105.5 / 122.7 | 1.614 | | |
| main tip + launch profile only, 48 lanes | rung 0 | 4,856 | | | -84% | |
| + our cache fixes, window share of host cache 0.3 | rung 5 | 23,135 | | | -24% | |
| + non-blocking step uploads on the decode | `j-6daa55ce-ff14-498a-83e5` | 32,301 | 108.9 / 150.9 | | +6.5% | +3.2% |
| + host-path ports, router keep-alive fix | `j-0b94352d-ee35-4c0a-ab51` | 32,491 | 116.4 / 153.5 | 1.697 | +7.1% | +10.3% |
| + KV offload to decode DRAM, 48 lanes | `j-f3907970-07eb-436c-8add` | **34,004** | **131.0** / 158.9 | 1.768 | **+12.1%** | **+24.2%** |
| same, 52 lanes | `j-de5a5696-c8bb-4b21-9c2e` | 34,004 | 124.9 / 147.3 | **1.907** | +12.1% | +18.4% |

What each step was:
- **Window share 0.3.** Main sizes the sliding-window part of the host cache by device bytes (0.152); the windows
  of cached prefixes then fall out first and the prefix is unusable although its full-attention KV is cached.
- **Non-blocking step uploads.** Upstream gates them on pinned memory, which TPU hosts do not have; the decode
  blocked on every per-step upload.
- **Router keep-alive.** The mini load balancer closed idle connections after 5 s while the client pools them for
  300 s; requests failed with "server disconnected". 0 errors since.
- **Offload to decode DRAM.** Main refuses it with speculative decoding; the branch moves the draft's window
  sidecar as a third page set, and fixes a crash main has since its request-list refactor (the decode died on
  the first request leaving the queue with an open offer). At 56 lanes: +16% throughput, +38% p90 interactivity
  against the same tree without it.

### 17.2 Lane curves

| Lanes (1P:1D) | Submission line | main, no offload | main, offload |
|---|---|---|---|
| 16 | 14,230 at 238.0 | | |
| 24 | 21,725 at 169.0 | | |
| 32 | 27,056 at 125.9 | | |
| 40 | 28,381 at 117.6 | 30,062 at 139.0 | |
| 48 | 30,342 at 105.5 | 32,491 at 116.4 | **34,004 at 131.0** |
| 52 | | | 34,004 at 124.9 |
| 56 | 28,105 at 101.6 | 27,919 at 87.3 | 32,429 at 120.3 |
| 64 | 24,583 at 100.6 | 22,286 at 81.5 | 29,901 at 113.6 |

(tok/s per chip at p90 interactivity.) Without the offload the knee is at 48 lanes on both lines: past it one
prefill's device pool cannot keep the lanes resident. The offload moves it to 52 and flattens the fall.

1P:2D (12 chips) is a high-interactivity point, not a better one per chip: 72 lanes with the offload 19,592 at
204.8 (`j-8d725464-825c-4b44-869a`; 15,083 at 197.1 without). One prefill delivers 1.5 to 1.9 requests per
second whatever sits behind it.

### 17.3 Against aggregated serving, fairly

Aggregated reference profile rerun today on 4 chips: 8 lanes 14,905 at 426.0; 10 lanes 17,984 at 290.6; 16 lanes
27,345 at 185.1; 26 lanes 39,715 at 124.9; 32 lanes 43,399 at 113.7.

| Comparison | P/D (main, offload) | Aggregated | P/D against aggregated |
|---|---|---|---|
| Headline: best against best | 34,004 at 131.0 | 43,399 at 113.7 | -21.6% tok/s, +15.2% p90 interactivity |
| Equal p90 interactivity, about 125 | 34,004 at 124.9 (52 lanes) | 39,715 at 124.9 (26 lanes) | **-14.4%** |
| Equal p90 interactivity, about 131 | 34,004 at 131.0 | about 37,700 (extrapolated from the 26- and 32-lane points) | about -10% |
| Equal p90 interactivity, about 114 | 29,901 at 113.6 (64 lanes) | 43,399 at 113.7 | -31% |
| Equal load, 2 lanes per chip (submission line) | 14,230 at 238.0 | 14,905 at 426.0 | -4.5% tok/s, -44% p90 interactivity |
| High interactivity, about 205 (1P:2D) | 19,592 at 204.8 | about 25,500 (interpolated) | about -23% |

Reading: the two curves cross nowhere, but they are closest (10% to 14%) where the P/D pair is at its own best
point, 125 to 131. The aggregated engine keeps gaining throughput down to 114; the pair cannot follow because
its decode is full (94% busy at 48 lanes) and more lanes only queue at the prefill. At low load the aggregated
engine streams far faster per request (4 chips step few requests each; the pair's single decode steps all).
This morning the gap at equal interactivity was about 24%.

### 17.4 Against VR200 (InferenceX API pulled 2026-12-11, curve of 2026-12-08)

Snapshot: [data-inferencex-muse-2026-12-11.json](data-inferencex-muse-2026-12-11.json). The VR200 curve moved up
since section 9.

| System | Tok/s per accelerator | p90 interactivity | Against VR200 at about that interactivity |
|---|---|---|---|
| VR200, disaggregated, 32 GPUs, conc 1,024 | 184,472 | 124.8 | 1.00x |
| VR200, disaggregated, 28 GPUs, conc 768 | 161,568 | 142.9 | |
| VR200, disaggregated, 36 GPUs, conc 1,360 | 176,817 | 92.3 | |
| TPU7x published aggregated row, 32 lanes | 42,364 | 107.9 | 4.2x below |
| TPU7x aggregated rerun, 26 lanes | 39,715 | 124.9 | 4.6x below |
| **TPU7x P/D, main + offload, 52 lanes** | 34,004 | 124.9 | **5.4x below** |
| TPU7x P/D submission run | 30,342 | 105.5 | 5.9x below |

Same caveats as 9.1 (input tokens per request, cache hit rate, pinned draft acceptance, a GPU and a chip are not
equal units). Per accelerator nothing measured here approaches VR200; per dollar see 16.8, to be recomputed with
these rows.

### 17.5 What limits the best point, measured

At 48 to 52 lanes with the offload: decode 91% to 94% busy, prefill 44% to 46% idle, hit rate 0.97.

- **The decode is bound by the verify step itself.** In serving one step costs about 4.4 ms + 0.89 ms per
  running request (62 layers); 42% of steps run at the cap of 16; small programs 2.6%, accept/commit 2.0%, idle
  6% to 9%. Kernel benches on the branch: context length costs little (2K to 150K: +12%), 8 verify tokens cost
  +31% per step, the branch's kernel equals the submission line's (4.13 ms at 16 requests, 8 layers).
- **Closed today, with numbers:** a higher decode cap (20 at 48 lanes: -3.7% throughput, -24.5% interactivity;
  24 at 56 lanes: +7.5% and -23%); deferred relay stores; 1P:2D as a throughput layout; stride and session
  cache arguments; host cache of 144 GB per rank (does not fit).
- **Past the knee the prefill is bound by loads from host,** not by compute: at 56 to 64 lanes it idles with
  requests queued 17% of the hour before batches that load from host (upstream issue 2843). As read in the code:
  the load's page allocation waits for the running forward (held pages are counted as room, then cannot be
  used), and only then is the copy issued.

### 17.6 What can close the rest, in order

1. **Decode step time** (the bound at the best point). Each percent of step time is a percent of throughput
   until the prefill becomes the bound at about 1.9 requests per second. The fixed 4.4 ms per step (a quarter
   of a full step) is the part to attack: it is paid per step regardless of requests. Kernel work, not started.
2. **Prefill loads that overlap the forward** (issue 2843; a timer and a first switch are on
   `muse-main-loadahead`, timer runs are out). Worth the 17% of the prefill's hour at 56 to 64 lanes, i.e. it
   moves the knee further out; it pays in throughput only together with 1.
3. **With 1 and 2, the layout question reopens:** a second decode pays only if one prefill can feed it (it needs
   about 2.5 requests per second; today 1.9).
4. Aggregated serving keeps a structural advantage at low load (per-request streaming) that none of the above
   removes.

Not verified in this section: the offload's answer accuracy beyond the two-round synthetic check (75 right of 96
with it and without it); every point is a single one-hour run, and two runs of one setting have differed by up
to 2% in throughput and 7% in p90 interactivity today.

### 17.7 P/D against aggregated per request: prefill, decode, and what bounds each (2026-12-12)

Chip-seconds per completed request = chips x share of the hour / requests per second. P/D from the device logs of
the two best runs; aggregated totals from today's 26-lane run (3,740 requests in the hour on 4 chips), its split
from the 32-lane run analysed on 2026-12-10 (section 16.11), not re-measured today.

| Chip-seconds per request | P/D 48 lanes `j-f3907970-07eb-436c-8add` | P/D 52 lanes `j-de5a5696-c8bb-4b21-9c2e` | Aggregated (32 lanes, 16.11) | P/D 52 against aggregated |
|---|---|---|---|---|
| Prefill compute | 1.22 | 1.18 | 1.11 | +0.07 |
| Decode compute | 2.13 | 1.90 | 2.50 | **-0.60** |
| Prefill chips idle | 1.04 | 0.91 | | |
| Decode chips idle | 0.13 | 0.19 | | |
| Idle, all | 1.17 | 1.10 | 0.18 | **+0.92** |
| Total | 4.52 | 4.20 | 3.79 (3.85 at 26 lanes) | +0.41 (+11%) |
| Requests per second per chip | 0.221 | 0.238 | 0.264 (0.260 at 26 lanes) | -10% |
| Input tokens per request | 152.9K | 141.6K | 152.9K at 26 lanes | |

- **The pair computes less per request than the aggregated engine** (3.08 against 3.61 chip-seconds): its decode
  is cheaper by a quarter. All of the gap, and more, is idle prefill chips: 0.9 to 1.0 chip-seconds per request.
- **Bottleneck: the decode** (91% to 94% busy, 42% of steps at the cap). The prefill is 44% to 46% idle because
  the workload needs about 1.2 chip-seconds of prefill and 2.0 of decode per request, a ratio of 1 : 1.7, and the
  layout gives 4 chips to each.
- Throughput in tokens depends on the request mix too: at 52 lanes the pair completes more, shorter requests
  (141.6K input tokens) than at 48, so tokens per chip are equal while requests per chip differ by 8%.
- **Low load (the right of the curve):** at equal lanes per chip the pair's one decode engine carries twice the
  requests per step of the aggregated engine, and half its chips idle. With the measured step
  (4.4 ms + 0.89 ms per request) 16 requests against 8 predicts 0.62 of the aggregated interactivity; measured
  238 / 426 = 0.56 at 2 lanes per chip.

**Roofline if the idle is removed.** Prefill 1.2 + decode 2.0 + 0.15 residual idle = 3.35 chip-seconds per
request, 0.30 requests per second per chip: 13% above the aggregated engine. The pair's ceiling is above
aggregated; its layout keeps it below.

**What moves the curve, by region:**

| Region | Lever | Expected | Status |
|---|---|---|---|
| Peak (p90 115 to 130) | Chips in the ratio the work needs: 1P:2D (1 : 2) needs one prefill at about 3 requests per second (its compute limit: 4 chips x 0.9 / 1.2); then 12 chips / 3.0 = 4.0 chip-seconds per request and p90 interactivity near 200 | equal to aggregated in throughput at far higher interactivity | today the prefill stops at 1.8 to 1.9 requests per second on cache movement, not compute (issue 2843; offload gave +30% at 1P:2D) |
| Peak | Faster verify step, mainly the fixed 4.4 ms (a quarter of a full step) | one for one in throughput and interactivity until the prefill binds; the prefill has room for about 1.5 times the decode's rate | kernel work, not started |
| Peak | 2P:3D (20 chips), ratio 1 : 1.5 | 3.6 chip-seconds per request, 7% above aggregated | needs session-affine routing over two prefills; two prefills split the cache today |
| Right (p90 above 150) | Fewer requests per decode step: more decode engines per prefill | 1P:2D measured 19,592 at 204.8; 1P:1D with the offload at 24 lanes measured 21,763 at the same 204.8 (2026-12-12) | measured: 1P:2D does not pay per chip at this interactivity either (-10%) |
| Right | Use the idle prefill chips for decode at low load (the prefill engine keeps short requests and decodes them itself) | removes the factor 0.6 at low load | idea only; no code |
| Left (p90 below 115) | Cache capacity behind the prefill and loads that overlap the forward | moves the knee from 52 lanes outward | offload done; timer runs out |

## 18. Update 2026-12-13: what moved the P/D curve, what did not, and the distance to aggregated, GB300 and VR200 (two corrections inside: 18.2 and 18.4)

All P/D runs here are main (image `main-1f9d9f683c`) with the megakernel ports and the decode-DRAM offload, AgentX
trace replay, 45-minute timed phase on the nap queue unless noted, none crossing 00:00 UTC (see 18.6). Details by
topic: [PD_VS_AGGREGATED_GAP.md](PD_VS_AGGREGATED_GAP.md) (fair comparison with `devjain-tp-best`, later than this section and
correcting it), [INTERACTIVITY_ATTRIBUTION.md](INTERACTIVITY_ATTRIBUTION.md), [WRITE_BACK_JOURNEY.md](WRITE_BACK_JOURNEY.md),
[OFFLOAD_FIX_POSTMORTEM.md](OFFLOAD_FIX_POSTMORTEM.md), [GLM_PD_COMPARISON.md](GLM_PD_COMPARISON.md),
[PP_PREFILL_IMPROVEMENTS.md](PP_PREFILL_IMPROVEMENTS.md) (PP8 prefill: what was improved, gap to SP+EP, next steps), daily log
[MAIN_PORT.md](MAIN_PORT.md).

### 18.1 Three levers moved the curve, none of them an engine change

| Lever | What it is | Measured effect |
|---|---|---|
| Balanced routing | each new conversation is placed on the least loaded prefill and decode and stays there: the image's own gateway (`--prefill-policy manual --decode-policy manual --assignment-mode min_load`, client option X-SMG-Routing-Key), or a small proxy that counts sessions active in the last 15 minutes in front of one gateway per prefill | 3P:5D at 144 lanes: p90 interactivity 175.2 → 197.1 (+12.5%) and +3% throughput (decodes 7.5 / 5.8 / 4.9 / 3.2 / 3.3 running → 5.1 / 4.8 / 4.9 / 4.5 / 5.0). 2P:3D at 112 lanes with the proxy: 29,581 and 30,026 tok/s per chip in two runs against 26,184 to 29,397 in six hash-routed runs; TTFT p90 9.6 to 11.5 s against 11 to 22 s |
| Decode cap 12 | at most 12 running requests per decode instead of 16 | 2P:3D at 112 lanes: p90 interactivity 156 to 160 → 177.4 (+11% to +14%) at 29,209 tok/s per chip, the top of the cap-16 range |
| Decode share | 3P:5D instead of 2P:3D | p90 153 → 175 to 197 for about 8% less throughput per chip |

Why they work (traced per request): the slowest tenth of requests are those whose decode had 13 to 16 running. The
decode has one compiled step for 13 to 16 requests, 18.8 to 19.8 ms for 3.06 tokens, which is 154 to 163 tok/s:
the p90 we used to report. Output length, turn, prompt length, acceptance and the client play no part. Anything
that keeps a decode at or under 12 running requests moves p90; a hash leaves one decode near the cap while another
idles.

### 18.2 The P/D curve against aggregated, at equal p90 interactivity

> **Correction (2026-12-13 09:36 UTC): "aggregated" in this section is not the best aggregated curve.** The
> reference below is my own rerun of the submission profile at 8 to 32 lanes (`j-08b94657-711c-4fe1-94c1`,
> `j-e554fab7-cdd0-444e-be48`, `j-520a4d80-c95c-4ce3-b8d4`, `j-bb4eec8f-4019-44b7-aeb2`, `j-34ab7828-8c77-454d-aa22`).
> The aggregated line on dash `d-98daa381-510e-4d1f-8641` (`devjain-tp-best`, image `muse-submission-fd30f88e01`,
> decode interval 256 at 16 and 22 lanes) is higher between p90 180 and 260: 29,601 at 221.9 with 22 lanes
> (`j-70831c76-1413-4fe6-9bb7`) and 25,462 at 252.8 with 16 lanes (`j-a9854b16-951f-4748-8d6c`). Its 22-lane point
> beats my 16-lane rerun (27,345 at 185.1) on both axes. Against that line (straight between its points at 113.1
> and 221.9, where it has no measurement):
>
> | P/D point | Against my rerun (table below) | Against the dashboard's aggregated line |
> |---|---|---|
> | 2P:3D, cap 12: 29,209 at 177.4 | +1% | about 34,480: **-15%** |
> | 3P:5D, 144 lanes: 26,462 at 196.7 | +0.5% | about 32,360: **-18%** |
> | 3P:5D, 144 lanes: 26,156 at 197.1 | -0.5% | about 32,320: **-19%** |
> | 3P:5D, 144 lanes: 25,437 at 201.1 | -1.9% | about 31,880: **-20%** |
> | 3P:5D, 120 lanes: 22,383 at 222.6 | -7% | 29,507 (next to a measured point): **-24%** |
> | 2P:3D, active-session: 30,026 at 156.1 and 29,581 at 159.1 | -10% | about 36,800 and 36,500: **-18% and -19%** |
>
> So "P/D is level with aggregated at p90 177 and 197" holds only against the submission profile swept in lanes,
> not against the best aggregated profile per load. Every "level", "+1%" and "-2% to +0.5%" below and in the daily
> log up to 09:27 UTC of 12-13 must be read with this. An aggregated rerun with the interval-256 profile on today's
> image, queue and run length is the control still missing.

Aggregated (TPU7x, 4 chips, our runs): 14,905 at 426.0; 17,984 at 290.6; 27,345 at 185.1; 39,715 at 124.9; 43,399 at
113.7. "Aggregated there" is a straight-line interpolation between the two neighbouring points.

| Layout, lanes, routing | Runs | tok/s per chip | p90 interactivity | TTFT p90 | Aggregated there | Gap |
|---|---|---|---|---|---|---|
| 1P:1D, 48 to 52, one engine each | several | 33,511 to 34,004 | 125 to 132 | 12 s | 38,400 to 39,715 | -13% to -14% |
| 2P:3D, 112, hash | 6 | 26,184 to 29,397 | 150 to 159 | 11 to 22 s | about 32,700 to 34,500 | -10% to -23% |
| 2P:3D, 112, gateway | 2 | 28,779 and 26,051 | 158.9 and 159.8 | 13.9 and 18.4 s | about 32,600 | -12% and -20% |
| 2P:3D, 112, active-session proxy | 2 | 29,581 and 30,026 | 159.1 and 156.1 | 11.5 and 9.6 s | about 32,700 and 33,300 | -10% |
| 4P:5D, 184, gateway (first 36 of 45 minutes) | 1 | 28,623 | 159.5 | 6.0 s | about 32,600 | -12% |
| **2P:3D, 112, gateway, cap 12** | 1 | **29,209** | **177.4** | 14.6 s | about 28,930 | **+1%** |
| 1P:2D, 60 | 4 | 24,159 to 25,775 | 186 to 191 | 23 to 30 s | about 26,900 to 27,300 | -5% to -11% |
| 3P:5D, 144, hash | 1 | 25,363 | 175.2 | 5.7 s | about 29,400 | -14% |
| **3P:5D, 144, gateway** | 2 | **26,156 and 25,437** | **197.1 and 201.1** | 5.7 and 6.9 s | about 26,280 and 25,930 | **-0.5% and -1.9%** |
| **3P:5D, 144, active-session proxy** | 1 | **26,462** | **196.7** | 5.0 s | about 26,320 | **+0.5%** |
| 3P:5D, 144, gateway, cap 12 | 1 | 25,006 | 198.5 | 12.4 s | about 26,160 | -4% |
| 3P:5D, 120, gateway | 1 | 22,383 | 222.6 | 3.2 s | about 24,020 | -7% |
| 3P:5D, 168, gateway (one prefill overloaded: queue 21 against 3) | 1 | 23,921 | 188.9 | 31.9 s | about 27,010 | -11% |

P/D is level with aggregated at p90 177 and 197 and 10% to 14% behind at p90 125 to 160. The two points at 197
are three runs with two different routers, 25,437 to 26,462, all within 2% of aggregated; the point at 177 is a
single run. In this
region the aggregated curve trades about 205 tok/s per chip for one unit of p90, so a gain of 10% in p90 at
constant throughput is worth about 10% of throughput at constant p90.

### 18.3 What did not move it

- **Removing the write-back eviction wait** (deferral, early load, batched backups, allocation reserve): the wait
  falls by half to three quarters and throughput does not change at 1P:1D, 1P:2D or 2P:3D. In serving the wait
  overlaps the running forward; the prefill is compute-bound, with bursts where one long recompute blocks its
  queue. Correct, harmless, not a performance feature.
- **Offload push fixes**: releasing declined pushes without an idle filter makes the offload push conversations
  that are about to return (-9%; without the eviction mark and without a gate -41%, through the window tier).
  With an idle gate of 3 minutes and no eviction mark the offload loses a quarter fewer prefixes (4.8M to 5.2M
  tokens per 45 minutes against 6.6M to 7.1M) and throughput is unchanged within noise. The offload itself is
  worth about 9% requests per second at 1P:2D (two runs without it against four with it).
- **Prefix-matching routing** (`cache_aware`): moves conversations away from their cache; half the throughput.
- **More prefill share** (4P:5D): no better than 2P:3D per chip at the same p90, but TTFT p90 6 s.

### 18.4 Distance to GB300 and VR200 (corrected 2026-12-13 09:53 UTC; InferenceX API pulled the same hour)

> **Correction.** The first version of this section used `input_tput_per_gpu`, which is input throughput divided by
> the *prefill* GPUs only (GB300 180,181; VR200 366,318), and concluded GB300 was 2.4x to 3.3x and VR200 3.1x to
> 3.9x ahead per dollar. The per-accelerator figure is `tput_per_gpu`, total throughput over all GPUs of the
> deployment (GB300 72,584; VR200 184,472 at p90 125). The dashboard's VR200 sheet always held the right values.

Per accelerator-hour prices: TPU7x $1.03, GB300 $2.31, VR200 $3.61 (team convention). Million tokens per dollar =
total tok/s per accelerator x 3600 / 1e6 / price. TPU aggregated is `devjain-tp-best` (straight line between its
points at p90 113.1, 221.9, 252.8, 342.6); "ours" is the P/D best line (section 18.2 and the frontier sheet).

| GPU curve, p90 | P:D GPUs | tok/s per GPU | M tok/$ | TPU aggregated there, M tok/$ | TPU aggregated / GPU | Our P/D there, M tok/$ | Our P/D / GPU |
|---|---|---|---|---|---|---|---|
| GB300 dynamo-trt, 125.9 | 8:12 | 72,584 | 113.1 | 140.2 (40,120) | 1.24x | 118.8 (34,004) | 1.05x |
| GB300 dynamo-trt, 178.9 | 8:16 | 63,026 | 98.2 | 119.9 (34,316) | 1.22x | 101.3 (28,997) | 1.03x |
| GB300 dynamo-trt, 246.9 | 8:24 | 51,259 | 79.9 | 91.7 (26,250) | 1.15x | no point | |
| GB300 dynamo-trt, 347.2 | 4:16 | 33,984 | 53.0 | 61.3 (17,527, extrapolated 5 units) | 1.16x | no point | |
| GB300 dynamo-sglang, 133.0 | 24:32 | 62,955 | 98.1 | 137.5 | 1.40x | 117.8 | 1.20x |
| GB300 dynamo-sglang, 196.1 | 8:16 | 46,342 | 72.2 | 113.4 | 1.57x | 92.8 | 1.28x |
| GB300 dynamo-sglang, 221.2 | 8:24 | 38,713 | 60.3 | 103.7 | 1.72x | 78.9 | 1.31x |
| VR200 dynamo-trt, 124.8 | 16:16 | 184,472 | 184.0 | 140.6 | 0.76x | 118.8 | 0.65x |
| VR200 dynamo-trt, 142.9 | 12:16 | 161,568 | 161.1 | 133.7 | 0.83x | 112.3 | 0.70x |
| VR200 dynamo-trt, 291.5 | 16:32 | 110,100 | 109.8 | 77.6 | 0.71x | no point | |

- Per dollar, TPU7x aggregated is ahead of GB300 disaggregated by 15% to 24% (best GB300 curve) and behind VR200
  disaggregated by 17% to 29%. Our P/D is level with GB300 disaggregated (dynamo-trt) and 30% to 35% behind VR200.
- Per accelerator, GB300 is 1.8x and VR200 4.6x a TPU7x chip at p90 125.
- The GPU deployments are decode-heavy (GB300 8 prefill to 12 to 24 decode GPUs) with mean TTFT 1.5 to 1.7 s; the
  TPU aggregated point at 32 lanes has mean TTFT 6.5 s.

### 18.5 What is left, in order of expected size

To pass aggregated across the curve (it is level at 177 and 197; 10% to 14% behind at 125 to 160):

| Lever | Expected | Status |
|---|---|---|
| Cap 12 and balanced routing together at 2P:3D with the proxy | the +12% of the cap on top of the proxy's level: about 30K at p90 near 177 | not yet run (credentials). At 3P:5D the cap changes nothing, as expected: its decodes never reach 13 running (25,006 at 198.5 against 25,437 to 26,462 at 197 to 201) |
| Cap 8 | p90 +26% to +34% from the step-time fit; costs throughput where decodes fill | not run |
| Host waits on the decode | p90 +2.4% to +2.7% (not +8% to +11%: the regular step is device-bound with 5 or more running, verify is 92% of the cycle; the real host-caused idle is two blocking waits per arriving request) | both waits removed on local branch `muse-main-decode-hostgap`; not yet unit-tested or run |
| Per-request cost of the verify step (0.77 ms per request) | p90 +13% to +15% for 20% | kernel work, not started |
| Fixed cost of the step (4.2 ms verify + 0.9 ms other programs) | p90 +4% to +6% per ms | kernel work, not started |
| Lanes per prefill: more cache behind each prefill (GLM holds about 70M tokens per prefill, we hold about 17M; its prefill feeds three decodes, ours about one) | hit rate 0.94 → 0.96 at 60 to 72 lanes would cut new tokens per request by about a third | needs host or decode RAM, or a smaller KV representation; the offload's own headroom is small (hit rate 0.960 → at most 0.966) |
| Long recompute blocking the prefill queue (a 185K-token recompute held 31 requests for a minute) | steadier delivery and TTFT | not started |

To approach the GPUs per dollar (2.4x to 3.9x away): nothing in the serving layer is of that size. The levers
of that order are per-chip compute (prefill tokens per second and decode step time per chip), tokens accepted
per step, and KV bytes per token (which sets how many conversations a prefill can keep and so how many decodes it
feeds). Those are model-kernel and numerics questions outside what was changed here.

### 18.6 Caveats

- Several points are single runs; identical 2P:3D runs with hash routing differ by up to 10%, identical 1P:2D runs
  by 6.7%. Aggregated values between measured points are interpolated.
- **A run whose timed phase crosses 00:00 UTC loses every cached prefix at that instant** (hit rate 0.96 → 0.06
  for five minutes; cause not verified). Seven runs were discarded for it, including the first 4P:5D run.
- Submission rules (InferenceX, read 2026-12-12): routing policy is free and conversation-aware routing is
  recommended, session headers are documented client options, but the pinned image must run as shipped. The
  image's gateway qualifies; the active-session proxy is a recipe-level script (as in the GLM runs).
- The nap queue stops a job at 120 minutes: 4P:5D (nine engines, 65 minutes to start) did not fit a 45-minute
  timed phase and is reported from its first 36 minutes.

## 19. Update 2026-12-13 (night): a capped batch with the queue in TTFT; P/D against two aggregated lines; the distance to VR200

One-hour runs on gsc (every published InferenceX run is 3,590 to 3,630 s). P/D: image `main-1f9d9f683c`, tree
`cdc6c546b8`, megakernel ports and decode-DRAM offload. Aggregated: image `muse-submission-dcc5fd2f60`, recipe
`muse-agg-agentx-alisachen` with the profile of the lane count replaced (`PROF=running,verify,interval`) and the
adaptive interval off. The aggregated target is `devjain-tp-best` (image `muse-submission-fd30f88e01`). Every run,
prediction and falsifier is in [MAIN_PORT.md](MAIN_PORT.md) (entries of 12-13); the tables with all job ids are at
the top of [PD_VS_AGGREGATED_GAP.md](PD_VS_AGGREGATED_GAP.md), and its sections 14 to 16 hold the device-log
comparison of the two engines and the explanation of the token mix.

### 19.1 Three TPU lines

tok/s per chip at p90 interactivity; mean TTFT in parentheses; values in italics are straight-line interpolations
between that line's measured points.

| p90 | `devjain-tp-best` (TTFT p90 5 to 10 s) | P/D best line | Aggregated with a capped batch, 32 lanes | Best |
|---|---|---|---|---|
| 113 | 41,528 | 29,901 | | `devjain-tp-best` |
| 130 to 131 | *39,690* | 34,004 at 131.0 (4.0 s) | 42,140 at 129.9 (7.9 s) | aggregated, capped |
| 156 to 167 | *36,790 to 35,620* | 32,990 at 156.3 (5.6 s) | 39,511 at 167.0 (13.3 s) | aggregated, capped |
| 200 to 216 | *32,000 to 30,300* | 28,951 at 200.0 (7.1 s); 28,775 at 210.9, mean of two (8.9 s) | 33,225 at 215.5 (23.3 s) | aggregated, capped |
| 234 to 250 | *28,030 to 25,840* | 26,558 at 236.4 (4.7 s); 26,672 at 237.6 (3.3 s) | 33,133 at 233.4, mean of two (24 s); 32,222 at 250.0 (24.9 s) | aggregated, capped |
| 271 to 283 | *23,970 to 22,920* | 25,438 at 270.6 (4.6 s) | 30,955 at 283.1 (27.6 s) | aggregated, capped |
| 298 to 313 | *21,660 to 20,400* | 24,766 at 301.0, mean of three (5.9 s) | 28,538 at 313.0 (33.7 s) | aggregated, capped |
| 327 | *19,200* | 22,031 (8.4 s) | *27,870* | aggregated, capped |
| 389 to 412 | *16,200 to 15,340* (line to the public 8-lane point) | 18,733 at 400.5 (8.4 s); 18,649 at 411.9 (7.0 s) | 25,020 at 388.5 (44.0 s) | aggregated, capped |
| 488 | *10,790* (public points) | no point | 21,263 at 488.1 (54.2 s) | aggregated, capped |
| 575 | no published TPU point (6,888 at 534.8 is the last) | no point | 14,565 at 575.4 (70.7 s) | aggregated, capped |

- **The aggregated engine with a capped batch is the best TPU configuration at every p90 from 130 up**: 6% to 97%
  over `devjain-tp-best` and the public aggregated points, 14% to 24% over P/D.
- **Below p90 240 it leads at a TTFT like P/D's** (mean 8 and 13 s at p90 130 and 167). P/D is 15% to 21% behind
  there. The straight line between the `devjain-tp-best` points at p90 113 and 222, against which I had measured
  "10% to 14% behind", understated the aggregated engine by 6% to 11%.
- **Above p90 270 its lead at 32 lanes is bought with the queue** (mean TTFT 28 to 71 s). With 16 lanes and the same
  caps its TTFT is 4 to 11 s and it is level with P/D: 26,036 at 285.6 (+3% against the P/D line), 22,670 at 315.6
  (-3%), 20,139 at 359.3 (-2%).
- **Against `devjain-tp-best` P/D is 6% to 17% ahead from p90 271 to 327** and about 19% over the public aggregated
  points at 400; that is a line with the capped-batch setting against one without it.

### 19.2 What moved the lines

| Lever | Where | Measured |
|---|---|---|
| A capped decode batch, the queue taken in TTFT | P/D decode cap, 1P:1D at 48 lanes | cap 16: 34,004 at p90 131.0; cap 12: 32,990 at 156.3 (+19% p90 for -3% throughput); cap 8: 28,410 at 194.8; cap 6: 25,117 at 222.9 |
| The same on the aggregated engine | `running` 12 at intervals 64 and 128; 8, 7, 6, 5 at interval 256; 4 and 3 at interval 512; 1, all at 32 lanes | 42,140 at 129.9; 39,511 at 167.0; 33,133 at 233.4; 32,222 at 250.0; 30,955 at 283.1; 28,538 at 313.0; 25,020 at 388.5; 21,263 at 488.1; 14,565 at 575.4. Against `devjain-tp-best` and the public points: +6%, +11%, +18%, +25%, +35%, +40%, +54%, +97% |
| A longer decode interval at small caps (aggregated) | interval 512 against 256 at caps 4 and 3 | cap 4: 25,020 at 388.5 against 24,898 at 367.0 (mean of two); cap 3: 21,263 at 488.1 against 19,712 at 459.1 (mean of three): +6% p90, 0% to +8% throughput |
| Lane counts where requests are long | 32 lanes (172K to 182K tokens per request), 48 lanes (153K), against 126K to 145K from 56 lanes up | 1P:1D cap 8: 27.8K to 29.0K at p90 200 to 208 with 32 to 44 lanes against 26,388 at 187.4 with 52 lanes |
| One prefill in front of two capped decodes | P/D, 48 lanes, cap 4 | 24,766 at 301.0 (three runs within 1.3%) against 1P:1D cap 4: 23,743 at 287.2 (32 lanes), 20,313 at 254.3 (48 lanes); prefill 57.5% busy against 36% |
| 8-token verify at caps 2 and 3 (P/D), 4 and below (aggregated) | both engines | P/D cap 3: 22,031 at 327.3 against 21,659 at 297.4 with 4-token; cap 2: 18.7K at 400 against 17,081 at 330.4. Worse from cap 4 (P/D) and from cap 5 (aggregated) |
| A one-hour phase for large layouts | 4P:6D, 224 lanes, cap 8 | 28,569 and 28,981 at 210.6 and 211.2 with 143K to 144K tokens per request against 27,795 at 211.3 with 128K in 1,800 s; the best P/D point from p90 205 to 236 |
| Decode wait fixes (engine, local branch `muse-main-decode-hostgap`) | P/D decode | +1.0% at equal p90, mean of eight best-line settings (range -1.9% to +2.1%); +2.0% throughput and +2.5% p90 at 52 lanes with cap 16 (two runs a side) |
| The aggregated profile's host-path settings on the P/D decode (recompiles frozen, guard filter, guard skip) | P/D decode at caps 1 to 3 | p90 +2.9% at cap 1, +1.3% at cap 2, -0.3% at cap 3; about 0.2 ms of an 8.4 ms step |

### 19.3 What did not move them (closed, with the run that closed it)

- **1P:1D lane count at a fixed cap**: flat from 32 to 48 lanes at caps 6, 8 and 10 (more, shorter requests).
- **Caps 5, 6 and 8 at 1P:2D**: 48 lanes supply 1.87 to 2.03 requests per s whatever the cap, so above cap 4 the
  layout only loses p90 (25,438 at 270.6; 24,734 at 257.5; 26,672 at 237.6).
- **Prefill-heavy layouts** (2P:1D, 3P:2D, 4P:3D with caps 20 to 24): 20K to 28K at p90 84 to 99.
- **Large layouts below p90 200**: 5P:6D 32,183 at 150.9, 3P:4D 30,211 at 170.2, 5P:8D 28,354 at 197.7, 4P:6D with
  cap 10 27,620 at 185.6: within 3% of the 1P:1D line or under it.
- **Remaining stalls on a saturated decode**: the device is 92% busy; 2.6% is the two per-arrival waits (fixed),
  at most 2.2% is left.
- **"Let the prefill decode"**: at 48 lanes the lanes supply about 2.1 requests per s, so a hybrid pair is bounded
  near 40K tok/s per chip; the aggregated engine is that hybrid already and reaches 42K at p90 130.
- **On the aggregated engine**: interval 128 at caps 4 and 3 and interval 64 at cap 8 (dominated), cap 2 (worse
  than cap 3 on both axes), 8-token verify at caps 5 and 6.
- **nap phases of 1,800 s** for large layouts: tokens per request drift within a run (108K to 116K in the first ten
  minutes, 135K to 190K later), so they under-read against one-hour runs.

### 19.4 Why, layer by layer

| Layer | P/D | Aggregated |
|---|---|---|
| Benchmark supply | A pair of engines needs 48 to 52 lanes to fill its decode, where requests carry 141K to 153K tokens; at 32 lanes (175K) it is lane-starved (1.26 requests per s for 8 chips) | 4 chips are saturated by 22 to 32 lanes, where requests are longest (156K to 174K). The benchmark hands out sessions in a fixed order and a few giant sessions (200K to 760K tokens per request) are in every run: 22% of the requests at 32 lanes, 13% at 48 (gap document, section 16). Every vendor's small deployments get the long requests (public data: 141K to 180K at 20 to 32 lanes, 121K to 139K at 56 to 76) |
| Routing | Not a limit at 1P:1D and 1P:2D (one prefill; sticky least-loaded decode placement) | none |
| Scheduling | Decode cap sets the median speed; a queue of 2 to 5 requests waits with its KV already transferred | `running` gates admission to prefill, so once it is 6 or less it sets the request rate (0.76 per s at cap 8, 0.72 at 6, 0.57 at 4, 0.50 at 3); the decode interval sets how often a prefill batch interrupts decoding |
| Prefill | Dedicated engine 36% to 58% busy at the best points; 61.5 us of device time per new token | shares the device (94% to 96% busy overall); 63.0 us per new token |
| Decode | 87% to 95% busy; 3.6 chip-seconds per request at p90 298; step cycle 7.1 / 7.6 / 8.4 / 9.3 ms with 1 / 2 / 3 / 4 requests | 4.2 chip-seconds per request at p90 283 (fewer requests share a step, and a prefill batch of 0.4 s interrupts every 1.9 s); step cycle 5.4 / 6.5 / 8.4 / 9.9 ms |
| Kernel | verify forward is 73% to 82% of decode device time | same |

Two runs side by side (gap document, section 15): aggregated cap 6 at 32 lanes, 30,955 at p90 283, spends 5.59
chip-seconds per request (prefill 1.12, decode 4.22, idle 0.25); P/D 1P:2D cap 4 at 48 lanes, 25,061 at p90 298,
spends 6.15 (prefill 1.18, decode 3.58, idle 1.38). The 23.5% between them is that 10% in chip time, all of it
idle chips, and 12% more tokens per request at 32 lanes.

### 19.5 Does the P/D run benefit from disaggregation?

- **Its decode does**: nothing interrupts it and more requests share each step, so it spends 15% less device time
  per request than the aggregated engine at the same interactivity. Its TTFT is the lowest of the three lines (3
  to 9 s mean everywhere).
- **The deployment as a whole does not, on this benchmark.** The prefill engine has work for 36% to 58% of the
  hour, because one prefill engine can serve about 3.5 requests per s and the decodes behind it complete 1 to 2;
  more decodes need lane counts where requests are shorter. The aggregated engine turns the same idle time into
  decoding.
- Net: below p90 240 the aggregated engine is 15% to 21% ahead at a similar TTFT; from p90 270 to 360 the two are
  level at a similar TTFT (within 3%); with TTFT free the aggregated engine is 14% to 24% ahead and reaches p90 575
  where P/D stops at 414.

### 19.6 Per dollar against the GPUs

InferenceX API pulled 2026-12-13 18:00 UTC (`data-inferencex-muse-2026-12-13.json`, unchanged since the morning);
million tokens per dollar at $1.03 (TPU7x), $2.31 (GB300), $3.61 (VR200) per accelerator-hour;
`repro/perdollar.py`. TPU columns are the three lines of 19.1 at the GPU point's p90.

| GPU point (P:D GPUs, lanes) | M tok/$ | `devjain-tp-best` | P/D | Aggregated, capped | Best TPU against the GPU | Before today |
|---|---|---|---|---|---|---|
| VR200 dynamo-trt, p90 124.8 (16:16, 1,024) | 184.0 | 140.6 | 118.8 | 147.3 | **0.80x** | 0.76x |
| VR200, 142.9 (12:16, 768) | 161.1 | 133.7 | 117.2 | 144.1 | **0.89x** | 0.83x |
| VR200, 291.5 (16:32, 800) | 109.8 | 77.6 | 87.9 | 105.8 | **0.96x** | 0.71x |
| VR200, 531.9 (8:32, 350) | 61.1 | 25.2 (public points) | | 62.6 | **1.02x** | 0.41x |
| GB300 dynamo-trt, 125.9 (8:12, 244) | 113.1 | 140.2 | 118.8 | 147.3 | **1.30x** | 1.24x |
| GB300, 178.9 (8:16, 240) | 98.2 | 119.9 | 106.3 | 132.7 | **1.35x** | 1.22x |
| GB300, 246.9 (8:24, 244) | 79.9 | 91.7 | 92.0 | 113.2 | **1.42x** | 1.15x |
| GB300, 347.2 (4:16, 100) | 53.0 | 62.0 (public points) | 73.9 | 94.2 | **1.78x** | 1.17x |
| GB300, 465.1 (4:16, 58) | 36.9 | 42.9 (public points) | | 77.3 | **2.09x** | 1.16x |

The GPU deployments run with a mean TTFT of 1.5 to 2.6 s. The capped aggregated points carry 8 to 13 s below p90
170 and 23 to 71 s above p90 215; that difference is not on the chart and has to travel with these ratios.

### 19.7 What is left, in order

To reach VR200 per dollar:

| Range | Where TPU stands | What would close it | Status |
|---|---|---|---|
| p90 215 to 575 | 0.85x to 1.06x with the capped aggregated profiles (0.41x to 0.78x on `devjain-tp-best` and the public points) | adopt the profiles: a table entry per setting in the submission image's `agentx.py` (32 lanes; running 12 to 5 with 4-token verify at interval 256; 4 and 3 with 8-token verify at interval 512), and a decision on how much TTFT a submission may carry | measured; caps 8, 4 and 3 repeated; needs the image owner, since a submission runs the pinned image as shipped |
| p90 113 to 170 | 0.80x to 0.90x with cap 12 at intervals 64 and 128 (0.76x to 0.83x on `devjain-tp-best`), at a TTFT of 8 to 13 s | the remaining 10% to 20% is tok/s per chip at equal p90. The device is 95% busy with decode steps at 53% and prefill at 37% of the chip time: a 20% shorter verify forward is worth about 12%, the P/D prefill program inside the aggregated engine cannot be assumed faster (measured equal per token, 61.5 against 63.0 us) | single runs; kernel work not started |
| the same lines at a TTFT of 5 to 10 s above p90 270 | 16 lanes with caps 6, 4, 3: 26,036 at 285.6, 22,670 at 315.6, 20,139 at 359.3 (0.81x, 0.76x and 0.73x of VR200) and the P/D line (level with them) | either; they are the same height | measured once each |

For P/D itself:

| Lever | Expected | Status |
|---|---|---|
| Decode wait fixes | +1% across the line, +2% at high caps | measured; local branch, patch in `repro/decode-hostgap.on-cdc6c546b8.patch`; not upstream |
| The aggregated profile's host-path settings on the decode | +3% p90 at cap 1, nothing from cap 3 | measured; settings only |
| The rest of the 1.7 ms that separates the two engines' step at one request (7.1 against 5.4 ms): the decode's per-step queue pass and HiCache acknowledgement poll | p90 up to +15% at caps 1 and 2, nothing at cap 4 and above (device-bound) | code, not started; would not change the ranking against the aggregated engine |
| A third decode behind one prefill, and more lanes behind it (user's suggestion) | 1P:3D at 60 lanes running; 72 lanes lost to the midnight cutoff; 72, 84, 96 and 120 lanes to run after 00:00 UTC | in progress |
| Anything else that fills the prefill's idle chips | none found | closed |

### 19.8 Caveats

- Most points are single runs. Repeated: aggregated caps 8 (two), 4 (two), 3 (three) at interval 256; P/D 1P:2D
  cap 4 (three), 4P:6D cap 8 (two). All repeats within 1.8%. Interpolated values are marked.
- The aggregated runs use image `muse-submission-dcc5fd2f60`, `devjain-tp-best` uses `muse-submission-fd30f88e01`;
  my rerun of the `devjain-tp-best` profiles on the former is 3% to 4% above its points in throughput and in p90
  (26,331 at 260.2 with 16 lanes, 30,624 at 230.7 with 22 lanes), so a few percent of the capped line's lead may be
  the image.
- TTFT is not on the InferenceX chart. Every number above has its TTFT next to it for that reason. The rules I
  have on file set no TTFT limit and the aggregated profile table already caps running requests at low lane
  counts, but a reviewer judges settings by whether they are production-useful; a mean TTFT of 24 to 71 s may not
  pass that test.
- At 16:40 UTC a cluster-side eviction restarted six of my runs; their results are from the second attempt.
- Five of my statements were corrected during the day and are kept in the log: the aggregated reference (09:36),
  the per-GPU field (09:53), "the P/D prefill recomputes the previous output" (13:43), "P/D is ahead above p90
  270" (19:55), and with the last runs "P/D is 10% to 14% behind below p90 215" (22:53: it is 15% to 21%).

## Update 2026-12-25: gap to VR200 and to aggregated with the latest points, and what can close it

> **Superseded on 2026-12-27 by [PERF_GAP_REPORT.md](PERF_GAP_REPORT.md).** The VR200 curve used here (2026-12-08) has since been replaced by one that is 9% to 27%
> higher (2026-12-19), so the per-dollar gaps below are too small.

This replaces the numbers of section 9. No new runs. TPU points are measured (SP+EP prefill); the VR200 value is **interpolated** along its published curve
of 2026-12-08 (dash sheet `musespark-vr200-dec08-curve`). Prices per chip-hour: TPU7x $1.03, VR200 $3.61.

| p90 interactivity | TPU7x P/D, tok/s per chip | VR200 per GPU (interpolated) | TPU / VR200 per chip | M tokens per $: TPU / VR200 | TPU per $ vs VR200 | TPU tok/s per chip needed to match per $ |
|---|---|---|---|---|---|---|
| 139.3 | 39,184 (`j-fc71c2a2-4221-47f7-b110`) | 166,123 | 24% | 137 / 166 | -17% | 47,398 |
| 214.1 | 34,071 (`j-4770e570-8072-463c-9dac`) | 136,908 | 25% | 119 / 137 | -13% | 39,062 |
| 422.3 | 24,038 (`j-88286878-250a-4f97-a919`) | 83,541 | 29% | 84 / 83 | +1% | 23,836 |
| 567.9 | 14,930 (`j-448607f7-235c-43ab-8d63`) | 57,890 | 26% | 52 / 58 | -10% | 16,517 |

**Reading.** Per chip, TPU7x P/D is at about a quarter of VR200 everywhere on the curve; tuning will not close a factor of four. Per dollar it is level near
p90 422 and behind elsewhere, most at the high-throughput end. **Matching VR200 per dollar is the realistic target.**

**Against aggregated on TPU7x:** at p90 139.3 the aggregated line reads about 41,474 (interpolated between 42,140 at 129.9 and 39,511 at 167.0), so P/D is
-6%. That line uses 4-chip engines; at equal size (8 chips) P/D was ahead (`PD_VS_AGGREGATED_GAP.md`, section 25).

**What can close it, in order** (sizes are ceilings or single-pair signs, not promises):

1. **PP prefill pipeline.** Its kernel needs 28.5 us per token and stage against 45.6 us per token for SP+EP, but a stage was in a forward only 49.5% of the
   time against 83.4%. Cutting the wait between stages is the largest open item (`PP_PREFILL_IMPROVEMENTS.md`, `MAIN_PORT.md` of 2026-12-25).
2. **Feed the decodes.** In the PP runs of 2026-12-25 the decode with a saved log ran under 5 of 16 rows. Faster prefill turns directly into throughput there.
3. **Fewer recomputed tokens.** The recall time estimate removed 4.5% of new tokens per request; +1.7% requests/s in one pair, not yet a proven gain.
4. **Kernels.** After the idle time is gone, the limit is device work per request (`ROOFLINE_PD_VS_AGG.md`), which only kernel work lowers.

**Not verified:** any of these sizes on SP+EP's best point; the VR200 values between its published points.
