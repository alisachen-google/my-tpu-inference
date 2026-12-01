# Muse Spark P/D on TPU7x: where the performance goes, and what closes the gap (2026-12-01)

Performance analysis of the Muse Spark P/D pairing on TPU7x (PP8 prefill on 4 chips, TP8 decode on 4 chips, SGLang
over Raiden, AgentX trace replay), against TPU aggregated serving and the VR200 curve. It continues
[../2026-11-24-musespark-pd-gpu-headroom/](../2026-11-24-musespark-pd-gpu-headroom/README.md).

The step-by-step record of every idea tried, including the wrong ones, is in [JOURNAL.md](JOURNAL.md).

**Status: working draft.** Sections 6 and 7 list runs that were in flight when this was written; their results are
not in the tables.

## 1. Summary

- **Landed:** a cap on the decode's running requests moves the right end of the P/D curve from p90 interactivity
  62.6 to 118.6 tok/s for 4.1% of throughput (concurrency 32, cap 8). It is one server argument.
- **The gap that remains** at equal interactivity (about 107 to 119 tok/s): P/D 17,928 tok/s per chip, TPU aggregated
  33,860 (1.9x), VR200 137,647 (7.7x).
- **Throughput is set by requests per second**, and both stages cap it: the decode at about 1.0 request per s (total
  output saturates near 1,000 to 1,100 tok/s whatever the batch), the prefill at about 1.3.
- **Decode:** a step costs about 7 ms plus 3.2 ms per running request. xprof at 6 and at 20 running requests: the
  megakernel is 87% of the step; at 6 requests MoE is 73% of it and attention 26%; from 6 to 20 requests MoE grows
  1.8x and attention 3.3x. Attention is the linear term and runs at about 20% of its KV-bandwidth bound.
- **Prefill:** at concurrency 48 it computes 75% more tokens than at concurrency 32 for the same number of requests,
  because cached prefixes are recomputed (203 recomputes of 32K tokens or more in an hour, against at most 75 new
  sessions). At concurrency 32 the hit rate is at the theoretical value. Session handling and window eviction were
  ruled out by experiment; the host pool of full KV (8.06M tokens) being smaller than the working set is under test.
- **Aggregated parity** needs 1.8 requests per s on the 8 chips: a decode step 1.7x faster at 12 running requests,
  and the prefill hit rate back at the theoretical value. **VR200 parity** needs about 7.3 requests per s, a factor
  of 6 on both stages, which configuration cannot deliver.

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
| about 107 to 119 | 17,928 | 33,860 (1.9x) | 137,647 (7.7x) |
| about 190 | no point (14,240 at 143) | 24,494 | 85,017 |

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
- The verify width (8 tokens) is not a lever: the simulated acceptance of 4.05 is the reference for 8-token verify,
  and changing one without the other changes the benchmark.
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

What it probably is: the prefill's device pool is only 23.5% used and 92% of the hits are read back from the host,
so the cache lives in the host pool of full KV alone, 8.06M tokens, against a working set near 7.2M tokens at
concurrency 48 (4.8M at 32). Under test: `j-d6a71b96-588d-4c8c-9cd1` (76 GB of host cache per rank) and
`j-46cb0aff-1867-4899-b29a` (window share 30%), both with a full-KV host pool of about 10.2M tokens. Why the device
pool stays three quarters empty is not known.

### 5.3 What the prefill has to reach

| | Now at concurrency 48 | At the theoretical hit rate |
|---|---|---|
| New tokens per request | about 7,700 | about 4,000 |
| Ceiling at 10,500 tok/s of compute | 1.3 requests per s | about 2.6 requests per s |

The second column counts compute only; reading hits back from host memory and sending the KV to the decode are not
timed per request. Restoring the hit rate is therefore enough, on compute, for aggregated parity (1.8 requests per
s), and it costs no kernel work.

## 6. Levers, in order

| Lever | Stage | Expected effect | State |
|---|---|---|---|
| Decode running cap 8 to 12 | decode | interactivity +42% to +112% at 0% to 7% of throughput | **Landed** (section 2.1) |
| Serve at the concurrency the pairing can hold (32 for 8 chips) | both | every metric | Measured |
| A larger host pool of full KV on the prefill | prefill | hit rate 95% to about 97% at concurrency 48, prefill load down by up to 40%, TTFT | In flight: `j-d6a71b96-588d-4c8c-9cd1`, `j-46cb0aff-1867-4899-b29a` (section 5.2). Session id delivery and window eviction order were tested and do not help |
| Decode on the submission branch's megakernel | decode | unknown | **Blocked**: that branch's PP8 prefill stalls at warm-up in three configurations; its decode attention is a port of the old one, its experts have an opt-in 16% (JOURNAL entries 6c and 13) |
| Megakernel attention at large batch | decode | 17.2 ms of a 56 ms step at 20 requests, 20% of its bound; halving it and the MoE gives the 1.7x that aggregated parity needs | Traces done; compare with the v2 megakernel, then kernel work |
| Prefill compute rate | prefill | needed only past about 2.6 requests per s | Megakernel prefill shows no gain yet |

## 7. Open

- Step time against batch on the submission branch (blocked, see section 6).
- Why the prefill's device pool is only a quarter used.
- Per-request split of the 3.3 s of "prefill compute and send" into compute, host read-back and transfer.
- The actual hit rate of the aggregated engine (its log has no batch lines).
- A like-for-like run on both clusters.
- VR200 parity is out of reach of configuration: it needs about 6x on both stages, and concurrency 48 allows at
  most about 3.6 requests per s.

## 8. Files

| File | What |
|---|---|
| [xplane.py](xplane.py), [xtl.py](xtl.py) | Stand-alone readers of `.xplane.pb` traces: per-event totals and a timeline |
| [steptime.py](steptime.py) | Decode step time per running-request count from `Decode batch` log lines |
| [miss.py](miss.py) | Prefill hit rate, large recomputes and host share from `Prefill batch` log lines |
| [local-profile-hooks.diff](local-profile-hooks.diff) | Local changes to the write-back tree (base `be53364f9d`): running cap, config overrides, profile capture hooks |

Dashboards: `d-026c5a6c-5efd-439d-86ef` (TPU P/D arms), `d-c48f8e92-e88b-460e-9b93` (against VR200 and GB300). Jobs on
gsc were run as described in [../../skills/cdk-gsc/SKILL.md](../../skills/cdk-gsc/SKILL.md).
