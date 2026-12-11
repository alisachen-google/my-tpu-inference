# Muse Spark P/D on TPU7x: the prefill device's idle time

Date: 2026-12-11. Layout in every run below: one prefill engine (4 chips, TP8 megakernel, SP+EP) and one decode
engine (4 chips, TP8 megakernel, 4 verify tokens, cap 16), AgentX replay, 48 lanes, one timed hour, the same job
spec. Device time is read from the launch log of one device of the prefill engine (`0x0x0_TC0`), programs paired
in queue order (`repro/pfhour.py`, `repro/pfidle.py`).

## 1. The numbers

| Prefill engine, timed hour | Submission line `j-6a1f19f6-c6b7-4c4b-bb55` | Main tip, launch profile only `j-923fbc32-5605-4667-b963` | Main tip + all our commits + transfer cap `j-fa5d9d27-e867-4106-9ec7` |
|---|---|---|---|
| tok/s per chip (whole pair) | 30,342 | 4,856 | 12,626 |
| device in prefill forwards | 48.1% | 89.4% | 73.7% |
| device idle | **50.2%** | 9.6% | 25.1% |
| forwards / ms each / new tokens each | 5,853 / 296 / 4,664 | 7,204 / 439 / 7,956 | 6,420 / 407 / 7,297 |
| new tokens computed in the hour | 27.3M | 57.3M | 46.8M |
| new tokens per completed request | about 4,700 | about 47,000 | about 17,800 |
| prefix hit rate (batch lines) | 0.969 | 0.580 | 0.868 |
| hits loaded back from host | 31.6% | 36% | 35% |
| queue, mean requests / empty | 0.88 / 76% of batches | 27.8 / 6% | 7.4 / 23% |

Two different problems share the name "prefill idle":

- On the **submission line** the prefill device is idle half the hour. It has spare compute and is held back by
  the decode engine and by its own cache management.
- On **main** the prefill device is not idle. It is saturated recomputing tokens whose KV it had and could not
  use. Idle only reappears (25%) once our cache commits restore part of the hit rate.

## 2. Submission line: where the idle half goes

Scheduler thread of rank 0 over the hour (60 s stage totals):

| Stage | Share of the hour | What it is |
|---|---|---|
| `get_next_batch_to_run` | 41.8% | forming the next batch |
| of which eviction | 25.1% | 23.3% waiting for device-to-host backup copies; 438 s of that is the KV free fence waiting for the running forward |
| of which load-back from host | 14.8% | 282 ms a call on 32% of batches |
| `process_batch_result` | 27.7% | waiting for the forward |
| `process_queue` | 11.6% | polling transfers to the decode |
| idle | 6.9% | nothing to do |
| `recv_requests`, `run_batch`, `sanity_check_cache`, other | 12.2% | |

Estimate (the stage totals are 60 s sums, not aligned with the device gaps one by one): of the 50.2% idle,
about 28 points are cache management with a request waiting (backup waits outside a running forward about 13,
load-back about 15) and about 22 points have no batch to form.

Why there is no batch to form: the decode engine is the limit. It is 91.9% busy and at its cap of 16 requests
for 44% of the hour, and the work per request splits about 35:65 between prefill and decode, so with one engine
each the prefill cannot be more than about 54% busy (`ROOFLINE_PD_VS_AGG.md`).

## 3. Main: where the idle goes, and why it is the wrong question there

Main tip with the launch profile only (9.6% idle, 341 s):

| Gap length | Count | Share of the hour |
|---|---|---|
| under 20 ms | 3,897 | 0.4% |
| 20 to 100 ms (between batches, about 52 ms each) | 2,036 | 3.0% |
| 100 to 500 ms | 219 | 1.2% |
| 0.5 to 2 s | 103 | 2.9% |
| 2 to 10 s | 9 | 0.7% |

Of the gaps of 100 ms or more, 3.7% of the hour is followed by a batch line with an empty queue and 0.6% by one
with requests queued. Main has no scheduler stage log, so this attribution is from device gaps and the batch
line after each gap, not from scheduler timers.

Main with all our commits (25.1% idle, 890 s): gaps of 0.5 to 2 s 10.7%, 100 to 500 ms 4.8%, 2 to 10 s 4.2%,
20 to 100 ms 2.8%. Of the gaps of 100 ms or more: 11.0% of the hour before a batch with an empty queue, 5.7%
before a batch that loads from host, 2.9% with requests queued.

The prefill on main is slow because of what it computes, not because it waits:

| Recomputed tokens, main + all our commits, requests with 4,096 or more uncached tokens (1,345 requests, 46.7M tokens) | Tokens | Share |
|---|---|---|
| full KV was matched further than the usable prefix: the sliding-window slice at the boundary was missing | 30.1M | 65% |
| past the end of any matched full KV (new tokens, or full KV gone) | 16.6M | 35% |
| of which requests with no full-KV match at all (117 requests) | 3.6M | 8% |

Not measured on main with the profile only: the `Recompute diag` line that gives this split is one of our
commits. The same mechanism is assumed there, not shown.

## 4. Cache configuration: submission profile against main's profile (prefill engine)

Rendered from each tree's `agentic.py` with the runs' settings. Same in both: HiCache on, `write_back`, host
cache 72 GB, Raiden backend, `page_first_fused`, fp8 KV, 8,192-token chunks, `swa_full_tokens_ratio` 0.0625,
`mem_fraction_static` 0.95, chunk share minimum 1,024.

| Setting | Submission | Main | Effect |
|---|---|---|---|
| `SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE` | 16,384 | 131,072 | a mid-prompt cache node, with its window slice, every 16K tokens against every 131K: main has almost no boundary inside a prompt where a partial match can end |
| window share of the host cache | 0.30 (21.6 GB, 1.83M tokens) | by device bytes: 0.152 (10.9 GB, 0.93M tokens) | half the window slices fit on host |
| `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST` | 1 | no such code | which window slices leave first |
| session radix cache (`enable_session_radix_cache`, `session_id_header` X-Correlation-ID, `session_leaf_at_prompt_end`, `session_coverage_host_only`) | on | off (main has the arguments) | not established whether the session id reached the engines in either run (the router forwards bodies only) |
| `hicache_ratio` | 3.0 | 2.0 | none while `hicache_size` is set |
| `SGLANG_HICACHE_QUIET_SYNC_EVERY`, `SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC`, `SGLANG_TPU_RAIDEN_COALESCE_PAGES` | 50, 1, 1 | no such code on main's Muse path | host-side cost of the cache |
| `SGLANG_PREFILL_DECODE_INTERVAL_SKIP_IDLE`, `_ADAPTIVE` 6:8 | on | no such code | pacing |

The first row fits the 65% above: with a boundary only every 131K tokens, a request that shares most but not
all of a cached prompt finds the full KV and no window slice to end the match on.

## 5. Corrections

- I wrote that on main "the cache is not short of device memory" because the batch line shows the device pool
  22% used. That line's "token usage" is capacity minus free minus *evictable*: it counts KV locked by running
  requests and excludes cached KV. It says nothing about how full the pool is with cache. Withdrawn.
- An earlier table gave the submission prefill "running a forward 38.1%"; with programs paired in queue order
  it is 48.1%.

## 6. What is being run

| Run | Tree | Change on the prefill | Question |
|---|---|---|---|
| `j-ff234384-268b-440f-a16c` | main tip + all commits + cap | window share 0.30 | does the host window pool size carry the hit rate |
| `j-d8cd8a9f-4db0-4bfe-b5fa` | same | window share 0.30 + stride 16,384 | does the stride carry it |
| `j-6ad0243c-f1c3-41bd-ba07` | same | the above + the four session-cache arguments | do sessions add to it (or fail to start: the header may not reach the engine) |

Prediction: the stride is the larger part; with it the hit rate reaches 0.95 or more and the prefill returns to
the submission picture (idle, decode-bound). Falsifier: hit rate under 0.90 with the stride at 16,384.

For the submission line's own idle half (section 2) the levers are unchanged: a faster or second decode engine
moves the 22 points of "no batch to form"; cheaper eviction and load-back move the 28 points of cache
management (the fence wait and the 282 ms load-backs), and they only pay once the decode can take more.
