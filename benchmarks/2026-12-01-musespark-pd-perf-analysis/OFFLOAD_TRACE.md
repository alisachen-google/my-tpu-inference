# KV offload to decode DRAM: duplication, coverage and transfer headroom (2026-12-12)

Read-only analysis of finished one-hour AgentX runs with the offload on (logs in the job buckets) and of the code
on `muse-main-best-offload`. Counters are cumulative lines `[dram-offload] push / recall / landing` on rank 0.
Short names: pusher = `prefill_dram_victim_pusher.py`, puller = `prefill_dram_prefix_puller.py`, receiver =
`decode_dram_victim_receiver.py`, all under `sglang_tpu/disaggregation/decode_dram_offload/`.

Facts that change how the logs read: `evict_host N / ms` is a call count, not tokens (no line gives the tokens
dropped from the prefill host tier); the decode's full-KV host pool is 13.2M tokens (54 GB per rank), the
prefill has 5.0M device tokens and a 12.3M-token host pool; page size 256 tokens.

## 1. Duplication

After a stored push the prefill keeps its host copy (it becomes the first eviction victim). After a recall the
decode keeps its copy. Pushes are mostly deduplicated already: a "tail push" leaves out the prefix the decode
holds.

| Run | Stored / started / declined | Tail pushes | Landed new / reused (M tok) | Already on the decode |
|---|---|---|---|---|
| `j-2ffae662-da21-488a-9213` (1P:1D, 56) | 1,415 / 1,528 / 109 | 687 | 42.2 / 72.3 | 63% |
| `j-57a85220-c71f-4460-8750` (64) | 1,429 / 1,544 / 115 | 664 | 42.2 / 68.2 | 62% |
| `j-bbf86929-8847-4de3-a47c` (64) | 1,393 / 1,508 / 113 | 626 | 43.2 / 61.2 | 59% |
| `j-04b2a7af-0e00-4ff1-875f` (64, write_through) | 1,279 / 1,407 / 124 | 656 | 40.3 / 82.8 | 67% |
| `j-8d725464-825c-4b44-869a` (1P:2D, 72) | 1,468 / 1,586 / 114 | 475 | 71.0 / 52.0 (both decodes) | 42% |

| Run | Offers considered / filtered as redundant | Pulls | Pulled (M tok) | Of which already on the prefill's device |
|---|---|---|---|---|
| `j-2ffae662-da21-488a-9213` | 317 / 1,485 (82%) | 234 | 60.5 | 27.0M (45%) |
| `j-57a85220-c71f-4460-8750` | 429 / 2,067 (83%) | 271 | 72.2 | 26.8M (37%) |
| `j-bbf86929-8847-4de3-a47c` | 392 / 1,847 (82%) | 259 | 70.3 | 22.0M (31%) |
| `j-8d725464-825c-4b44-869a` | 241 / 1,078 (82%) | 200 | 46.5 | 6.8M (15%) |

- Recall re-reads what the prefill has on device: the pull starts at the end of the contiguous host-backed
  prefix, so device-only nodes are fetched again (31% to 45% of pulled tokens).
- About 82% of the decode's offers are redundant: the prefill still holds at least that much.
- 1P:2D resends across decodes (the held-prefix record is per decode): 71M new tokens landed against about 42M.
- Estimate, speculative: 1M to 3M tokens held twice among active sessions (8% to 20% of the decode pool); copies
  for idle sessions cannot be sized.

## 2. What removing the duplication would buy

Little on hit rate: it frees 1M to 3M of 30.6M tokens of combined capacity, and only 7% of recompute is clearly
capacity loss (partial recompute of 32K tokens or more: 3.4M tokens, the same without the offload).
58% of recompute is zero-prefix requests (they scale with lanes and look like session starts), 16% deltas under
4,096 tokens, 26% partial with a median of 6.2K. Expected gain no more than about 0.1 points of hit rate.
Dropping the prefill's copy at the decode's acknowledgement would turn a return into a network recall (about 3 s
for 259K tokens at the best observed rate against about 0.3 s for a local host load) and risks a full recompute
when the decode evicts (at least 69% of what lands is evicted again). The cheap variant: drop the DECODE's copy
when a recall commits.

## 3. Is everything evicted from the prefill host stored on the decode?

Not shown, and probably not. The pusher is fully stalled for a fifth to a third of the push window.

| Run | Declined (all `prefix_missing`) | Samples with all 4 slots in flight | Fully stalled |
|---|---|---|---|
| `j-2ffae662-da21-488a-9213` | 109 (7.1% of started) | 72% | 1,088 s of 4,504 s (24%) |
| `j-57a85220-c71f-4460-8750` | 115 | 69% | 22% |
| `j-bbf86929-8847-4de3-a47c` | 113 | 69% | 22% |
| `j-04b2a7af-0e00-4ff1-875f` | 124 | 79% | 38% |
| `j-8d725464-825c-4b44-869a` | 114 | 73% | 22% |

Mechanism (code): `MAX_INFLIGHT = 4`. A tail push whose prefix the decode has meanwhile evicted is declined
(`prefix_missing`) before any read starts, but the prefill still waits for its source registrations to settle;
cancelling them is a no-op and they expire only at the transfer deadline (60 s by default). Four such pushes
block all pushing for 60 to 120 s, each holding a host lock on its whole path in a pool that is full. 16% to 19%
of tail pushes are declined this way. The decode never refused a push for room. The push trigger is late (under
65,536 free host tokens, 0.5% of the pool).

## 4. Idle transfer capacity

| Run | Landed tok/s, mean / best 30 s | Pulled tok/s, mean / best 30 s | Decode landings in flight |
|---|---|---|---|
| `j-2ffae662-da21-488a-9213` | 9.4K / 70.4K | 13.4K / 74.1K | none in 139 of 153 samples |
| `j-57a85220-c71f-4460-8750` | 8.7K / 48.1K | 14.9K / 78.7K | none in 138 of 155 |
| `j-bbf86929-8847-4de3-a47c` | 9.1K / 64.7K | 14.8K / 90.0K | none in 134 of 153 |

Transfers run at about a seventh of the rate the same runs reach in their best 30 seconds. A push occupies a
slot for about 9.4 s on average for about half a second of bytes. A recall holds its own request in the
bootstrap queue until the pull settles; it does not block the device or other requests.

## Improvements, ranked

1. Retire a declined push at once (implement the cancel, or skip the wait when the decode declined before
   reading). Removes the 22% to 38% stall: about 1.3 to 1.6 times the push throughput, no dead host locks.
2. Stop the `prefix_missing` declines at the source: the decode tells the prefill when it evicts a held prefix,
   or the push falls back to a whole push in the same exchange.
3. Pull only what the prefill lacks: start after device-resident nodes. About a third fewer recall bytes.
4. Drop or demote the decode's copy when a recall commits: 1M to 3M tokens of decode room back.
5. Push earlier (pressure threshold well above 65,536 tokens) and re-examine the victim marking.
6. Share the held-prefix record across decodes at 1P:2D.
7. Raise `MAX_INFLIGHT` and shorten the decode's cadence, after 1.
8. Per-transfer logging and a counter for host tokens evicted without being stored (questions 3 and 4 cannot be
   measured directly today).

Not verifiable from the logs: tokens truly dropped from the prefill host tier, per-transfer durations, true link
capacity, how long a stored push's prefill copy survives, which zero-prefix requests are returning sessions.
