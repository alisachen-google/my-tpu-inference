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

---

# Deeper pass (2026-12-12, later): where the copies come from, and what the recompute is

Method: the client's `profile_export.jsonl` (conversation id, turn, prompt tokens, cached tokens per request)
joined to the prefill's `Recompute diag` lines on exact prompt length plus time (1,396 of 1,396 joined at 56
lanes). Expected prefix of a returning turn = the previous turn's prompt length, floored to a page.
Correction to the first pass: its 50.6M "recomputed" was the whole log including the cold warm-up; the timed
phase has 30.3M uncached tokens at 56 lanes.

## A. Every point where the same KV is held twice

No code path removes a copy because another copy exists; every removal is LRU pressure on one tier.

| # | Point | Copies | Created by | Removed by | Measured |
|---|---|---|---|---|---|
| 1 | Stored push | prefill host + decode host | `_finish_push` keeps the prefill copy and ages it (pusher:292-299, radix_host_ops:393-416) | next prefill host eviction; any access re-stamps it | count only: 1,279 to 1,468 stored |
| 2 | Push in flight | prefill host (locked) + decode landing pages | pusher:383, receiver:235-258 | settle; up to 60 s if declined | section 3 |
| 3 | Tail push | (avoids a resend) | pusher:332-344, receiver:192-209 | n/a | reused 61M to 83M against 40M to 43M landed |
| 4 | Held-prefix record is per decode (1P:2D) | decode A host + decode B host | `_held_by[node][peer]` (pusher:149, 317-324) | each decode's LRU | 71.0M landed on two decodes against about 42M |
| 5 | Recall | decode host copy stays + new prefill host copy | puller:431-442; the offerer only unpins (offerer:100-112) | decode LRU | 200 to 343 pulls, 46.5M to 72.2M tokens |
| 6 | Recall starts at the host-backed prefix | prefill device + a new prefill host backup | radix_host_ops:419-439, puller:301, 329-350; adoption radix_host_ops:273-323 (write-back only) | duplicate reclaim under host pressure | adopted 27.0M, 26.8M, 22.0M, 6.8M |
| 7 | Recalled pages already backed locally | transient | fetched, then freed at insert (radix_host_ops:319-320) | at once | no counter |
| 8 | Recalled prefix admitted | prefill device + prefill host + decode host | normal load-back | duplicate reclaim (write-back) or never (write_through) | none |
| 9 | Decode offers what the prefill holds | prefill (any tier) + decode host | an offer on every request with a decode match (hooks:258, offerer:46-73) | nothing | 82% of offers filtered |
| 10 | Decode serves its own request from its pool copy | decode host + decode device | decode matches its tree and loads back; the prefill sends only the rest (`decode.py`:1946-1958, `prefill.py`:571-582) | decode device eviction | none |
| 11 | Decode's working KV of a request | not a lasting duplicate (never inserted, freed at the end) | hooks:160-165 | request end | |
| 12 | `write_through` | prefill device + prefill host for every cached node, by design | backup at insert | with the node | unique prefill capacity about 12.3M, not 17.3M |

A possible cause of the `prefix_missing` declines (inference, unverified): the decode's own cache runs
write-back, so the load-back of row 10 leaves a device+host duplicate on the decode; the receiver's host eviction
reclaims such host copies first, the prefix is then no longer whole in the decode's host RAM, and the next tail
push is declined (receiver:204-208).

## B. What the uncached tokens are (timed phase, M tokens)

| Run | Uncached | Hit rate | First turn of a session | New tokens of returning turns | Lost prefix |
|---|---|---|---|---|---|
| `j-f0e0b8b0-5a21-42bb-ad5c` (no offload, 56) | 27.52 | 96.58% | 8.71 (32%) | 16.43 (60%) | 2.38 (8.6%) |
| `j-2ffae662-da21-488a-9213` (offload, 56) | 30.26 | 96.76% | 9.33 (31%) | 18.60 (61%) | 2.33 (7.7%) |
| `j-57a85220-c71f-4460-8750` (64) | 30.82 | 96.42% | 9.55 (31%) | 18.27 (59%) | 3.00 (9.7%) |
| `j-bbf86929-8847-4de3-a47c` (64) | 32.16 | 96.32% | 9.53 (30%) | 18.64 (58%) | 4.00 (12.4%) |
| `j-04b2a7af-0e00-4ff1-875f` (64, write_through) | 34.37 | 96.15% | 9.71 (28%) | 18.70 (54%) | 5.96 (17.3%) |
| `j-8d725464-825c-4b44-869a` (1P:2D, 72) | 41.27 | 95.13% | 11.03 (27%) | 19.63 (48%) | 10.61 (25.7%) |

92% of the zero-prefix tokens are session starts (229 first turns, 48 second turns after a 600-token first turn,
8 returning sessions that lost everything). The offload and no-offload runs lose the same amount at 56 lanes
(2.33M against 2.38M; two identical 64-lane runs differ by 1.0M, so this is inside noise).

What the lost prefix is made of (M tokens):

| Run | Full KV gone, idle 30 s or more | Full KV present but not used | Gone within 30 s (prompt diverged) | Under 4,096 per turn |
|---|---|---|---|---|
| `j-f0e0b8b0-5a21-42bb-ad5c` (no offload) | 1.97 | 0.00 | 0.33 | 0.07 |
| `j-2ffae662-da21-488a-9213` | 1.58 | 0.33 | 0.33 | 0.09 |
| `j-57a85220-c71f-4460-8750` | 2.42 | 0.19 | 0.28 | 0.11 |
| `j-bbf86929-8847-4de3-a47c` | 3.42 | 0.21 | 0.28 | 0.10 |
| `j-04b2a7af-0e00-4ff1-875f` | 4.81 | 0.22 | 0.74 | 0.19 |
| `j-8d725464-825c-4b44-869a` | 9.81 | 0.26 | 0.29 | 0.16 |

- "Full KV gone" is an eviction, concentrated in sessions idle 120 s or more. Each one is, by definition, a
  prefix the offload did not bring back: an offload miss on top of an eviction. Which kind of miss (never
  pushed, declined, evicted by the decode, offered but not pulled) cannot be settled per session: there are no
  per-push, per-offer or per-recall lines.
- "Present but not used" exists only with the offload (0.2M to 0.33M): the full KV was there (possibly just
  recalled) but its window slice was not usable. Example: `full_kv_hit=285440`, host loaded 81,152; 204K
  recomputed.
- Host promised but not loaded: at most one request per run.
- Aggregate bounds: 25 to 112 offers per run end with no outcome counter under write-back (silent exits in the
  puller: window does not fit puller:296, ranks disagree :352, send failed :386, request gone :461); the decode
  evicts at least 29M of the 42M tokens it lands per hour; 109 to 124 pushes declined per run.

What an ideal offload could remove:

| Run | Removable | Share of uncached | Hit rate ceiling |
|---|---|---|---|
| `j-2ffae662-da21-488a-9213` (56) | 1.9M | 6.3% | 96.76% to 96.97% |
| `j-57a85220-c71f-4460-8750` (64) | 2.6M | 8.5% | 96.42% to 96.72% |
| `j-bbf86929-8847-4de3-a47c` (64) | 3.6M | 11.3% | 96.32% to 96.74% |
| `j-04b2a7af-0e00-4ff1-875f` (64, write_through) | 5.0M | 14.6% | 96.15% to 96.71% |
| `j-8d725464-825c-4b44-869a` (1P:2D, 72) | 10.1M | 24.4% | 95.13% to 96.32% |

The headroom is where the prefill is short of cache: 1P:2D and `write_through`. At 1P:1D write-back it is small.

## Side finding: the offload may be creating most of its own recalls

Recall volume (33M to 63M tokens an hour) is far larger than the loss it could prevent (the no-offload run loses
2.4M in total). Inference: `mark_next_victim` ages the pushed path in the DEVICE LRU lists as well as the host
ones (radix_host_ops:409), and under constant pressure the pusher works from the coldest leaf toward warm ones
(pusher:466-477), so pushed prefixes are evicted from the prefill sooner than they would have been and are then
recalled. To test: mark only the host lists; count recalls of prefixes pushed in the last N minutes.

## Logging needed to settle it (being added behind `SGLANG_DRAM_OFFLOAD_VERIFY_LOG`)

Session id on the prefill's recompute line; one line per push; one line per offer and recall with an outcome for
every exit including the silent ones; decode evictions of landed prefixes in tokens with the reason; prefill host
and device evictions in tokens with "held by a decode" and "victim-marked" flags; 30 s gauges (tokens also held
by a decode, duplicates per role, decode pool occupancy); lifetime of the prefill copy after a stored push.

## Code and PRs (2026-12-12)

Local branch `muse-main-offload-fixes` (on `muse-main-best-offload`; unit tests 270 passed): verification log,
retire a declined push at once, whole push in the same step after `prefix_missing`, recall only what the prefill
lacks, host-only victim marking + counter of recalls of recent pushes, decode accepts a tail push on a prefix it
holds on its device. Reading the code confirmed two mechanisms (effect sizes unmeasured): the victim mark ages
device-resident nodes of the pushed path too (one `last_access_time` orders both tiers), and the decode's own
duplicate reclaim breaks "prefix whole in host", which declines the next tail push.

Draft PRs on upstream main (each unit-tested, no serving run yet):
- sgl-project/sglang-torchtpu#2855: retire a declined tail push at once (no switch).
- sgl-project/sglang-torchtpu#2856: verification log (`SGLANG_DRAM_OFFLOAD_VERIFY_LOG`, diagnostic, off by default).

Architecture note (owner's question, 2026-12-12): if decode DRAM is an extension of the prefill's host tier,
whole prefixes should not be pushed. One index on the prefill with a location per node (device, prefill host,
decode RAM); the decode is a page store without decisions; only nodes leaving the prefill host tier are pushed
(leaf-first, so a prefix moves only when it is cold itself); the prefill owns eviction in the decode's pool;
recall fetches exactly the remote nodes; push-ahead window with stored-first eviction so eviction never waits
on the network. Cost: the decode can no longer serve its own request from its pool copy (unmeasured today).

> **Correction (2026-12-13, later).** The two sections below ("First hardware runs ..." and "Controls without the
> verification log") contain wrong conclusions. All six logged runs crossed 00:00:00 UTC in their timed phase, and
> at that instant every session's cached prefix stopped matching (hit rate per five minutes 0.96 → 0.06 → 0.64 →
> 0.96; nothing evicted). The "verification log costs 14% to 20%", the errors and the hit rates of 0.89 to 0.93
> are that event; before midnight the log has no measurable cost. The corrected analysis, with the KV movement
> budget and the cause of each regression, is in [OFFLOAD_FIX_POSTMORTEM.md](OFFLOAD_FIX_POSTMORTEM.md).

## First hardware runs of the fixes with the verification log (2026-12-13)

Tree `muse-main-offload-fixes`, nap queue, 2,700 s, verification log ON in all six. Same-queue base without this
branch: 1P:2D 60 lanes 24,159 tok/s per chip, 2.118 req/s, hit rate 0.9423, 0 errors; 1P:1D 64 lanes 29,929,
1.836, 0.9387, 6 errors.

| Run | Variant | tok/s per chip | req/s | p90 interactivity | TTFT p90 (s) | Hit rate | Errors |
|---|---|---|---|---|---|---|---|
| `ub-of-a-old60` | old release behaviour | 20,760 | 1.814 | 181.9 | 18.8 | 0.9258 | 14 |
| `ub-of-b-rel60` | declined push released at once | 18,934 | 1.658 | 195.5 | 28.5 | 0.9225 | 15 |
| `ub-of-c-push60` | + whole push after `prefix_missing`, tail on a resident prefix | 21,033 | 1.821 | 178.5 | 19.8 | 0.9275 | 25 |
| `ub-of-d-all60` | + recall missing only, host-only victim mark | 14,348 | 1.234 | 209.6 | 70.6 | 0.8954 | 9 |
| `ub-of-a-old64` (1P:1D) | old release behaviour | 23,828 | 1.437 | 124.3 | 25.8 | 0.9177 | 40 |
| `ub-of-d-all64` (1P:1D) | all | 17,886 | 1.067 | 103.2 | 66.5 | 0.8900 | 32 |

**Every run on this branch is 14% to 20% below the base, including the "old behaviour" control.** Either the
verification log is not free (it watches every eviction) or the branch changes behaviour even with the old
release mode. Controls without the log are running (`ub-of2-base60`, `ub-of2-old60`, `ub-of2-c60`). Until they
are back, no fix on this branch counts as a gain, and draft PRs #2855 / #2856 carry that caveat.

What the verification log answers (question 3: is everything evicted from the prefill host tier offloaded?):

| Host tokens leaving the prefill | old | release at once | + whole push | all |
|---|---|---|---|---|
| lost in total | 48.5M | 50.9M | 56.2M | 44.2M |
| stored on a decode before leaving | 47.2M (97.3%) | 50.9M (100%) | 56.2M (100%) | 44.2M (100%) |
| never pushed | 1.29M (2.7%) | 0 | 0 | 0.02M |
| of the lost, victim-marked by a push | 43.0M (89%) | 50.9M (100%) | 55.0M (98%) | 43.2M (98%) |

Never-pushed reasons in the old run: window slice not in host 0.38M, in-flight cap 0.10M, path not in host
0.08M, not selected 0.01M (the rest unclassified). So:

- **Almost everything that leaves the prefill host tier is already on a decode** (97% before the fix, 100%
  after). The push side was not where prefixes were being lost; the falsifier of the plan fired.
- **The offload chooses what the prefill evicts.** 89% to 100% of the host tokens lost were victim-marked by a
  push: the prefill's host tier now turns over 44M to 56M tokens in 45 minutes because the push marks them.
- A stored push's prefill copy lives 134 to 187 s on average before it is evicted, and is re-accessed in 298
  (old) to 936 (whole push) cases first.
- Pushes: 1,292 started / 88 declined (old) → 2,416 / 627 (release at once: the freed slot retries the same
  tail and is declined again, 624 times) → 2,037 / 54 (with the whole push). **Releasing at once without the
  whole-push fallback multiplies declines by seven**: PR #2855 alone is incomplete.
- Recalls roughly double with the stall gone (70 pulls, 18.9M tokens → 165 to 225 pulls, 39M to 43M), and a
  quarter to a third of recalled tokens are still re-fetched device-resident KV (adopted 4.9M to 13.8M).
- "Recall missing only" + "host-only victim mark" (variant d) lowers the hit rate by three points (0.927 →
  0.895) and throughput by a third: dropped until understood (anchored pulls 81, resident tokens not pulled
  only 0.1M, so the switch barely acted; the host-only mark is the suspect).

Reading: the lever is not "push more". It is what the push does to the prefill's own host copy (the victim
mark) and whether a recall is worth its cost. Next: the controls; then a variant that pushes WITHOUT marking the
prefill's copy as the next victim.

## Controls without the verification log (2026-12-13)

1P:2D, 60 lanes, 2,700 s, same queue, log OFF:

| Run | Variant | tok/s per chip | req/s | p90 interactivity | TTFT mean / p90 (s) | Hit rate | Pushes started / declined | Tokens recalled | Errors |
|---|---|---|---|---|---|---|---|---|---|
| `ub-of2-base60` | main + offload (no fix branch) | 25,775 | 2.284 | 186.0 | 8.9 / 23.3 | 0.9438 | 1,478 / 78 | 34.7M | 0 |
| `ub-of2-old60` | fix branch, old release | 25,624 (-0.6%) | 2.236 (-2.1%) | 195.2 | 9.2 / 26.7 | 0.9446 | 1,461 / 81 | 33.1M | 0 |
| `ub-of2-c60` | release at once + whole push + tail on resident prefix | 23,558 (-8.6%) | 2.064 (-9.6%) | 179.3 | 11.0 / 35.3 | 0.9380 | 2,355 / 71 | 62.3M | 0 |

- **The verification log costs 14% to 20%** (same build and mode: 20,760 with the log, 25,624 without) and causes
  errors; it is for dedicated diagnostic runs only. The branch itself in the old mode equals main.
- **The fixes make serving worse (-9%)**: 60% more pushes, 80% more tokens recalled, hit rate -0.6 points. The
  pusher's stall was throttling a churn: each stored push marks the prefill's host copy as the next victim, the
  copy is evicted within two to three minutes, and the session has to recall it.
- Today's base (25,775) is 6.7% above yesterday's identical base (24,159): one pair at this layout cannot show less
  than about 7%. The -9% is just outside that, and agrees with the logged run of the same variant.
- Comments with these numbers were added to draft PRs #2855 and #2856.

Open question this raises: is the offload net positive at 1P:2D at all? Two runs without the offload
(`ub-of3-nooff60a`, `ub-of3-nooff60b`) are queued. Next code candidate: push without the victim mark (the decode
copy becomes a spare, the prefill's own LRU decides what leaves), and a push rate bound.
