# Muse Spark AgentX on TPU7x: roofline of disaggregated (P/D) against aggregated serving

Date: 2026-12-11. Question: with no idle device and the same kernels on both sides, which layout serves the
AgentX workload faster per chip, and what does the KV transfer cost at the speed we measure today?

This is arithmetic on two measured hours, not a new run:

| | P/D | Aggregated |
|---|---|---|
| Job | `j-6a1f19f6-c6b7-4c4b-bb55` | `j-34ab7828-8c77-454d-aa22` |
| Layout | 1 prefill + 1 decode engine, 8 chips, 48 lanes | 1 engine, 4 chips, 32 lanes |
| tok/s per chip | 30,342 | 43,399 |
| Requests per second per chip | 0.202 | 0.264 |

The step-by-step device accounting behind every number below is in `LESSONS.md` section M.

## 1. The workload, per request

| Quantity | P/D hour | Aggregated hour |
|---|---|---|
| Prompt tokens (mean) | 149,381 | 163,606 |
| Prefix served from cache | 96.90% | 97.29% |
| New tokens the prefill computes | about 4,700 | about 4,450 |
| Output tokens (mean) | 1,028 | 1,007 |
| Turn time per lane (lanes / request rate) | 29.7 s | 30.3 s |

AgentX is a long cached conversation with a short new suffix and about 1,000 generated tokens. Per request the
decode is about two thirds of the device work and the prefill about one third.

## 2. Device work per request with today's kernels

| Chip-seconds per completed request | P/D | Aggregated |
|---|---|---|
| Prefill forwards | 1.19 to 1.23 | 1.11 |
| Decode step forwards | 2.18 to 2.28 | 2.27 to 2.50 |
| Small programs | 0.14 | 0.23 |
| **Busy total** | **3.51** | **3.61** |
| Idle | 1.45 | 0.18 |
| Total | 4.96 | 3.79 |

- Prefill rate is the same in both layouts: 15,777 against 16,053 new tokens per forward-second on 4 chips.
- Decode step time against running requests, from the two hours: 13.2 ms at 7.8 running and 19.2 ms at 11.9
  running, so about 1.8 ms fixed plus 1.46 ms per request. Cost per request-step is 1.69 ms at 8 running, 1.61
  at 12, 1.57 at 16. The step is nearly linear in batch: a fuller decode batch buys only 5% to 7%.
- So the two layouts do the same work per request to within 3%. With the same kernels there is no compute
  advantage on either side; the whole measured gap (31%) is idle chips.

## 3. Roofline with no idle device

**Aggregated.** Every chip does both kinds of work, so any mix fills the chips.
0.264 measured at 95.3% busy gives 0.264 / 0.953 = **0.277 requests per second per chip**, about 45.5K tok/s
per chip.

**P/D.** The work splits 35:65 between the roles, and engines come in units of 4 chips. A pair can only be
fully busy if the chip ratio matches the work ratio:

| Layout | Limit | Requests per second | Per chip | Against aggregated roofline |
|---|---|---|---|---|
| 1P:1D, 8 chips | decode: 4 / 2.28 | 1.75 | 0.219 | -21% |
| 1P:2D, 12 chips | prefill: 4 / 1.23 | 3.25 | 0.271 | -2% |
| 2P:3D, 20 chips | decode: 12 / 2.28 | 5.26 | 0.263 | -5% |
| 1P:3D, 16 chips | prefill: 4 / 1.23 | 3.25 | 0.203 | -27% |

- At 1P:1D the prefill engine cannot be more than 54% busy even when the decode is at 100%. That idle is
  structural, not a bug to fix.
- The best integer ratio is 1P:2D, and there P/D ties the aggregated roofline within noise. It does not beat it.
- Using decode-batch gains (16 running at 1.57 ms against 8 at 1.69 ms) lifts the P/D decode side by about 7%,
  which is not enough to change the ordering.

## 4. What the KV transfer costs at today's speed

Measured on the earlier pair (README section 10, journal entry on transfer bytes): every turn ships the whole
context, about 5 GB per request (4.14 MB per 1,000 input tokens per stage), in about 2.2 s; 2.3 GB/s averaged
over an hour. Not re-measured on the SP+EP pair.

| Effect | Size | Why |
|---|---|---|
| Device compute | about none | the transfer is a memory copy between engines; it is not in the 3.51 chip-seconds |
| Time to first token | +2.2 s per turn | P/D median 3.55 s against aggregated 1.73 s |
| Lanes needed for the same request rate | about +7% | 2.2 s on a 30 s turn |
| Cache needed | about +7%, on top of section 5 | each extra lane is one more cached conversation |
| Decode memory | 21 to 25 requests held in transfer next to 16 running | pre-allocated KV that is not yet decoding |

So at today's speed the transfer does not move the throughput roofline by itself. It costs latency and memory.
Shipping only the new suffix (97% of the bytes were already sent for the previous turn) would remove most of the
2.2 s and the held memory, but would not add throughput.

## 5. The limit that binds P/D first: cache, not compute

- An aggregated engine keeps the prefixes of its own 32 lanes on its own 4 chips.
- At 1P:2D one prefill engine must keep the prefixes of every lane of the 12-chip group: about 3 times as many
  conversations on the same 4 chips, and the decode engines hold a second copy of each running request's KV.
- Measured: one prefill behind more decode hosts ran out of cache at 80 lanes (hit rate 0.922, 9,854 tok/s per
  chip, `LESSONS.md` L.12). At 48 lanes 31.6% of prefix hits already come back from host memory, and cache
  management takes about 28 points of the prefill engine's hour.
- So the 1P:2D tie in section 3 assumes the prefill serves 3 times the conversations at today's hit rate. That
  assumption is the one a run has already falsified. The realistic P/D roofline is below the aggregated one
  until the prefill's host tier is cheap.

## 6. Where P/D does win: interactivity

- In the aggregated engine every prefill forward stops all running decodes for about 0.39 s. Prefill forwards
  take 29.3% of the hour and small programs 6%; the decode streams only 59.9% of the time.
- A P/D decode engine streams 87.8% of the time.
- At the same decode batch size and the same step, a P/D request therefore streams about 1.4 times faster
  (0.878 / 0.599 = 1.47 before the transfer's time-to-first-token cost).
- Measured: P/D ran 11.9 requests per step at 135 tok/s each; aggregated ran 7.8 at 154 tok/s each. P/D carried
  53% more requests per decode engine at 12% lower per-request speed.

## 7. Answer

| Question | Answer |
|---|---|
| No idle, same kernels: which has more throughput per chip? | Aggregated, or a tie. 0.277 requests per second per chip against 0.271 for the best P/D ratio (1P:2D) and 0.219 for 1P:1D. |
| Why can P/D not win on throughput? | The work per request is the same, the decode step is nearly linear in batch so specialising gains 5% to 7%, and whole-engine granularity leaves one role under-used at every ratio but 1:2. |
| Does the KV transfer change that? | Not at today's speed: it costs 2.2 s of first-token latency and about 7% more lanes and cache, not device time. |
| What limits P/D in practice? | Prefill cache capacity at the lane count a 1P:2D group needs. |
| What is P/D for, then? | Interactivity at a given throughput (about 1.4 times the stream rate at equal batch), and any gain from kernels specialised per role. The second is excluded by the same-kernel premise: a P/D pair can give the prefill an EP weight layout and the decode a TP one, while one aggregated engine has to pick one layout for both. |

Caveats: the step-time line is fitted through two points from two different engines; the transfer figures are
from the earlier PP8 pair; the per-request numbers come from one hour each.
