# What limits p90 interactivity on Muse Spark P/D (2026-12-13)

Read-only attribution from four finished AgentX runs (45-minute timed phase, none crossing 00:00 UTC):
`ub-ax-base52` (1P:1D, 52 lanes), `ub-ax3-base112` (2P:3D, 112 lanes, hash routing), `ub-gw-man-a` (2P:3D, 112
lanes, image's gateway with sticky least-loaded routing), `ub-r35-c144` (3P:5D, 144 lanes, hash routing).
Scripts and logs: `/mnt/disks/scratch/alisachen/tmp/lad/intv/`.

## The metric

Per request: output speed = (output tokens - 1) / (latency - TTFT). "p90 interactivity" is the 10th percentile of
that across requests, unweighted, any output length. Each client chunk is one decode step (3.07 tokens).

| Run | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| `ub-ax-base52` | 132.4 | 141.4 | 152.0 | 176.6 | 285.2 |
| `ub-gw-man-a` | 158.9 | 182.3 | 218.5 | 287.1 | 441.9 |
| `ub-ax3-base112` | 156.4 | 177.9 | 223.0 | 293.6 | 404.4 |
| `ub-r35-c144` | 175.2 | 211.6 | 277.7 | 366.9 | 495.1 |

Output length, turn index, prompt length, uncached tokens and agent depth do not matter. Acceptance is 3.06
tokens per step everywhere. The client adds a constant 2 ms lag and nothing else.

## The slow tail is the requests whose decode had 13 to 16 running

The verify program is compiled per batch size for 1 to 12 and then once for 13 to 16, so 13, 14 and 15 running
requests pay the 16-wide step.

Median step cycle (ms) by running requests:

| Running | 1 | 4 | 8 | 12 | 13-16 |
|---|---|---|---|---|---|
| `ub-ax-base52` | 7.1 | 8.4 | 13.7 | 17.0 | 19.8 |
| `ub-gw-man-a` | 7.8 | 9.2 | 13.2 | 16.4 | 18.8 |
| `ub-r35-c144` | 7.3 | 8.8 | 13.3 | 16.9 | 19.3 |

Linear fit of the cycle: about 5.6 to 6.7 ms + 0.80 to 0.93 ms per running request; in fact stepped, with jumps of
1.5 to 2.4 ms at 4→5, 8→9 and 12→13. At 13-16 running the speed is 3.06 / cycle = 154 to 163 tok/s, which is the
p90 interactivity we report.

| Run | Slowest 10%: mean running / steps in the 13-16 program | Median band: same |
|---|---|---|
| `ub-ax-base52` | 15.8 / 99% | 15.4 / 95% |
| `ub-gw-man-a` | 15.3 / 96% | 9.7 / 12% |
| `ub-ax3-base112` | 15.7 / 99% | 9.3 / 11% |
| `ub-r35-c144` | 13.7 / 73% | 6.5 / 1% |

## Time per output token (ms)

| Run, band | Total | Verify forward | Other device programs | Host gap between steps | Pauses |
|---|---|---|---|---|---|
| `ub-ax-base52`, slowest 10% | 8.23 | 5.25 | 0.56 | 1.06 | 1.36 |
| `ub-ax-base52`, median | 6.57 | 5.13 | 0.54 | 0.72 | 0.19 |
| `ub-gw-man-a`, slowest 10% | 6.60 | 5.07 | 0.55 | 0.79 | 0.19 |
| `ub-gw-man-a`, median | 4.58 | 3.40 | 0.44 | 0.68 | 0.08 |
| `ub-r35-c144`, slowest 10% | 6.29 | 4.95 | 0.53 | 0.69 | 0.13 |
| `ub-r35-c144`, median | 3.60 | 2.61 | 0.38 | 0.57 | 0.05 |

Pauses are host stalls with nothing launched; they rise with KV transfers in flight and matter only on the
saturated 1P:1D decode (16% of a slow request's generation time there, 2% to 3% elsewhere).

## When the tail happens

Minutes 5 to 11 of the timed phase hold 21% to 23% of the requests and 51% to 74% of the slowest tenth: the number
of requests generating across the cluster roughly doubles then (inference: the client's 300 s idle-gap cap releases
lanes together five minutes in). Decode running-count spikes follow the client's send pattern; the prefill adds
only 3% to 13% to the burstiness, and requests after a prefill stall are not over-represented in the tail.

## Sensitivities of p90 interactivity (first-order estimates, arrivals held fixed)

| Change | `ub-ax-base52` (132.4) | `ub-gw-man-a` (158.9) | `ub-ax3-base112` (156.4) | `ub-r35-c144` (175.2) |
|---|---|---|---|---|
| decodes perfectly balanced | n/a | +1.5% | +5.8% | +20.0% |
| cap 12 | +13% | +12% | +12% | +5% |
| cap 8 | +33% | +33% | +34% | +26% |
| fixed step cost -1 ms | +4% | +5% | +5% | +6% |
| per-request step cost -20% | +13% | +13% | +14% | +15% |
| no pauses | +9% | +2% | +2% | +2% |
| accepted tokens per step +10% | +10% | +10% | +10% | +10% |
| regular host gap between steps removed (about 1.65 ms) | +8% | +10% | +11% | +10% |
| programs compiled for 13, 14, 15 | +0.2% | +2% | +1% | +3% |

A cap of 12 lowers a full decode's token rate by 13% and a cap of 8 by 28%; where decodes are not full (2P:3D,
3P:5D) most of that is not paid.

Check against a measurement: the balance estimate for `ub-r35-c144` (+20%, to 210) against the gateway run of the
same layout and load (`ub-gw35-c144`): measured 197.1 (+12.5%).

## Ranked

1. Time in the 13-16 program: decode load per engine (cap, balance, decode share), and the per-request step cost.
2. The load surge in minutes 5 to 11 (client-driven).
3. Host gap between steps, about 1.65 ms per step: +8% to +11%.
4. Accepted tokens per step: +10% for +10%.
5. Fixed step cost: +4% to +6% per ms.
6. Pauses during KV transfers: +9% on a saturated decode, +2% otherwise.

Not determinable from these logs: what the host does during a pause, exact per-request routing (inferred, about
90% reliable), closed-loop effects of any change. `dechour.py` overstates decode device busy on these logs (its
start/complete pairing drifts); the host gap here was measured directly.
