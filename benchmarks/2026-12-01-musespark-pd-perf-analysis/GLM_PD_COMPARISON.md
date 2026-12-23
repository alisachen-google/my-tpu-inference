# GLM 5.3-Flash P/D against its aggregated baseline, and against Muse Spark P/D (2026-12-12)

Read-only analysis of dash `d-6dba2638-967d-450b-b3ca` ("[GLM 5.3-flash] Agentx 1M P/D Dev.", owner lkchen): results
of its 76 jobs, submitted JobSets, per-pass engine lines and client exports. Muse figures are from README section 17,
`WRITE_BACK_JOURNEY.md` and `MAIN_PORT.md`. Every GLM point is a single run.

## 1. Is the GLM comparison fair?

| Item | Aggregated sheets (2026-11-22) | P/D sheets (2026-11-28 to 12-09) | Verdict |
|---|---|---|---|
| Trace, client, run length | AgentX MVP, 393 entries, seed 42, 3,600 s | identical | equal |
| Metric definitions | p90 interactivity = p10 of per-request output tok/s | same | equal |
| Chip divisor | 4 | 4 per engine | correct, except the 1P:2D 12-09 sheet: 16 chips reserved, divided by 12 (45,079 would be 33,809) |
| Weights | FP8, NEXTN draft, simulated acceptance | same | equal |
| Code | image of 11-22 | images of 11-27 to 12-09 with decode host trims | P/D newer: worth 4% to 12% |
| Load range | 1 to 36 lanes | up to 220 lanes | aggregated never run with a queue |
| TTFT | 0.24 to 0.48 s median | 0.6 to 6.6 s median, p90 6.5 to 17 s on the winning points | the chart's axis does not see it |

## 2. Where GLM P/D wins and where it does not

Gain against the better aggregated curve, interpolated at the same p90 interactivity.

| Layout (chips) | Lanes | Job | Tok/s per chip | p90 interactivity | TTFT p50 / p90 (s) | Gain tok/s |
|---|---|---|---|---|---|---|
| Aggregated EP8 | 16 | `j-289d3005-bd5e-4567-870d` | 25,287 | 112.2 | 0.31 / 2.4 | |
| Aggregated EP8 | 36 | `j-0478e5b5-ae21-44a0-a4e1` | 49,929 | 66.5 | 0.42 / 2.0 | |
| 1P:1D (8) | 48 | `j-2a75003c-1a72-483d-be58` | 34,921 | 91.6 | 1.3 / 2.1 | -7% |
| 1P:1D (8) | 64 | `j-89a3113a-0b99-4823-ab76` | 41,655 | 62.3 | 1.6 / 2.5 | -12% |
| 1P:3D (16) | 60 | `j-499adbec-e68f-4b71-b14e` | 27,439 | 181.6 | 1.7 / 2.7 | +49% |
| 1P:3D (16) | 96 | `j-5dd34205-bed8-4804-a6a4` | 35,042 | 142.0 | 2.7 / 6.6 | +50% |
| 1P:3D (16) | 120 | `j-03116406-0581-4d02-9126` | 37,684 | 132.4 | 4.3 / 13.0 | +53% |
| 2P:3D (20) | 210 | `j-e5b107d6-f378-4660-b5a3` | 44,302 | 69.0 | 6.6 / 17.0 | -5% |
| 2P:5D (28) | 180 | `j-20b1450b-24f2-4153-8496` | 33,318 | 159.3 | 5.6 / 12.7 | +57% |

GLM P/D wins only at p90 interactivity of about 130 to 190 on decode-heavy layouts, loses or ties at 60 to 95,
and loses at 1P:1D like ours. With TTFT included (end-to-end normalised interactivity) aggregated is ahead
everywhere.

## 3. Why it wins there

| | Aggregated 36 lanes | 1P:1D 48 lanes | 1P:3D 120 lanes |
|---|---|---|---|
| New prompt tokens per request | 4,753 | 4,220 | 5,513 |
| Hit rate; share of hits from host | 0.970; 4.8% | 0.969; 0.3% | 0.957; 16.6% |
| Prefill pass of 4,096 tokens | 213 ms | 66.8 ms | 75.2 ms |
| Decode running requests per engine | 11.1 | 13.1 | 8.5 to 9.1 |
| Decode step at 9 to 12 running | 17.1 ms | 19.0 ms | 18.7 to 18.9 ms |
| Wait for KV at the decode, p50 / p90 | | 0.80 / 1.46 s | 3.2 / 11.3 to 12.6 s |

1. In the aggregated engine a 4,096-token prefill chunk blocks decode for 213 ms; to hold p90 near 115 it must
   stay at 16 lanes and 3.5 running requests (decode then costs 4.4 chip-seconds per request).
2. A P/D decode never stalls for prefill: at 1P:3D each carries 9 running requests at a better p90.
3. The PP8 prefill is cheap (0.42 to 0.58 chip-seconds per request) and one prefill serves 4.5 requests/s:
   enough for three decodes, so prefill is a quarter of the chips.
4. The prefill queue absorbs the bursts; the cost is TTFT, which the chart does not show.

## 4. GLM P/D against Muse Spark P/D

| | GLM 5.3-Flash | Muse Spark |
|---|---|---|
| Prefill engine | PP8 (pipeline, TP1) on 4 chips, buffered hand-off | TP8 megakernel on 4 chips |
| Decode engine | TP8, megakernel off, NEXTN 3 steps (5/7 at low load) | TP8 megakernel, DFlash 4 verify tokens |
| Decode running cap | 16 to 72, tuned per point | 16 |
| Device KV pool (prefill) | 20M tokens | 5.0M tokens |
| HiCache | `write_through`, about 50M host tokens | `write_back`, about 12M host tokens per rank |
| Tokens cached behind one prefill | about 70M | about 17M |
| Decode-side cache | decode radix cache (300 GB host pool); 65% to 91% of requests find their prefix on the decode and receive a tail of 14 to 30 pages | KV offload to decode DRAM |
| Router | random; with 2 prefills a sticky proxy placing each conversation on the prefill with the fewest active sessions | session hash |
| Hit rate under load | 0.954 to 0.970 up to 210 lanes | 0.928 to 0.942 at 60 to 72 lanes |
| New tokens per request | 4.2K to 5.9K | about 9.3K at 1P:2D |
| Requests/s one prefill sustains | 3.2 to 4.5 | 1.8 to 2.1 |
| Prefill : decode work per request | about 1 : 4 | 1 : 1.7 |
| Aggregated at p90 about 125 | 23K to 25K tok/s per chip | 39,715 |
| Best P/D at p90 about 125 to 132 | 37,684 (1P:3D) | 34,004 (1P:1D) |

## 5. Ranked reasons (confidence)

1. One GLM prefill feeds three decodes, one Muse prefill feeds one: similar new tokens per second per prefill, but
   GLM computes 4.2K to 5.9K new tokens per request against about 9.3K (high).
2. GLM keeps its hit rate at 120 to 210 lanes because one prefill caches about 70M tokens against about 17M (high
   on the numbers, medium on capacity being the only cause).
3. GLM's aggregated baseline is weak at high interactivity (23K to 25K at p90 125) while Muse's is strong (39,715);
   the two P/D systems are within 11% of each other there. Half of "GLM P/D wins" is a lower baseline (high).
4. GLM's decode step scales to 48 to 72 running requests with a per-point cap; ours stops at 16 (medium).
5. The axis hides TTFT of 2.7 to 5.6 s median, 6.5 to 13 s p90 on the winning points (high).
6. Newer code on the P/D sheets only, 4% to 12% (medium).
7. Tail-only KV transfer and balanced sticky routing (medium).

Not holding: "the aggregated baseline has no speculative decoding" (both use it); "untuned baseline" (it is tuned
per concurrency, but older and never run past 36 lanes).

## 6. What to adopt for Muse Spark (estimates, not measurements)

1. Least-loaded sticky placement of new conversations (their proxy is about 40 lines; the image's gateway has it
   as `--prefill-policy manual --assignment-mode min_load`): about +5% on the 2P:3D mean, steadier TTFT.
2. More cached tokens behind each prefill: hit rate 0.94 → 0.96 at 60 to 72 lanes cuts new tokens per request by
   about a third; one prefill then reaches about 3 requests/s and 1P:2D is balanced near 4.0 chip-seconds per
   request. Needs host or decode-DRAM capacity (Muse KV is far larger per token).
3. Verify that every follow-up turn moves only its tail onto a decode-resident prefix, as GLM does.
4. Verify width switched by running count (`SGLANG_TPU_SPEC_STEPS_BY_RUNNING` is on main): low-load end only.
5. PP8 prefill with the buffered hand-off, for multi-decode layouts only (their pass is 67 to 91 ms; our PP8
   measured 181 ms with lockstep).
6. Do not expect the GLM result at 1P:1D: GLM loses there too.

Not verified: the P/D recipe source (read from submitted JobSets), the meaning of `acc-safe`, answer accuracy on
either side, run-to-run spread on the GLM dash, linear interpolation between widely spaced aggregated points.

## 7. Update 2026-12-23: published GLM P/D curve against Muse Spark P/D, pair by pair

Sources. GLM: InferenceX API (`/api/v1/benchmarks?model=glm5.3flash`, run date 2026-12-16, fp8, TPU7x, P/D with a PP8 prefill; 7
points), **measured by the publisher**. Engine-level GLM numbers: lkchen's development runs of the same configuration on cdk
(`j-1846258a-347e-466f-a44b`, `j-a8cd0237-b328-426a-a8ea`, `j-44bc1f25-cb3d-4090-8c33`), read-only, **measured**. Muse:
our runs, **measured**, one run each unless said. Chip-seconds a request = chips ÷ requests/s.

### 7.1 Two pairs

| Pair | Run | Layout, lanes | tok/s per chip | Requests per chip-second | p90 / p50 interactivity | TTFT p50 |
|---|---|---|---|---|---|---|
| High throughput | GLM published | 1P:2D, 128 | 54,702 | 0.414 | 111.5 / 146.0 | 2.2 s |
| | Muse `j-cd30f37c-71c0-4c16-92f5` | 1P:1D cap 24, 64 | 38,662 | 0.276 | 106.8 | 8.7 s (mean) |
| | **GLM ahead by** | | **+41%** | **+50%** | equal | |
| Mid curve | GLM published | 1P:3D, 120 | 43,055 | 0.314 | 157.7 | |
| | Muse `j-471b8079-9af7-4fc3-aac7` | 1P:1D cap 16, 64 | 39,070 | 0.264 | 148.7 | |
| | **GLM ahead by** | | **+10%** | **+19%** | near | |

At p90 interactivity 250 to 320, Muse is 1.5x to 2.6x ahead (GLM's 1P:3D points at 24 to 48 lanes: 11,677 to 21,846).

### 7.2 Where the chip-seconds go (high-throughput pair)

| Chip-seconds a request | GLM 1P:2D | Muse 1P:1D | Gap |
|---|---|---|---|
| Prefill engine | 0.80 | 1.81 (1.17 busy) | 1.01 |
| Decode engines | 1.61 | 1.81 (1.72 busy) | 0.20 |
| Total | 2.41 | 3.62 | 1.21 |

The gap is the prefill. One GLM prefill engine feeds two decodes at 4.97 requests/s; a Muse prefill serves 2.2.

### 7.3 Prefill against prefill (both PP8)

| | GLM PP8 prefill | Muse PP8 prefill (`m-pp56`) | Ratio |
|---|---|---|---|
| Requests/s an engine | 4.97 | 1.54 | 3.2x |
| New tokens computed a second | 30.2K (57K to 61K when queued) | 7.9K (23K at the p90 second) | 3.8x |
| Chip-seconds a request | 0.80 | 2.60 | 3.2x |
| One stage step | 67 ms for 4,096 tokens | 150 ms for 4,096 tokens at a 140K prefix (**estimate** from our fit) | 2.2x |
| Prefix found on chips / from host, a request | 104K / 21K | 22K / 116K | |
| Chip pool | 15.9M tokens | 2.78M tokens a stage | 5.7x |
| Hand-off between stages | buffered | lockstep | |
| Chunks | fixed 4,096 | dynamic, mean 2,324 | |
| TTFT p50 | 2.2 s | 12.2 s | |
| KV moved to the decode a request | 4 pages at the median (decode keeps the prefix) | the whole prompt (~4,096 pages) | ~1000x |

Kernel currency: the Muse PP stage program is byte-identical to the head of PR #3020 (checked 2026-12-23 02:26 UTC).

### 7.4 Ranked reasons for the gap (revised 2026-12-23 03:30 UTC)

1. **The Muse PP pipeline is starved by the hand-over to the decode, GLM's is not** (measured). In `m-pp56` a request waits 4.9 s for
   the decode handshake and 3.0 s in transfer; the pipeline holds 2.3 chunks over 8 stages and its queue is empty at 71% of
   launches. GLM's decode keeps the prefix, so the transfer is the tail only. On the Muse PP decode, freeing at finish cost 22% to
   29% (2026-12-22, one pair at each of two lane counts).
2. **KV size** (measured): Muse 31 to 33 KB a token, GLM ~6.3 KB (45 layers, 11 of them attention; the rest carry fixed-size state).
   GLM's chips hold 2.7x its live conversations on the decode and its prefill cache holds 3.3x; Muse 0.7x and 2.1x. This is why
   GLM needs no decode-DRAM offload and Muse gains 9% to 16% from it.
3. **Stage step** (estimate): 2.2x slower per 4,096 tokens at a long prefix; a perfectly fed Muse pipeline tops out near 27K to 29K
   new tokens/s, GLM's served rate and half its queued rate.
4. **Decode** (measured): cost a row-step is equal; GLM accepts 3.0 tokens a row-step against 2.5. Worth 0.19 chip-seconds.
5. Not a reason: the hand-off transport by itself. The buffered hand-off lost 15.9% on Muse on 2026-12-22 (one same-hour pair).

### 7.5 Why GLM runs without decode-DRAM offload

| | GLM | Muse |
|---|---|---|
| Host KV a token | ~6.3 KB | ~31 to 33 KB |
| Prefill cache (chips + host) against live context | 56M tokens, 3.3x | 19.9M tokens, 2.1x |
| Found share against its ceiling | 0.955 of 0.969 | 0.947 to 0.967 |
| Decode chips against its conversations | 2.7x, keeps every prefix | 0.7x, keeps none |
| Decode host memory | unused | 84 GB a rank lent to the prefill |
| Measured gain of the offload | not run (code present, switched off) | +16.2% tok/s at 1P:1D 56 lanes (one pair); +10.9% tok/s, +8.6% requests/s at 1P:2D 60 lanes (3 against 2 runs) |

## 8. Kernel against kernel, like for like (2026-12-23 06:02 UTC; helper analysis, extracts in `tmp/kern-cmp/`)

One stage step of 4,096 new tokens. FLOP and byte counts are **estimates** from the model configs; the bounds use the figures in
our notes (2.36 PFLOP/s fp8, 3.5 TB/s), not a hardware document. GLM's 67 ms is a batch interval with its queue non-empty
(an upper bound on its slowest stage; its logs carry no device events) and it ran at DVFS p-state 7, which we do not use.

| | Muse (8-layer stage, 140K prefix) | GLM (6-layer stage, 125K prefix) |
|---|---|---|
| Time | 150 ms (fit on 1,889 single-sequence steps of `m-pp56`, measured) | at most 67 ms (measured) |
| Work | 85.0 TFLOP, about 74 GB | 22.2 TFLOP, about 55 GB |
| of which scales with the prefix | 37.6 TFLOP (44%): 2 full-attention layers a stage | 2.1 TFLOP (9%): indexer over pooled keys |
| Achieved | 567 TFLOP/s, 0.49 TB/s | at least 331 TFLOP/s, at least 0.82 TB/s |
| Against the bound | 24% MXU, 14% HBM; 2.6x to 2.9x over the sum of floors | at least 14% MXU, 23% HBM; at most 2.7x |

- **Like for like the Muse stage kernel is not behind:** 3.8x the FLOPs in 2.2x the time, the same distance from the floors.
  GLM's step is shorter because its model does less: 34 of 45 layers keep a fixed-size state and its 11 sparse layers attend about
  2,051 selected tokens.
- **Where ours has room (4,096 rows at 140K = 150 ms; estimates):** prefix attention 93.6 ms at 17% of MXU peak, key-chunk loop
  rewrite at most 21 ms (`batched_rpa/transposed.py:208-252`, same precision); the non-prefix part 57.7 ms against a 37.7 ms
  floor, at most 20 ms, not located (needs an xprof of one stage step); larger steps at a long prefix 5% to 13% of forward time
  (54% of steps run in the 1,024-row bucket, the fixed term is 18.4% of forward time, padding 5.8%). Layer partition, fusing and
  re-reading the prefix: nothing to gain.
- Per-stage fit (measured): fixed 14.8 to 19.1 ms, 7.9 to 10.3 µs a row, 1.62e-7 to 1.65e-7 ms a (new × prefix) token pair; rms
  residual 3.6 to 4.2 ms. Every stage holds exactly 2 full-attention layers. Note: the stage-7 column of `pp56.steps.tsv` is
  misaligned (6 extra forwards on the last device); re-join with `kern-cmp/r2.py` before using it.
- Nothing in GLM's kernel is portable to ours (natively traced decoder, stock fp8 experts); what carries over is pipeline policy:
  fixed chunks and the hand-over pattern.
