# Muse Spark P/D on TPU7x: optimization plan, version 2.1

Written 2026-12-03 21:15 PST from the saved server logs of 13 serving runs (journal entries 24 to 61, this repo at
`87ed0b4`) and the five Anvil rounds of the same day. Code facts were read on the fork
`alisachen-google/sglang-torchtpu`, prefill branch `musespark-pd-prefill-wb` at `c4bc2118e1`, decode branch
`musespark-pd-decode-mkv2` at `bae77fb4ff`, and on the bench client `SemiAnalysisAI/aiperf` at `754356e9`.
Numbers in brackets are journal entries. What was already tried is in the
[detours](../skills/musespark-perf/references/detours.md).

Version 2.1 replaces version 2 of the same evening (`87ed0b4`). Two things in version 2 were wrong: the client
model (a fixed think time) and the reading of the hand-over. Section 8 lists every number that changed. It also
records the owner's word of 2026-12-03 20:39 PST: the SP + TP megakernel prefill run is not wanted for now.

## 1. Answer first

1. At the best point (27,219 tok/s per chip at p90 interactivity 115.2, `j-39b8b5fc-9b80-4346-875c`: 48 lanes,
   decode cap 16, prefill pool 76 GB) neither pod is saturated. The prefill is idle 15% of the time. The decode is
   at its cap 32% of the time and puts out 84% of what it gives at the cap.
2. A request takes 16.4 s there: 7.7 s until its KV is on the decode ("landing"), 0.9 s in the decode queue,
   7.8 s decoding. Landing is 1.9 s of bootstrap wait, 1.8 s of prefill queue and 4.0 s from the first launch to
   the landing, of which the request's own compute needs 9 to 10 ticks (2.6 s).
3. A lane's cycle is 20.8 s + 0.775 x response time, a line through 11 runs. A saved second of response is worth
   0.78 s of cycle: 2.4% of throughput before the decode queue reacts, about 1.3% after.
4. The largest item that is feasible now is not a kernel. It is more lanes with a host pool that holds them:
   52 lanes gives +3.5% to +4.0% by the model. Past about 28 requests present on the decode, its KV pool is the
   wall.
5. Prefill side: landing -1 s is +1.3%, -2 s is +2.5%. A prefill kernel item is worth under +1%.
6. Decode: step -3% is +1.6%, -10% is +4.8%.
7. The client's first token arrives about 2 s after the decode could send it: it waits for the prefill's release
   (code and timings agree, no timestamp yet). That is a TTFT item, about +0.5% of throughput.
8. Ceiling of this decode pod at cap 16: 32.5K tok/s per chip (+19.5%) if it never idles. The aggregated
   reference (43,552 at 115.5) is out of its reach.

## 2. What the saved logs say

Method: [analysis/regime.py](analysis/regime.py) over `benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/`;
output in [analysis/regime-2026-12-03.txt](analysis/regime-2026-12-03.txt) and `.json`. Know three things:

- The saved logs are samples. The prefill lines kept by the collector cover 39% to 91% of the timed hour. Hourly
  totals are divided by that coverage.
- Seconds per request are a mean queue length divided by requests per second (Little's law).
- Requests per second of the 76 GB runs are not in the journal. They are derived from tok/s per chip with the
  tokens per request of the 60 GB run at the same concurrency (143K assumed at 56 lanes).

### 2.1 Response time and the lane's cycle

The decode knows a request from its arrival to its last token. Requests present on the decode (in transfer,
waiting for pages, waiting for a slot, running), divided by requests per second, is the response time.

| run | req/s | landing | decode queue | decode | response | cycle | present on decode |
|---|---|---|---|---|---|---|---|
| 32 lanes, 76 GB `j-678ab24b-0c38-4654-a820` | 1.134 | 4.1 | 0.0 | 4.9 | 9.1 | 28.2 | 10.3 |
| 40 lanes, 76 GB `j-ac1ad226-ea02-41ad-808a` | 1.313 | 5.4 | 0.3 | 6.7 | 12.4 | 30.5 | 16.3 |
| 48 lanes, 76 GB `j-39b8b5fc-9b80-4346-875c` (best) | 1.463 | 7.7 | 0.9 | 7.8 | 16.4 | 32.8 | 23.9 |
| 48 lanes, 76 GB, cap 12 `j-ab30f38f-a8e9-4724-a40e` | 1.413 | 7.1 | 2.9 | 6.9 | 16.9 | 34.0 | 23.9 |
| 48 lanes, 60 GB, three runs [33] | 1.28 to 1.34 | 12.0 to 14.3 | 0.7 to 1.0 | 6.5 to 7.0 | 19.8 to 21.5 | 35.7 to 37.5 | 26.6 to 27.5 |
| 56 lanes, 76 GB `j-285b8d6e-d404-47d8-8b7d` | 1.350 | 15.6 | 3.3 | 8.5 | 27.3 | 41.5 | 36.9 |
| 64 lanes, 80 GB `j-c0c11280-f7ff-46e6-97bc` | 1.166 | 36.5 | 2.9 | 8.3 | 47.6 | 54.9 | 55.5 |

Cycle = lanes / requests per second. Cycle minus response falls from 19 s at 32 lanes to 16 s at 48 and 7 s at
64: the client does not have a fixed think time (section 3.1).

### 2.2 Landing by stage, and what happens after it

| run | bootstrap | prefill queue | launch to landing | landing | first token after landing | release after landing |
|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 0.97 | 0.53 | 2.6 | 4.1 | 2.0 | 1.9 |
| 40 lanes, 76 GB | 1.28 | 0.54 | 3.5 | 5.4 | 1.9 | 1.8 |
| 48 lanes, 76 GB (best) | 1.87 | 1.82 | 4.0 | 7.7 | 2.7 | 2.2 |
| 48 lanes, 60 GB, mean of three | 2.14 | 5.97 | 4.7 | 12.9 | 2.7 | 1.9 |
| 48 lanes, 60 GB, 8192 chunks `j-dfacb535-0e51-4248-bbc6` | 4.66 | 7.33 | 4.6 | 16.6 | 4.5 | 4.6 |

- **bootstrap** and **prefill queue**: the prefill's two queues, from its log.
- **launch to landing**: landing minus those two. It is 9 to 19 ticks; the request's own compute is its chunks
  plus 8 stages, 9 to 10 ticks.
- **first token after landing**: measured mean TTFT minus landing.
- **release after landing**: the prefill-side time to the release (both queues, the pipeline, the in-flight
  queue of rank 0) minus landing. It is 5 to 8 ticks in the 4096-chunk runs.

What the table shows:

- The first token reaches the client 1.6 to 2.9 s after the KV has landed, in runs whose decode queue is 0.0 to
  1.0 s. That delay tracks the prefill's release, also in the run with ticks twice as long. The code says why:
  the server sends its response headers only with its first chunk (`serving_chat.py`,
  `_handle_streaming_request`); the prefill's only chunk comes at the release; the router waits for both servers'
  headers before it streams (`mini_lb.py`, `generate_stream`). So the client's stream opens at the later of the
  decode's first token and the prefill's release. The decode is not held up by it.
- The bootstrap wait is 4 to 8 ticks in the 4096-chunk runs at 32 to 48 lanes. My reading of the pipeline loop
  (`scheduler_pp_mixin.py`, "Prefill Server Schedule") is that the bootstrap list goes around the ring of stages
  once before a request may enter the queue. Not confirmed with timestamps.
- At 56 and 64 lanes landing also contains the wait for decode KV pages (3.2 s and 15.8 s per request).

### 2.3 Prefill pod

| run | idle | tick ms, mean (median) | tokens per batch | computed per request | computed share | queue |
|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 27% | 253 (163) | 1,628 | 4,287 | 2.79% | 0.6 |
| 40 lanes, 76 GB | 21% | 261 (190) | 2,005 | 4,735 | 3.11% | 0.7 |
| 48 lanes, 76 GB (best) | 15% | 281 (222) | 2,380 | 5,052 | 3.38% | 2.7 |
| 48 lanes, 60 GB, three runs | 4% to 10% | 277 to 285 (240 to 249) | 3,370 to 3,469 | 8,632 to 8,773 | 5.9% to 6.0% | 7.4 to 8.6 |
| 56 lanes, 76 GB | 11% | 293 (257) | 3,317 | 7,514 | 5.49% | 9.9 |
| 64 lanes, 80 GB | 12% | 298 (265) | 3,857 | 9,877 | 7.40% | 16.6 |

Idle is the share of time in launch intervals above 1.5 s. The full-KV host pool held the live set in the runs
with 0.20M tokens of pool per lane or more (8.06M at 40 lanes, 10.2M at 48) and overflowed at 0.18M or less
(8.06M at 48 lanes, 10.2M at 56, 10.7M at 64).

### 2.4 Decode pod

Time averages over the logged steps, each weighted by its step time.

| run | running | at the cap | output tok/s | output at the cap | queue | in transfer | KV pool, mean / p90 |
|---|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 5.6 | 3% | 1,175 | 1,908 | 0.0 | 4.7 | 0.30 / 0.49 |
| 40 lanes, 76 GB | 8.9 | 14% | 1,420 | 1,890 | 0.4 | 7.0 | 0.45 / 0.66 |
| 48 lanes, 76 GB (best) | 11.5 | 32% | 1,550 | 1,853 | 1.3 | 11.1 | 0.60 / 0.84 |
| 48 lanes, 76 GB, cap 12 | 9.7 | 53% | 1,474 | 1,675 | 4.1 | 9.8 | 0.60 / 0.83 |
| 48 lanes, 60 GB, three runs | 8.3 to 9.3 | 15% to 22% | 1,333 to 1,400 | 1,854 to 1,866 | 0.9 to 1.4 | 15.9 to 17.8 | 0.65 to 0.67 / 0.90 to 0.93 |
| 56 lanes, 76 GB | 11.5 | 46% | 1,512 | 1,888 | 4.4 | 16.7 | 0.75 / 0.98 |

- The pool is 6.72M tokens. A request holds its pages from its arrival, through the whole prefill.
- p90 interactivity is the rate at the cap: 115.2 where the output at the cap is 1,853 / 16 = 115.8 tok/s per
  request. It was 10% lower (103.7) in the run whose pool was full.
- The kept decode log of the best run shows the megakernel built for 8 rows (1 and 2 requests), 24 (6), 32 (7)
  and 48 (10): requests are padded to 8, 16, 24, 32, 48 or 64 rows. Its tuned 4-token plan is on at 16, 32 and
  64 rows only [19]. With that mapping the decode spends 54% of its time on 64 rows and 29% on the three untuned
  sizes (8 rows 4%, 24 rows 7%, 48 rows 18%). The sizes for the request counts not in the kept lines are
  inferred.

## 3. How the predictions are made

[analysis/cycle_model.py](analysis/cycle_model.py), output in
[analysis/cycle_model-2026-12-03.txt](analysis/cycle_model-2026-12-03.txt).

### 3.1 The client

    cycle = lanes / requests per second = 20.83 + 0.775 x response

Least squares over the 11 runs with 32 to 56 lanes. The line misses 10 of them by 1.2% or less, the best run by
2.1% and the 8192-chunk run by 3.9%. Leaving one run out moves the slope between 0.743 and 0.800. The two
64-lane runs, not in the fit, are missed by 5.2% and 0.9%.

A client with a fixed think time would give a slope of 1. The bench client replays trajectories with subagent
streams, and a parent's join turn fires at the later of its recorded deadline and the children's completion
(`agentic_replay.py`), so part of a slow response is absorbed. I did not derive 0.775 from the trace. It is the
slope the runs show.

### 3.2 The decode

    decode time  = K_D x step(running),  step = 8.5 + 1.18 x running  ms  [24],  running = requests per second x decode time
    decode queue = a function of the load, in two forms

The two queue forms (Erlang C with a factor; decode time x u^3 / (1 - u), u = running / cap) have one constant
each, fitted on the best run with K_D. Erlang is too steep: it gives 4.1 s for the cap-12 run, where 2.9 s was
measured and the other form gives 2.8 s. Predictions carry both.

Landing is an input. The model does not predict the prefill side.

### 3.3 Checks

Inputs per run: lanes, cap, landing. Everything else is global.

| run | req/s measured | model, two queue forms | error |
|---|---|---|---|
| 32 lanes, 60 GB and 76 GB | 1.138, 1.134 | 1.115 to 1.124 | -0.9% to -2.0% |
| 40 lanes, 60 GB and 76 GB | 1.314, 1.313 | 1.317 to 1.325 | +0.3% to +0.9% |
| 48 lanes, 60 GB, three runs | 1.344, 1.327, 1.279 | 1.291 to 1.348 | 0.0% to +1.2% |
| 48 lanes, 76 GB, cap 12 | 1.413 | 1.370, 1.403 | -3.0%, -0.7% |
| 48 lanes, 60 GB, 8192 chunks | 1.198 | 1.242, 1.244 | +3.7%, +3.9% |
| 56 lanes, 76 GB | 1.349 | 1.429, 1.431 | +5.9%, +6.0% |
| 64 lanes, 80 GB and 60 GB | 1.166, 0.833 | 1.188, 0.845 | +1.9%, +1.5% |

The model is within 3% at 32 to 48 lanes with 4096-token chunks. It is 6% high at 56 lanes: there the decode
queue was 3.3 s because the KV pool was full, which the model does not have. A prediction under 2% is below the
model error and below the 4% spread of one serving run [33]. It can only be confirmed on the stage it changes.

### 3.4 What a change is worth at the best point

Middle of the two queue forms; range over both forms and over the slope range.

| change | throughput | range | tok/s per chip | p90 interactivity |
|---|---|---|---|---|
| landing -0.4 s | +0.5% | +0.5 to +0.6 | 27.4K | 115 |
| landing -1 s | +1.3% | +1.2 to +1.4 | 27.6K | 115 |
| landing -2 s | +2.5% | +2.3 to +2.8 | 27.9K | 115 |
| landing -4 s | +4.6% | +4.1 to +5.1 | 28.5K | 115 |
| decode step x 0.98 | +1.0% | +1.0 to +1.1 | 27.5K | 118 if the step at the cap falls too |
| decode step x 0.97 | +1.6% | +1.4 to +1.7 | 27.6K | 119, same condition |
| decode step x 0.95 | +2.5% | +2.4 to +2.7 | 27.9K | 121 |
| decode step x 0.90 | +4.8% | +4.5 to +5.1 | 28.5K | 128 |
| cap 18 | +0.8% | +0.6 to +1.1 | 27.5K | 106 |
| cap 14 | -1.8% | -2.3 to -1.2 | 26.7K | 126 |
| 52 lanes, landing +0 to +0.5 s | +3.5% to +4.0% | +3.2 to +4.4 | 28.2K to 28.3K | 115 |
| 56 lanes, landing +1 s | +5.9% | +5.3 to +6.6 | 28.8K | 115 if the decode pool holds |
| landing -2 s and decode step x 0.97 | +4.5% | +4.3 to +4.7 | 28.4K | 115 to 119 |

- A shorter prefill tick shortens the stages counted in ticks (5.9 s of the landing) and the prefill queue:
  about 0.2 s of landing, +0.26% of throughput, per 1% of tick.
- More lanes only help while landing stays put, which needs the host pool to hold the live set (section 2.3) and
  the decode pool to hold the requests present (section 2.4).

## 4. What is feasible now

"Odds" is my estimate that the direct effect appears at the stated size. Throughput is against 27,219. The
predictions are the model's; none of these has been run.

### 4.1 Configuration only

| # | lever | direct effect | throughput | p90 | basis | odds |
|---|---|---|---|---|---|---|
| F1 | 52 lanes | landing +0 to +0.5 s | +3.5% to +4.0% | 115 | cycle line and decode model | 55% |
| F2 | window share of the host pool 0.45 to 0.30: full-KV pool 10.2M to 13.0M tokens | keeps computed tokens per request near 5K at 52 to 56 lanes | 0 to +0.5% at 48 lanes | 115 | pool per lane (2.3); share 0.30 ran once at 60 GB [14] | 60% |
| F3 | tuned 4-token plan on 24 and 48 rows too | mean decode step -0.9% to -1.7% | +0.5% to +0.9% | 115 | microbench 1.03x and 1.075x [25]; time shares (2.4) | 60% |
| F4 | per-request stage timings | none; it is the probe for F6 to F8 | | | `enable_request_time_stats_logging` | |
| F5 | cap 18 | step at the cap +8.6% | +0.8% | 106 | model; cap 12 measured -3.5% [61] | a curve point |

- **F1** stays inside what the decode pool has carried: about 27 requests present, the level of the 60 GB runs
  at 48 lanes. At share 0.45 the pool is 0.196M tokens per lane, at the threshold of section 2.3, so F1 may need
  F2. The 52-lane run at share 0.45 is already finished (section 5).
- **F2** as it ran in entry 14: `SGLANG_HICACHE_SWA_HOST_FRACTION=0.30` with the session cache off and
  `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST=1` on the prefill. It was closed there as "+0.9%, inside the
  spread", with the v1 decode at cap 8.
- **F3**: `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS=16,24,32,48,64` in the decode's environment (the switch is on the
  decode branch, `muse_megakernel_v2/ops.py`). Outputs were not compared when the two plans were timed [25].
  p90 does not move: the 64-row plan is already tuned. Read it on the step table at 5 to 6 and 9 to 12 requests.
- **F4**: `"enable_request_time_stats_logging": true` in `MUSE_PD_ARGS_JSON` of both roles, and `ReqTimeStats`
  added to the collector's pattern. Each line has the bootstrap, queue, forward and transfer durations of one
  request, with its `bootstrap_room` to join the two pods.

### 4.2 Small code changes in the fork

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| F6 | open the client's stream without waiting for the prefill's release | reported TTFT -1.6 to -2.0 s | about +0.5% | code and timings (2.2) | 75% |
| F7 | bootstrap without the trip around the ring | landing -1.0 to -1.9 s | +1.3% to +2.4% | code reading; logged queue | 35% |
| F8 | launch to landing: about 4 ticks beyond the request's compute at the best point | landing up to -1.2 s | up to +1.6% | a difference of two logged times | unknown until F4 |

- **F6** changes what the client sees, not what the decode does. Throughput moves only through the responses that
  are shorter than the release wait and end at the release today: about 40% of them and 0.4 s per request on
  average, by my estimate from the output lengths of entry 35 (median 418 tokens, mean 1,028). Two places can fix
  it: the prefill role answers its headers at once, or the router streams the decode as soon as the decode
  answers. Reported median interactivity may fall with it: today the first tokens of many responses reach the
  client in a burst. p90 should not move.
- **F7** also returns decode KV pages: a request holds them while it waits.
- F7 and F8 are scheduler work in the pipeline loop. Both are structural: the numbers are what the model gives
  if the seconds go.

### 4.3 Prefill kernels, behind the accuracy gate

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| F9 | dense projections in fp8 (W8A8) | tick -2.2% to -3.3% | +0.5% to +0.8% | Anvil round 5: 1.59x to 1.84x per projection | 80%; accuracy open |
| F10 | small ops, three changes | tick -1.2% to -3.6% | +0.3% to +0.9% | attribution only [40] | 50% |
| F11 | experts as W4A8 with block-256 scales | tick -0.3% to -1.1% | +0.1% to +0.3% | Anvil round 1 at skew 0.5 | 50% |

The saving goes with the rows of a batch: at the best point 35% of the batches carry 1,024 tokens or fewer. F9
changes numerics: [accuracy-gate.md](accuracy-gate.md). No accuracy run has been done.

### 4.4 Together

| set | throughput | tok/s per chip at p90 about 115 |
|---|---|---|
| F1 to F3 (configuration) | +4% to +5% | 28.3K to 28.6K |
| plus F6 and F7 | +6% to +8% | 28.9K to 29.4K |
| plus F9 to F11 | +7% to +10% | 29.1K to 29.9K |

Single items do not add exactly: every gain pushes the decode closer to its cap. As a check on the size, the
model run with landing -2 s, 56 lanes (which add 1 s back) and decode step x 0.97 together gives +9.8%.

### 4.5 Not now

| lever | why not | what it would be worth |
|---|---|---|
| SP + TP megakernel prefill as the prefill pod | the owner's word, 2026-12-03 | unknown until served; if it removed the bootstrap wait and the stage crossing, landing -3 to -5 s: +3.6% to +5.5% |
| megakernel step at long context | the megakernel author's area | step -10% is +4.8% and 11% more interactivity |
| buffered hand-off between stages | torch_tpu has no such transport [27] | tick -10% to -20%: +2.6% to +5% |
| decode KV pages reserved when the prefill completes | needs the optimistic prefill, which the server turns off for a pipeline prefill (`serving_hook.py`) | lifts the wall at 56 lanes and more |
| attention redesign | paper only, one chance in four | +0.3% to +1.3% |

## 5. Order of work

| step | what | cost | expected |
|---|---|---|---|
| 0 | read the three finished runs (below) | none | tests the model |
| 1 | F4 on every run from now on | none | splits landing; confirms or refutes F6 and F7 |
| 2 | F1 with F2: 52 lanes, share 0.30 | one serving run | 27.9K to 28.3K at 115 |
| 3 | F3 on the same configuration | one serving run, read on the step table | +0.5% to +0.9% |
| 4 | F6 | a few lines and the router's stream tests | TTFT -1.6 to -2.0 s |
| 5 | F7 if step 1 confirms the ring | scheduler work | landing -1.0 to -1.9 s |
| parked | F9 to F11 | accuracy gate first | under +1% each |

Forecasts for runs that are finished but not read (entry 60). Written before reading them:

| run | forecast | refuted if |
|---|---|---|
| repeat of the best point `j-8f160f96-a4e0-4de6-933a` | 26.8K to 27.2K at 115 | outside 25.8K to 28.3K |
| 44 lanes `j-9eb44374-88b3-46aa-b712` | 25.6K to 26.5K at 119 to 123 | outside 24.6K to 27.5K |
| 52 lanes, share 0.45 `j-66dbfd95-3be7-4203-89ce` | 27.6K to 28.3K if the pool holds (computed tokens per request under 6K); 26.5K to 26.9K if it overflows | above 28.3K or under 25.5K |

The best run sits 2.1% above the cycle line, so its repeat is more likely under 27,219 than over.

## 6. Ceilings

| bound | value | meaning |
|---|---|---|
| decode at cap 16, never idle | 1,853 tok/s of output, 32.5K tok/s per chip (+19.5%) | lanes and prefill-side changes approach it, none passes it |
| decode KV pool | 6.72M tokens; full at 37 requests present, fine at 27.5 | the wall for lanes above about 52 |
| host pool on the prefill | 0.19M tokens of full KV per lane | 10.2M: 48 to 52 lanes; 13.0M at share 0.30: about 62 |
| aggregated reference | 43,552 at 115.5 on 4 chips | 1.60x; needs a faster decode kernel or another chip split |

## 7. Corrections to earlier statements

| statement | where | what the logs say |
|---|---|---|
| "The prefill is the bottleneck"; filling the decode needs the prefill 1.29x to 1.36x faster | journal 35, plan of 2026-12-03, the musespark-perf skill | true at 60 GB; at 76 GB the prefill idles 15% and the decode is at its cap 32% of the time |
| "The prefill computes about 10K tokens per second in every run" | journal 42, 43 | unscaled sums over sampled logs; scaled: 11.0K to 11.7K at 48 lanes with 60 GB, 7.4K with 76 GB |
| dense fp8 is worth 3.5% to 4% | my report of round 5 | that is its share of the tick; on the curve it is +0.5% to +0.8% |
| "Batches carry 3,382 of 4,096 tokens" | the skill, first version | 3.4K at 60 GB; 2.4K at the best point, where chunks shrink by design when little is pending |

## 8. What changed from version 2

| version 2 | version 2.1 | why |
|---|---|---|
| a lane has a fixed think time of 14.6 s | cycle = 20.83 + 0.775 x response | think time was fitted per run; across runs it went from 17 s to below zero |
| checks "within 3.3%" | within 3% at 32 to 48 lanes, 6% at 56 | the old checks took each run's think time as an input, so they tested the decode part only |
| decode step x 0.95: +3.2%; x 0.90: +6.2% | +2.5%; +4.8% | the slope 0.775 |
| TTFT -2 s: +2.5%; -4 s: +4.3% | landing -2 s: +2.5%; -4 s: +4.6% | about the same |
| 52 lanes: +3.2% | +3.5% to +4.0% | the slope 0.775 |
| "about 8 of the 10.4 s to first token are hand-over" | 7.7 s to landing; the release wait comes after it and delays only the client's stream | the decode log gives landing directly |
| the stage sum matches TTFT within 4% in nine runs | the decode queue and the release wait overlap; they do not add | first token = later of the two |
| H1, bootstrap and release consensus: +2% to +4% | F7 bootstrap: +1.3% to +2.4%; F6 release: TTFT only, about +0.5% | the release is not on the request's path |
| D1, tuned plan everywhere: +1% to +2% | F3: +0.5% to +0.9% | untuned sizes are 29% of decode time, measured |
| dense fp8: +0.5% to +1.0% | +0.5% to +0.8% | the slope 0.775 |
| H2, SP + TP prefill: step 4 of the order | not now | the owner's word |

The step of the prediction checklist that failed in version 2: the model was checked on a quantity it had been
given. The table of that version already showed the think time falling with load.

## 9. Reproduce

    python3 musespark-optimization/analysis/regime.py [logs directory] [--json out.json]   # tables of section 2
    python3 musespark-optimization/analysis/cycle_model.py                                  # sections 3 and 4
    python3 musespark-optimization/analysis/pfstats.py benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/<job>.p.txt.gz
    python3 musespark-optimization/analysis/dstats.py  benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/<job>.d.txt.gz

Standard library only. `regime.py` holds the headline numbers of each run, copied from the journal.
`cycle_model.py` reads `regime-2026-12-03.json`.

## 10. Verified and not verified

Verified on 2026-12-03:

- the tables of sections 2 and 3 are the output of the scripts on the logs at `27b9eadd`;
- the launch interval of a batch is its new tokens over the logged input throughput (`metrics_reporter.py`);
- the server awaits its first chunk before it returns the streaming response (`serving_chat.py`); the router
  awaits both servers before it streams (`mini_lb.py`); the prefill answers the client at the transfer's success
  (`disaggregation/prefill.py`);
- the next turn of a trajectory is dispatched a recorded delay after the live response returns, and trajectories
  have subagent streams with gated joins (`agentic_replay.py` of the bench client);
- `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS` is read on the decode branch; the megakernel sizes built in the best run are
  in its decode log;
- window share 0.45 and the 60 GB default are in `agentic.py`; the optimistic prefill is turned off for
  `pp_size > 1` in `serving_hook.py`; `enable_request_time_stats_logging` exists and logs `ReqTimeStats` lines.

Not verified:

- no timestamp confirms the release gating (F6) or the ring trip of the bootstrap (F7); both rest on code
  reading and on queue lengths;
- why the cycle line has the slope 0.775; the trace was not read;
- requests per second of the 76 GB runs (derived), within about 2%;
- the model beyond 32 to 52 lanes, caps 12 and 16;
- that the router in the P/D job is the prefill tree's `mini_lb.py` (its log lines are in the prefill pod's log);
- every "direct effect" of F6 to F8 and of section 4.5: none has a probe yet;
- the best point itself is one run.
