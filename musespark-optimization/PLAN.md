# Muse Spark P/D on TPU7x: optimization plan, version 2.2

Written 2026-12-03 23:10 PST. Sources: the results the bench client published for 19 serving runs, the client's
per-request records and the complete prefill batch traces of 7 of them, all read from the job bucket
(`gs://cloud-devkit/jobs/<job>/`), and the saved server logs in this repo at `23582e2`. Code facts were read on
the fork `alisachen-google/sglang-torchtpu`, prefill branch `musespark-pd-prefill-wb` at `c4bc2118e1`, decode
branch `musespark-pd-decode-mkv2` at `bae77fb4ff`, and on the bench client `SemiAnalysisAI/aiperf` at `754356e9`.
Numbers in brackets are journal entries.

Version 2.2 replaces version 2.1 of the same evening (`23582e2`). Three runs that 2.1 forecast are in, and its
largest item was wrong. Section 3 scores the forecasts, section 9 lists every statement that changed.

## 1. Answer first

1. **More lanes do not raise the curve.** 52 lanes gave 26,860 tok/s per chip at p90 interactivity 111.0. That is
   under the 48-lane point on both axes. Version 2.1 predicted +3.5% to +4.0% for it.
2. **Why it was wrong.** Requests per second rose 3.7%, as the model said. Tokens per request fell 4.5%. More
   lanes start more conversation trees in the hour (98 at 48 lanes, 105 at 52), and a younger tree has a shorter
   context. The model works in requests per second and I multiplied by a fixed number of tokens.
3. **48 lanes is the peak of this configuration**, and the best point is now two runs: 27,219 at 115.2
   (`j-39b8b5fc-9b80-4346-875c`) and 27,031 at 117.1 (`j-8f160f96-a4e0-4de6-933a`).
4. **Where the 10.4 s to the first token go at the best point:** 5.9 s before the request first appears in a
   prefill batch, 1.8 s until its KV is on the decode, 0.9 s in the decode queue, 1.8 s until the client sees a
   token (1.0 s of that is a held stream start).
5. **The 5.9 s are mostly not prefill work.** While a request waits, the first pipeline stage launches new chunks
   for 2.3 s and launches nothing new for 3.3 s. Over the hour it launches new chunks 32% of the time. For 60% of
   the hour it launches nothing new while a request sent more than a second ago is waiting. The cause is not
   identified.
6. **What a saved second is worth** (model, 48 lanes): 1 s less before the decode queue is +1.3%, 2 s is +2.4%,
   3 s is +3.5%. A decode step 5% shorter is +2.4%.
7. **What is left without new code is about +1%**, below what one serving run resolves. Larger gains need code:
   the wait before the first launch (up to +3.5%) and the decode step (10% shorter is +4.5%). The decode pod at
   cap 16 gives at most +19.5% if it never idles.

## 2. The runs

Every number is what the bench client published at the end of the run (`fetch_results.py`), all with exit code 0.
Response is the client's mean end-to-end latency.

| lanes | cap | pool GB | job | tok/s per chip | p90 interactivity | req/s | response s | first token s | input tokens | cache read / theoretical % | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 16 | 60 | `j-54fbc7c0-2b0c-4c92-905d` | 23,635 | 158.1 | 1.132 | 10.40 | 6.04 | 166.1K | 97.31 / 97.82 |  |
| 32 | 16 | 76 | `j-678ab24b-0c38-4654-a820` | 23,549 | 160.8 | 1.130 | 10.51 | 6.14 | 165.7K | 97.35 / 97.81 |  |
| 40 | 16 | 60 | `j-50a7f18f-c144-4bde-86be` | 25,435 | 126.0 | 1.306 | 13.09 | 7.15 | 154.8K | 97.11 / 97.60 |  |
| 40 | 16 | 76 | `j-ac1ad226-ea02-41ad-808a` | 25,401 | 127.4 | 1.307 | 13.11 | 7.22 | 154.4K | 97.11 / 97.59 |  |
| 44 | 16 | 76 | `j-9eb44374-88b3-46aa-b712` | 25,842 | 125.4 | 1.356 | 14.83 | 8.90 | 151.4K | 96.79 / 97.43 | read after 2.1 |
| 48 | 16 | 60 | `j-4c05d489-6ae1-4509-8618` | 24,864 | 114.7 | 1.334 | 20.79 | 14.89 | 148.1K | 96.81 / 97.43 |  |
| 48 | 16 | 60 | `j-c649ee1a-8f33-4fcc-b91a` | 24,645 | 113.0 | 1.318 | 21.01 | 15.07 | 148.6K | 96.83 / 97.45 |  |
| 48 | 16 | 60 | `j-69503ee3-6cb6-4268-b1c1` | 23,945 | 119.0 | 1.269 | 22.19 | 16.70 | 150.0K | 96.84 / 97.49 |  |
| 48 | 16 | 60 | `j-dfacb535-0e51-4248-bbc6` | 22,406 | 151.3 | 1.189 | 25.07 | 21.01 | 149.9K | 96.76 / 97.48 | 8192-token chunks |
| 48 | 16 | 76 | `j-39b8b5fc-9b80-4346-875c` | 27,219 | 115.2 | 1.454 | 17.01 | 10.38 | 148.8K | 96.62 / 97.36 | best |
| 48 | 16 | 76 | `j-8f160f96-a4e0-4de6-933a` | 27,031 | 117.1 | 1.444 | 17.33 | 10.92 | 148.8K | 96.65 / 97.37 | repeat of best; read after 2.1 |
| 48 | 12 | 76 | `j-ab30f38f-a8e9-4724-a40e` | 26,276 | 131.0 | 1.404 | 18.10 | 11.85 | 148.7K | 96.70 / 97.38 |  |
| 52 | 16 | 76 | `j-66dbfd95-3be7-4203-89ce` | 26,860 | 111.0 | 1.503 | 20.34 | 13.31 | 142.0K | 96.16 / 97.17 | read after 2.1 |
| 56 | 16 | 76 | `j-285b8d6e-d404-47d8-8b7d` | 24,123 | 103.7 | 1.331 | 30.42 | 23.06 | 144.0K | 95.26 / 97.14 |  |
| 56 | 12 | 76 | `j-4967494a-3222-4f62-be98` | 23,134 | 119.8 | 1.280 | 32.07 | 25.16 | 143.5K | 95.35 / 97.14 | read after 2.1 |
| 64 | 16 | 60 | `j-041e1c17-468c-4726-91db` | 14,366 | 146.9 | 0.826 | 75.11 | 70.62 | 138.2K | 94.09 / 97.00 |  |
| 64 | 16 | 76 | `j-d8759f2f-6015-4ebb-b469` | 18,476 | 111.5 | 1.064 | 54.95 | 48.97 | 138.0K | 92.38 / 96.95 | read after 2.1 |
| 64 | 12 | 76 | `j-24e00b01-c1c0-4996-9523` | 18,268 | 125.0 | 1.074 | 53.38 | 47.23 | 135.0K | 92.18 / 96.83 | read after 2.1 |
| 64 | 16 | 80 | `j-c0c11280-f7ff-46e6-97bc` | 19,839 | 105.6 | 1.156 | 49.92 | 43.16 | 136.3K | 93.01 / 96.79 |  |

- Tokens per request depend on the lane count, not on speed: the seven runs at 48 lanes have 148.1K to 150.0K
  input tokens per request.
- Two runs at the best point differ by 0.7% in throughput. Three runs at 48 lanes with 60 GB differ by 3.8% [33].
- The 44-lane and 52-lane runs have the configuration of the best run except for the lane count: their
  `recipe.yaml` differs only there.

## 3. Forecasts of version 2.1 against the results

The forecasts were written before the runs were read.

| run | forecast | measured | verdict |
|---|---|---|---|
| repeat of the best point `j-8f160f96-a4e0-4de6-933a` | 26.8K to 27.2K at 115 | 27,031 at 117.1 | inside |
| 44 lanes `j-9eb44374-88b3-46aa-b712` | 25.6K to 26.5K at 119 to 123 | 25,842 at 125.4 | throughput inside, p90 2.4 above |
| 52 lanes `j-66dbfd95-3be7-4203-89ce` | 27.6K to 28.3K if the host pool holds | 26,860 at 111.0 | missed by 2.7% |

The 52-lane forecast had a second branch, "26.5K to 26.9K if the pool overflows". The result lands in it, but the
pool did not overflow by that forecast's own test (tokens not read from cache under 6K per request: 5,456). The
branch that applied is the one that missed.

What the model got right at 52 lanes: requests per second. It said +3.5% to +4.0%; measured is +3.7% against the
mean of the two 48-lane runs (1.503 against 1.449). That match is partly luck. The response time was 20.3 s, not
the 17 to 17.5 s the forecast assumed, and the cycle line is 3.5% off at this point.

## 4. The client

### 4.1 The cycle line

    cycle = lanes / requests per second = 20.90 + 0.733 x response

Both sides are measured by the client. The line was fitted on the 11 runs with 32 to 56 lanes that version 2.1
knew. The six runs read afterwards are within 3.5% of it (mean 1.8%). Refitted on all 15 runs with 32 to 56 lanes
it is 21.19 + 0.712 x response, and leaving one run out moves the slope between 0.697 and 0.732.

The slope has a second, independent measurement in the per-request records (`reqstats.py`):

| lanes | trees started | requests per tree | input tokens per request | main / flat / subagent input | idle lane time per request | busy tree time / sum of latencies | leading burst |
|---|---|---|---|---|---|---|---|
| 32 | 61 | 67 | 165.7K | 203K / 228K / 63K | 19.11 s | 0.877 | 0.60 s |
| 40 | 78 | 61 | 154.4K | 189K / 206K / 61K | 19.20 s | 0.870 | 0.83 s |
| 44 | 90 | 55 | 151.4K | 173K / 261K / 56K | 19.67 s | 0.862 | 0.95 s |
| 48 | 98 | 54 | 148.8K | 166K / 296K / 52K | 19.04 s | 0.821 | 1.03 s |
| 48 | 98 | 53 | 148.8K | 166K / 297K / 52K | 19.01 s | 0.823 | 1.07 s |
| 52 | 105 | 52 | 142.0K | 161K / 294K / 49K | 18.29 s | 0.803 | 1.06 s |
| 56 | 107 | 45 | 144.0K | 160K / 300K / 49K | 18.44 s | 0.778 | 1.01 s |

- A lane is idle 18.3 to 19.7 s per request at every load. That is the 20.9 s of the line.
- Requests of one tree overlap, and more so when responses are slow: the time a tree has a request in flight is
  0.88 of the summed latencies at 32 lanes and 0.78 at 56. Per request it is 9.2 s at a latency of 10.5 s and
  23.7 s at 30.4 s: 0.73 s per second of latency. That is the slope.

### 4.2 Tokens per request

A lane replays one tree at a time, and an hour is not enough to finish the trees. More lanes start more trees
(61 at 32 lanes, 107 at 56) and each gets fewer requests (67, then 45). The main conversation's context shrinks
from 203K to 160K tokens. So requests per second gained by adding lanes do not turn into tokens per second.

## 5. Where the time before the first token goes

Method: `stagejoin.py` joins the client's per-request records to the prefill's batch trace. The trace has one
line per batch on each of the 8 pipeline stages and is complete, unlike the sampled server log. All requests of
the seven runs were matched. Output: [analysis/stagejoin-2026-12-03.txt](analysis/stagejoin-2026-12-03.txt).
All seven runs have the 76 GB pool and cap 16.

| lanes | job | first token | send to first appearance, mean (median) | appearance to first token | zero-length pass to first token | requests with a zero-length pass only | new tokens per request |
|---|---|---|---|---|---|---|---|
| 32 | `j-678ab24b-0c38-4654-a820` | 6.14 | 3.57 (2.95) | 2.56 | 2.19 | 33% | 1,537 |
| 40 | `j-ac1ad226-ea02-41ad-808a` | 7.22 | 3.99 (3.47) | 3.23 | 2.85 | 38% | 1,630 |
| 44 | `j-9eb44374-88b3-46aa-b712` | 8.90 | 5.12 (4.25) | 3.78 | 3.35 | 42% | 2,005 |
| 48 | `j-39b8b5fc-9b80-4346-875c` | 10.38 | 5.92 (4.66) | 4.46 | 4.02 | 47% | 2,214 |
| 48 | `j-8f160f96-a4e0-4de6-933a` | 10.92 | 6.31 (4.76) | 4.61 | 4.15 | 47% | 2,143 |
| 52 | `j-66dbfd95-3be7-4203-89ce` | 13.31 | 7.77 (5.31) | 5.54 | 5.00 | 51% | 2,785 |
| 56 | `j-285b8d6e-d404-47d8-8b7d` | 23.06 | 15.67 (8.31) | 7.39 | 6.41 | 58% | 4,519 |

Seconds per request, means. "First appearance" is the first time stage 0 lists the request in a batch.

At the best point the chain is: 5.92 s to the first appearance (trace and client), 7.71 s until the KV is on the
decode (decode log), 0.86 s of decode queue (decode log), first token at 10.38 s (client). The decode log and the
client disagree by 3% on the response time, so the two middle steps are good to about 0.5 s.

### 5.1 What stage 0 does while requests wait

| lanes | launching new chunks | nothing new | not iterating | nothing launched while a request has waited over 1 s | wait per request: launching / nothing new / not iterating | one iteration, stage 0 to last stage |
|---|---|---|---|---|---|---|
| 32 | 18% | 58% | 23% | 52% | 0.88 / 1.84 / 0.41 s | 1.20 s |
| 40 | 23% | 59% | 18% | 59% | 1.08 / 2.08 / 0.42 s | 1.33 s |
| 44 | 28% | 56% | 16% | 60% | 1.71 / 2.46 / 0.54 s | 1.53 s |
| 48 | 32% | 54% | 14% | 60% | 2.31 / 2.71 / 0.56 s | 1.61 s |
| 48 | 31% | 53% | 16% | 60% | 2.44 / 2.79 / 0.67 s | 1.65 s |
| 52 | 40% | 49% | 11% | 54% | 3.79 / 3.04 / 0.57 s | 1.75 s |
| 56 | 53% | 37% | 10% | 43% | 9.71 / 4.61 / 1.01 s | 1.94 s |

Shares are of the timed hour on stage 0. An iteration "launches" when it lists a chunk that the iteration before
did not. "Not iterating" is a gap of more than 1.5 s. The fifth column is the share of the hour in which stage 0
launched nothing new although a request sent more than 1 s earlier had not appeared yet.

- Even at 32 lanes, where stage 0 launches new chunks 18% of the time, a request waits 3.6 s to appear.
- An iteration that repeats a chunk never launches a new one: 1 case in 36,480 such iterations over the seven
  runs. A request's last chunk is listed again for up to 7 more iterations, then once more with nothing left to
  compute (the "zero-length pass").
- A repeat takes as long as a launch of the same size. At the best point an iteration that only repeats a chunk
  of up to 256, up to 1,024 or more than 1,024 tokens takes 146, 185 or 237 ms (medians). One that launches such
  a chunk takes 128, 174 or 236 ms.
- 33% to 58% of the requests have only that zero-length pass: the batch trace shows nothing computed for them.
  They wait as long as the others (5.8 s at the best point).

What I do not know:

- Why stage 0 holds requests back. Three things in the code could: the list of bootstrapped requests is agreed
  stage by stage with the pipeline's iterations before a request may enter the queue (`scheduler_pp_mixin.py`,
  `event_loop_pp_disagg_prefill`); the scheduler keeps one chunked request at a time (`scheduler.py`,
  `_get_new_batch_prefill_raw`); and the repeat rule above. I have not ranked them. There is no fixed floor of 8
  iterations in the data: of the requests sent while the pipeline was iterating, 20% appear in fewer at 32 lanes
  and 7% at the best point.
- Whether a repeated iteration runs the kernels again or only waits for the later stages. Either way it takes a
  full tick.
- Why the trace shows fewer computed tokens than the client's usage numbers: 2,214 new tokens per request by the
  trace against 5,021 prompt tokens not read from cache by the usage, at the best point. The usage's cache read at
  one turn is the previous turn's prompt length rounded down to 256 in the conversations I checked. The prefill's
  cached prefix is longer than that. I have not found where the difference is counted.

### 5.2 The start of the stream

The client's first chunk carries a burst: 54 chunks on average arrive at once at the best point, 1.03 s of decode
output. 78% of the responses have their second token within 2 ms of the first. The code says why (version 2.1,
verified there): the router opens the client's stream only when both servers have answered, and the prefill
answers at its release.

Opening the stream earlier would lower the reported time to first token by about 1.0 s. It would not raise the
curve. Interactivity is measured from the first token to the end, so the burst makes responses look faster today.
Without it the reported interactivity falls. This is not a lever for the curve.

## 6. The decode pod

From the saved decode logs (`regime.py`), time-weighted. They agree with the client's totals within 3%.

| run | running | at the cap | output tok/s | output at the cap | queue s | KV pool, mean / p90 |
|---|---|---|---|---|---|---|
| 32 lanes, 76 GB | 5.6 | 3% | 1,175 | 1,908 | 0.0 | 0.30 / 0.49 |
| 40 lanes, 76 GB | 8.9 | 14% | 1,420 | 1,890 | 0.3 | 0.45 / 0.66 |
| 48 lanes, 76 GB (best) | 11.5 | 32% | 1,550 | 1,853 | 0.9 | 0.60 / 0.84 |
| 48 lanes, 76 GB, cap 12 | 9.7 | 53% | 1,474 | 1,675 | 2.9 | 0.60 / 0.83 |
| 56 lanes, 76 GB | 11.5 | 46% | 1,512 | 1,888 | 3.3 | 0.75 / 0.98 |

- p90 interactivity is the rate at the cap: 115.2 where the output at the cap is 1,853 / 16 = 115.8 per request.
- The KV pool is 6.72M tokens and is full at 56 lanes.
- The megakernel's tuned 4-token plan is on at 16, 32 and 64 rows only [19]. The decode spends 29% of its time
  on the untuned sizes (8 rows 4%, 24 rows 7%, 48 rows 18%). Part of that mapping is inferred from the kept log.

## 7. The model

[analysis/cycle_model.py](analysis/cycle_model.py), output in
[analysis/cycle_model-2026-12-03.txt](analysis/cycle_model-2026-12-03.txt).

    cycle = 20.90 + 0.733 x response                                  the client, section 4.1
    response = P + decode queue + decode time                         P = everything before the decode queue
    decode time = K_D x step(running),  step = 8.5 + 1.18 x running ms [24],  running = requests per s x decode time
    decode queue = a function of the decode's load, in two forms      one constant each, fitted on the best run

At the best point the response of 17.01 s is P 8.27 + decode queue 0.86 + decode 7.88. P is an input: the model
does not predict the prefill side. It gives requests per second. Tokens per request are taken at 48 lanes, so it
says nothing about another lane count.

Checks (inputs per run: lanes, cap, P; the rest is global): within 3.4% at 32 to 48 lanes, +5.4% at 56 lanes
where the decode pool is full, +4% to +6% at 64 lanes.

| change at the best point | throughput | range | tok/s per chip | p90 interactivity |
|---|---|---|---|---|
| time before the decode queue -0.5 s | +0.6% | +0.6 to +0.7 | 27.4K | 115 |
| -1 s | +1.3% | +1.2 to +1.4 | 27.6K | 115 |
| -2 s | +2.4% | +2.2 to +2.6 | 27.9K | 115 |
| -3 s | +3.5% | +3.2 to +3.8 | 28.2K | 115 |
| -4 s | +4.4% | +4.0 to +4.9 | 28.4K | 115 |
| decode step x 0.98 | +1.0% | +0.9 to +1.1 | 27.5K | 118 |
| decode step x 0.95 | +2.4% | +2.3 to +2.6 | 27.9K | 121 |
| decode step x 0.90 | +4.5% | +4.3 to +4.8 | 28.5K | 128 |
| cap 14 | -1.7% | -2.2 to -1.2 | 26.8K | 126 |
| cap 18 | +0.8% | +0.6 to +1.0 | 27.4K | 106 |
| -2 s and decode step x 0.98 | +3.7% | +3.5 to +3.8 | 28.2K | 118 |

A saved second is worth less than its share of the cycle because the decode queue grows as lanes cycle faster:
in the -2 s row the decode queue goes from 0.9 s to 1.4 to 1.6 s. A prediction under 2% is below the model's error
and below the spread of one serving run. It can only be confirmed on the stage it changes.

## 8. What can be done

Throughput is against the best point. "Odds" is my estimate that the direct effect appears at the stated size.
None of these has been run.

### 8.1 Configuration only

| # | lever | direct effect | throughput | how to read it | odds |
|---|---|---|---|---|---|
| C1 | tuned 4-token plan on 24 and 48 rows too | mean decode step -0.9% to -1.7% | +0.4% to +0.8% | step time at 10 to 12 running requests | 60% |
| C2 | window share of the prefill's host pool 0.45 to 0.30 | about 400 fewer recomputed tokens per request | under +0.4% | cache read share above 96.8% | 40% |
| C3 | cap 14 or 18 | moves along the curve | -1.7% at 126, +0.8% at 106 | the published point | a curve point |
| P1 | per-request stage timings | none: it splits the 5.9 s of section 5 | | `ReqTimeStats` lines | |

- **C1**: `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS=16,24,32,48,64` in the decode's environment (the switch is on the decode
  branch, `muse_megakernel_v2/ops.py`). The microbench gave 1.03x at 24 rows and 1.075x at 48 [25]; outputs were
  not compared there. p90 does not move because the 64-row plan is already tuned. Refuted if the step at 10 to 12
  running requests falls by less than 3%.
- **C2**: `SGLANG_HICACHE_SWA_HOST_FRACTION=0.30` with the session cache off and
  `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST=1` on the prefill, as in entry 14. The size comes from the usage's
  cache read: it is 0.74 points under the theoretical hit at 48 lanes and 0.46 to 0.48 points at 32 and 40.
- **P1**: `"enable_request_time_stats_logging": true` in `MUSE_PD_ARGS_JSON` of both roles, and `ReqTimeStats`
  added to the collector's pattern. Costs nothing. Do it on every run from now on.

Together C1 and C2 are about +1%. One serving run cannot show that.

### 8.2 Needs code in the fork

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| S1 | launch waiting requests when stage 0 has nothing new | up to 3.3 s less before the first appearance | up to +3.5% | section 5.1, measured; the model | unknown until P1 |
| S2 | megakernel step at long context | step -5% or -10% | +2.4% or +4.5%, p90 121 or 128 | the model | the megakernel author's area |

- **S1** is the largest item with a measured basis. The 3.3 s is an upper bound: some of it is time a request
  needs before it may be launched. P1 says how much, and it refutes S1 if requests are not launchable during
  that time. This is scheduler work in the pipeline loop, and the request lists must stay identical on all
  stages. It replaces F7 and F8 of version 2.1.

### 8.3 Prefill kernels, behind the accuracy gate

Dense projections in fp8 (patch in the skill, never run on TPU): the prefill tick falls 2.2% to 3.3% (Anvil
round 5). At most 7 s of a request's path run at the pace of the tick, so that is at most 0.15 to 0.23 s:
+0.2% to +0.3%.
The small-op and expert items are smaller. No accuracy run has been done: [accuracy-gate.md](accuracy-gate.md).

### 8.4 Not gains, and not now

| lever | status |
|---|---|
| more lanes | measured: 52 lanes is under 48 on both axes, 44 lanes is under too |
| open the client's stream earlier | first token 1.0 s sooner, reported interactivity lower (section 5.2) |
| SP + TP megakernel prefill as the prefill pod | not now: the owner's word, 2026-12-03 |
| buffered hand-off between stages | torch_tpu has no such transport [27] |
| decode KV pages reserved when the prefill completes | needs the optimistic prefill, off for a pipeline prefill |
| attention redesign | paper only |

### 8.5 Order

1. P1 on every run. Free, and S1 cannot be sized without it.
2. C1 on one run, read on the decode step table.
3. Show section 5.1 to the fork's owner. S1 is their call.
4. Parked: C2, the kernel items.

### 8.6 Ceilings

| bound | value |
|---|---|
| decode at cap 16, never idle | 1,853 tok/s of output, 32.5K tok/s per chip (+19.5%) |
| decode KV pool | 6.72M tokens, full at 56 lanes |
| aggregated reference | 43,552 at 115.5 on 4 chips: 1.60x, out of this pairing's reach |

## 9. What changed from version 2.1

| version 2.1 | version 2.2 | why |
|---|---|---|
| F1, 52 lanes: +3.5% to +4.0% | refuted: -1.0% against the two 48-lane runs, p90 111 | tokens per request fall with lanes |
| "the largest item is more lanes" | 48 lanes is the peak | measured |
| cycle = 20.83 + 0.775 x response | 20.90 + 0.733 x response | fitted on the client's response time, not the decode log's |
| requests per second of the 76 GB runs derived (best: 1.463) | measured (1.454) | read from the bench log |
| bootstrap 1.9 s, prefill queue 1.8 s, launch to landing 4.0 s | 5.9 s to the first appearance, 1.8 s to landing | complete trace instead of the sampled log |
| the prefill computes 5,052 tokens per request, idle 15% | 2,214 by the trace; not iterating 14%, launching new chunks 32% | the kept log lines are 40% of the batches and 66% of the tokens |
| F7, bootstrap ring trip: +1.3% to +2.4% | S1: up to +3.5%, cause open | no 8-iteration floor in the trace |
| F8, 4 ticks beyond the request's compute | dropped | one iteration crosses the 8 stages in 1.6 s |
| F6, stream start: about 2 s, +0.5% | 1.0 s, and not a curve gain | measured burst; interactivity is first token to end |
| F2, pool share: 0 to +0.5% | C2: under +0.4% | sized on the cache read gap |
| F3, tuned plan: +0.5% to +0.9% | C1: +0.4% to +0.8% | the new slope |
| dense fp8: +0.5% to +0.8% | +0.2% to +0.3% | the new slope and stage times |
| configuration alone: +4% to +5% | about +1% | F1 gone |
| "the best point is one run" | two runs, 0.7% apart | the repeat |

Which steps of the prediction checklist failed in version 2.1:

- "Convert a component saving into the end metric." The model gave requests per second and I quoted tokens per
  second. My own table already had tokens per request falling from 166K at 32 lanes to 149K at 48.
- "Check a model only on quantities it was not given." The log-based 5,052 tokens per request matched the
  client's 5,021, and I took that as confirmation. Both were wrong for the same quantity.
- Outside the list: I wrote that the three finished runs could not be read from here. I had not tried. They are
  in the job bucket.

## 10. Reproduce

    A=musespark-optimization/analysis
    python3 $A/fetch_results.py --json runs.json <job id> ...            # section 2 (needs read access to the bucket)
    python3 $A/reqstats.py "<label>" <lanes> profile_export.jsonl          # section 4
    python3 $A/stagejoin.py "<label>" profile_export.jsonl prefill-batches-*.tsv   # section 5
    python3 $A/regime.py [logs directory] --json regime.json               # section 6
    python3 $A/cycle_model.py                                              # section 7

Standard library only. The per-request records and the batch traces are not in this repo (36 MB and 5 MB per
run); `fetch_results.py` names their paths in the bucket. `runs-2026-12-03.json` is the client's result of each
run with the decode cap, the pool size and a note added by hand. A note that starts with `new` marks a run read
after the cycle line was first fitted; `cycle_model.py` keeps those out of the fit.

## 11. Verified and not verified

Verified on 2026-12-03:

- every number in sections 2 to 7 is the output of the scripts named there;
- the three new runs finished with exit code 0, and their recipes differ from the best run's only in the lane
  count (`recipe.yaml` in the bucket);
- the trace line is written once per prefill batch with the wall time, the iteration and each request's range
  (`metrics_reporter.py`, `_trace_prefill_batch`); the 8 files of a run list the same batches 1.2 to 1.9 s
  apart from first to last, and I take them as the 8 pipeline stages;
- the pipeline prefill loop agrees on bootstrapped requests stage by stage before they enter the waiting queue
  (`scheduler_pp_mixin.py`);
- the code facts of version 2.1 that are still used: the router waits for both servers before it streams, the
  next turn is dispatched a recorded delay after the live response, `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS` and
  `enable_request_time_stats_logging` exist.

Not verified:

- why requests wait while stage 0 launches nothing new (section 5.1);
- whether a repeated iteration runs the kernels again, and what the zero-length pass does;
- why the trace and the usage disagree on the tokens a request needs computed;
- that the bench pod's and the server pod's clocks agree. The smallest waits are 0.03 to 0.2 s and two first
  tokens in 34,528 precede their zero-length pass, so the offset is small;
- the model away from the best point: its checks cover 32 to 56 lanes with each run's own P as an input, and caps
  12 and 16;
- the decode-side numbers for the three new runs: their server logs are not saved in this repo;
- every "direct effect" in section 8: none has been run.
