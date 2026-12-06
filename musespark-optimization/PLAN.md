# Muse Spark P/D on TPU7x: optimization plan, version 2.3

Written 2026-12-04 00:30 PST. Sources: the results the bench client published for 19 serving runs, the client's
per-request records and the complete prefill batch traces of 7 of them, all read from the job bucket
(`gs://cloud-devkit/jobs/<job>/`), and the saved server logs in this repo at `4b28813`. Code facts were read on
the fork `alisachen-google/sglang-torchtpu`, prefill branch `musespark-pd-prefill-wb` at `c4bc2118e1` (the
server log of `j-66dbfd95-3be7-4203-89ce` prints that commit), decode branch `musespark-pd-decode-mkv2` at
`bae77fb4ff`,
and on the bench client `SemiAnalysisAI/aiperf` at `754356e9`. Numbers in brackets are journal entries.

Version 2.3 replaces version 2.2 of two hours earlier (`4b28813`). An addendum of 03:00 PST has the first
measurements of its items on Anvil; it comes before section 1. A second addendum of 03:30 PST says what the
serving decode step contains and names the probe that splits it. Two corrections of 2026-12-06 come before both:
the addenda misjudged the decode step, and [DECODE.md](DECODE.md) has the measured picture. Version 2.2 misread the prefill batch trace:
its section on what the first pipeline stage does while requests wait, and the lever built on it, were wrong.
Section 9 lists what changed and why. The runs, the forecast check, the client model and the prediction model
of 2.2 stand.

## Correction, 2026-12-06 13:30 PST: the decode step, measured per program

The correction below was itself derived, not measured. Cloud Logging keeps the pods' whole logs, including the
runtime's line for every program launch and completion, and [DECODE.md](DECODE.md) (second version) reads the
decode step from them. What changes in the block below:

- "The decode pod is limited by its chips" is too strong. At the cap the device is idle or the step's first
  program waits for 10% to 14% of the time, and the duty cycle does not show it.
- "The hand-over of new requests does not lengthen a step" was read off medians. An admission leaves the device
  idle for 18 to 30 ms, and 6% to 30% of them are followed by a wait of 100 to 150 ms on average.
- The numbers: at 16 requests the verify program with the megakernel is 20.7 ms, the draft forward 2.9 ms, and
  the programs of a step 24.0 ms together. The mean step at the cap is 26.6 to 26.8 ms at 48 lanes and 27.8 at 56.
- The decode xprof it asks for is no longer needed for the split. DECODE.md section 10 asks for two one-variable
  runs and a host profile instead.

## Correction, 2026-12-06 04:50 PST: the decode step

[DECODE.md](DECODE.md) replaces what the two addenda below say about the decode step. In short:

- The decode pod is limited by its chips. Its TPU duty cycle reads the same as in runs whose traces show the
  device programs back to back, at every load.
- At 16 running requests the megakernel is about 21.8 ms of the 26.2 ms step (83%), not two thirds. Anvil's 17.2 ms
  was measured on synthetic weights whose routing was fitted at 48 rows; I used it for size at 64 rows.
- The other device work is small and known from two older traces: the draft model's forward about 2.2 ms, the
  rest about 1.4 ms. The hand-over of new requests does not lengthen a step: the same count costs the same at
  every load.
- So the stage split of the scheduler (addendum 2) no longer decides anything. The measurement that does is a
  decode xprof at 16 running requests on the current trees (DECODE.md section 8).
- C1's size and the other Anvil megakernel results are relative until Anvil's routing is matched to serving.

## Result, 2026-12-06 09:30 PST: B2 landed at +4.8%, B1 did nothing

Journal entry 68 ran both switches of section 8.2 at 48 lanes, cap 16, 76 GB (baseline: mean of four runs,
27,294 at 115.8, spread 1.7%):

| switch | job | tok/s per chip | p90 interactivity | first token | section 8.2 said |
|---|---|---|---|---|---|
| B2, `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` | `j-36374c3f-5861-4fb2-8fb8` | 28,610 (+4.8%) | 113.5 | 8.4 s | up to +1.7% |
| B1, `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1` | `j-a832f7c1-6894-4491-b229` | 26,978 (-1.2%) | 119.1 | 11.4 s | +0.8% to +1.9%, about +3% |
| both | `j-c10f4625-692a-4bf8-9321` | 27,591 (+1.1%) | 113.8 | 10.2 s | |

28,610 at 113.5 is the best point now (one run; repeats and the rest of the curve are in flight). My ceiling for
B2 was 2.8 times too low: I had sized the transfer at 1.3 s where P1 measures 2.2 to 2.7 s, and the model of
section 7 takes back too much through the decode queue (it gives +1.2% requests per second for a second saved
before the decode queue; this run gives +1.75%). The rows of section 7 for time saved before the decode queue
should be read about 1.4 times higher. [DECODE.md](DECODE.md) has the decode's state in these runs.

## Correction, 2026-12-06 07:40 PST: P1 was run, and section 5's split does not hold

Journal entry 66 has the per-request stage durations of `j-716c2628-d912-4270-b6c6` (P1 of section 8.1), medians
over 1,815 requests. Against the estimates of section 5 at the best point:

| | section 5 (estimate, mean) | measured (median, by uncached tokens) |
|---|---|---|
| bootstrap wait | 1.9 s | 1.8 to 2.0 s (2.7 s over 65K tokens) |
| prefill queue | 1.8 s | 0.3 to 0.6 s (32 s over 65K tokens); about 1.2 s weighted |
| prefill forward | 2.7 s | 4.9 to 7.2 s (13 s over 65K tokens); about 5.8 s weighted |
| transfer | about 1.3 s after the prefill | 2.2 to 4.3 s for the slowest stage, overlapping the forward |

The bootstrap wait holds. The forward is twice my estimate: a one-batch request takes about 15 ticks, not 8, so
the rule "a batch's launch is the trace line 8 batches earlier" was wrong. The queue is shorter by about as much.
The time that runs at the pipeline's pace is about 8.9 s, not 6.4 s. The model of section 7 takes the whole time
before the decode queue as one input, so its rows are not affected; the sizes of B1 and S1, which used the 6.4 s
and the 1.9 s, are.

## Addendum, 2026-12-04 03:00 PST: Anvil round 6

Four of the plan's items can be measured on Anvil. Round 6 ran them (sweep ids in the skill's
[anvil.md](../skills/musespark-perf/references/anvil.md)). Predictions were written before the run.

**Decode megakernel, device time of one step** (megakernel v2 plus KV write, all 62 layers, 4 rows per
request, synthetic weights with a routing bias, `sweeps/20261204-101425-4b35`):

| running requests | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| rows | 8 | 16 | 24 | 32 | 48 | 64 |
| 32K context, ms | 5.20 | 6.97 | 9.15 | 10.33 | 13.02 | 14.58 |
| 131K context, ms | 5.48 | 7.57 | 10.16 | 11.48 | 14.92 | 16.82 |
| 262K context, ms | 5.92 | 8.21 | 11.49 | 12.91 | 17.35 | 19.78 |
| step in the best serving run, ms | 7.9 | 10.7 | 12.7 | 16.7 | 22.0 | 26.4 |
| megakernel at 131K as a share of that step | 70% | 70% | 80% | 69% | 68% | 64% |

The serving step is running requests x accept length / generation throughput, medians over the decode log of
`j-39b8b5fc-9b80-4346-875c`. The 60 GB run of entry 24 gives the same steps within 0.9 ms.

- **A decode step in serving is longer than its megakernel by 2 to 3 ms at 2 requests and by 6.6 to 9.6 ms at
  the cap of 16** (the range is 262K to 131K of context). At 1 or 2 requests the difference cannot come from
  expert routing. Nobody has measured what fills it: the draft model's forward, sampling, and the scheduler's
  own work are the candidates. I had taken the megakernel for nearly the whole step (my forecast was 65% to
  100%, and 0.9 to 1.2 ms per request where the megakernel has 0.8).
- This is the largest unmeasured piece now. The step at the cap sets p90 interactivity, and by the model a step
  10% shorter is +4.5% throughput. A profile of the decode pod at 16 running requests is the next serving-side
  step. No size is predicted before it.
- **C1 measured:** the q4 plan on 24 and 48 rows shortens the megakernel by 5.0% to 6.7% at 24 rows and 3.9% to
  5.4% at 48 rows. Those rows are 25% of decode time and the megakernel about two thirds of a step, so the
  mean step falls about 0.8% and throughput about +0.4% (was +0.4% to +0.8%). Not refuted.
- C1's accuracy check is void: on 62 layers of random weights any rounding difference grows to order 1 (it
  reported 1.9 and 2.4). Round 7 repeats it on 6 layers with a self check. The same plan already serves 16, 32
  and 64 rows.

**Experts, W4A8 block 256 against the serving W4A16** (`sweeps/20261204-101423-0e8d`): faster at routing skew
0.5, 0.7 and 1.0 by 0.9% to 3.2% as measured, 3.7% to 6.6% without a copy the serving kernel would not have.
That is 0.65 to 3.4 ms of a 246 ms tick: under +0.2% on the curve, and it changes numerics. Settled, not pursued.

**One prefill stage on sglang's ModelRunner** (for the dense fp8 patch and the small ops): did not run. The
compilers stopped in the stock expert kernel, which asks for the chip kind, and the runners could not resolve a
topology for one rank. Both have a one-line fix in round 7. The dense patch has still never run on a TPU.

## Addendum 2, 2026-12-04 03:30 PST: what the serving step contains, and the probe that splits it

Read on the decode branch at `bae77fb4ff`: the code that writes the `Decode batch` line, and the scheduler's
stage timer.

- **The "step in the best serving run" of the table above is wall time per decode forward.** The line is
  written every `decode_log_interval` forwards. Its throughput is the tokens generated since the previous line
  over the wall time since the previous line. So that step holds the forward (draft model, megakernel,
  sampling) and everything else the decode pod's loop did in between: receiving requests, the hand-over
  queues, forming the batch, processing results. The running count on the line is the batch at that moment, so
  the medians per count are smeared over neighbouring counts.
- **The part the megakernel does not explain has a fourth candidate:** taking in handed-over requests on the
  same loop. At the best point that is 1.45 requests per second, each with about 149K tokens of KV.
- **The split needs no code change.** With `enable_metrics` (the Muse configs set it) each engine exports
  `sglang:scheduler_stage_seconds_total`: wall time of the scheduler loop by stage, in the label `category`
  (`recv_requests`, `process_input_requests`, `process_queue`, `get_next_batch_to_run`, `run_batch`,
  `process_batch_result`, `idle`, `other`). The stages exclude each other and add up to the loop's wall time.
  On the decode loop the hand-over intake is `process_queue`. Two copies of the decode engine's `/metrics`,
  one before and one after the replay, give each stage's share.
- **Why no run has it:** the bench container's wrapper reads `/metrics` on port 8000. That is the router, which
  has no `sglang:` series, so every bench log says `SGLANG c<n>: verify=0 gen=0 prompt=0 cached=0`. The
  engines serve on port 30000, and the decode pod is server pod 1 (`NUM_PREFILL` is 1).
- **Change for the next run**, in the bench wrapper around the replay call (`$1` is the result directory, which
  the job uploads):

  ```bash
  D="http://${JS_NAME}-sglang-server-0-1.${JS_NAME}:30000/metrics"
  mkdir -p "$1"; curl -sf "$D" > "$1/decode_metrics_before.txt" || true
  _orig_run_agentic_replay "$@"
  rc=$?
  curl -sf "$D" > "$1/decode_metrics_after.txt" || true
  ```

  Not verified: that the bench pod reaches port 30000 of the decode pod (the router reaches it by the same
  name), and what the counter shows on a TPU decode pod. Nobody has read it there.
- **How to read it.** If `run_batch` plus `process_batch_result` are about two thirds of the wall time, the
  megakernel is nearly the whole forward and the rest is the loop's own work: intake and scheduling are the
  lever. If they are nearly all of the wall time, the missing part is inside the forward (draft model,
  sampling), and the next step is a device profile of the decode pod (`SGLANG_TPU_ENABLE_PROFILE_AUTO=1`). No
  gain is predicted before the split.

**Round 7 on Anvil** (prepared, not run): the one-stage bench with its two fixes; the megakernel with named
regions at 12 and 16 requests; C1's output check on 6 layers with a self check; and an A/B of
`SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS=64`, the one decode knob the kernel reads and the pod leaves unset
(default 0). That knob touches only the chunk loops of the global layers: about 3.0 ms of 16.8 ms at 131K of
context, read from round 6's context slope. Ceiling about +1% (those loops 20% faster). The author ships it
off, so I give a gain 30% odds. Unknown until measured.

**C1 waits for its output check.** `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS=16,24,32,48,64` goes into a serving run
after round 7's check on 6 layers.

**Dashboards.** A point joins a curve when its job carries the curve's sheet tag. A cdk guide lists
`cdk job tag|untag <job> tag1,tag2` for a job that already exists. Not tried here.

## 1. Answer first

1. **More lanes do not raise the curve.** 52 lanes gave 26,860 tok/s per chip at p90 interactivity 111.0. That is
   under the 48-lane point on both axes. Version 2.1 predicted +3.5% to +4.0% for it.
2. **Why it was wrong.** Requests per second rose 3.7%, as the model said. Tokens per request fell 4.5% (148.8K
   input tokens at 48 lanes, 142.0K at 52). The model works in requests per second and I multiplied by a fixed
   number of tokens.
3. **48 lanes is the peak of this configuration**, and the best point is now two runs: 27,219 at 115.2
   (`j-39b8b5fc-9b80-4346-875c`) and 27,031 at 117.1 (`j-8f160f96-a4e0-4de6-933a`).
4. **Where the 10.4 s to the first token go at the best point:** about 3.6 s before the request's first batch is
   launched (1.9 s of bootstrap wait, 1.8 s of prefill queue), 2.7 s in the prefill pipeline, about 1.3 s until
   its KV is on the decode, 0.9 s in the decode queue, 1.8 s until the client sees a token.
5. **About 6.4 of those seconds run at the pace of the prefill pipeline's iterations:** the bootstrap wait, the
   queue and the pipeline itself. An iteration takes 271 ms on average and a batch needs 8 of them.
6. **What a saved second is worth** (model, 48 lanes): 1 s less before the decode queue is +1.3%, 2 s is +2.4%,
   3 s is +3.5%. A decode step 5% shorter is +2.4%.
7. **Two switches in the serving tree aim at these seconds and were never run in this pairing:** a buffered
   hand-off between the pipeline stages, and a KV hand-off that overlaps the prefill. What they give is unknown
   until a short run. Their ceilings are about +3% and about +1.7%.
8. **What is sized without new code is about +1%** (two settings). With code: the bootstrap wait is up to +2.3%,
   a decode step 10% shorter is +4.5%. The decode pod at cap 16 gives at most +19.5% if it never idles.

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

A lane replays one tree at a time. More lanes start more trees in the hour (61 at 32 lanes, 107 at 56) and
each gets fewer requests (67, then 45). The main conversation's context shrinks from 203K to 160K tokens. So
requests per second gained by adding lanes do not turn into tokens per second. Which of two things shrinks the
context is not checked: later trees of the dataset being smaller, or trees being younger when the hour ends.

## 5. Where the time before the first token goes

Method: `stagejoin.py` joins the client's per-request records to the prefill's batch trace. The trace has one
line per batch on each of the 8 pipeline stages and is complete, unlike the sampled server log. A trace line is
written when a stage has processed a batch's result, and it shows each request's state at that moment, not the
chunk the batch computed; the script's docstring has the details, and version 2.2 got this wrong (section 9).
All requests of the seven runs were matched. Output:
[analysis/stagejoin-2026-12-03.txt](analysis/stagejoin-2026-12-03.txt). All seven runs have the 76 GB pool and
cap 16.

| lanes | job | first token | send to first batch done, mean (median) | before the launch (estimate) | launch to first batch done | further batches | prefill complete to first token |
|---|---|---|---|---|---|---|---|
| 32 | `j-678ab24b-0c38-4654-a820` | 6.14 | 3.57 (2.95) | 1.57 | 1.98 | 0.37 | 2.20 |
| 40 | `j-ac1ad226-ea02-41ad-808a` | 7.22 | 3.99 (3.47) | 1.79 | 2.10 | 0.37 | 2.86 |
| 44 | `j-9eb44374-88b3-46aa-b712` | 8.90 | 5.10 (4.24) | 2.74 | 2.27 | 0.44 | 3.36 |
| 48 | `j-39b8b5fc-9b80-4346-875c` | 10.38 | 5.91 (4.65) | 3.63 | 2.29 | 0.44 | 4.03 |
| 48 | `j-8f160f96-a4e0-4de6-933a` | 10.92 | 6.30 (4.76) | 3.80 | 2.31 | 0.47 | 4.16 |
| 52 | `j-66dbfd95-3be7-4203-89ce` | 13.31 | 7.75 (5.29) | 5.50 | 2.36 | 0.54 | 5.02 |
| 56 | `j-285b8d6e-d404-47d8-8b7d` | 23.06 | 15.62 (8.27) | 13.82 | 2.50 | 0.95 | 6.49 |

Seconds per request, means.

- **First batch done** is measured: stage 0 has processed the result of the request's first batch.
- **Before the launch** and **launch to first batch done** are an estimate. In a busy pipeline stage 0 launches
  batch i right after it has processed batch i - 8, so the launch of a request's first batch is taken as the
  line 8 batches earlier. 76% to 89% of the requests have 8 batches without a gap before theirs; the estimate
  is for those.
- **Prefill complete to first token** runs from the request's last batch to the client's first token. It holds
  the KV transfer, the decode queue and the start of the stream.

The estimate has an independent check. The prefill logs its queue lengths with every batch; divided by requests
per second they are seconds per request (`regime.py`, from the sampled server log):

| lanes | before the launch, trace estimate | bootstrap wait + prefill queue, log counters | difference |
|---|---|---|---|
| 32 | 1.57 | 0.98 + 0.53 = 1.51 | +4.0% |
| 40 | 1.79 | 1.29 + 0.54 = 1.83 | -2.2% |
| 48 (best) | 3.63 | 1.88 + 1.83 = 3.71 | -2.2% |
| 56 | 13.82 | 5.66 + 7.41 = 13.07 | +5.7% |

The chain at the best point: 3.6 s before the launch (bootstrap 1.9 s, prefill queue 1.8 s), 2.3 s for the first
batch through the 8 stages, 0.4 s for the further batches, KV on the decode at 7.7 s (decode log), 0.9 s of
decode queue, first token at the client at 10.4 s. The decode log and the client disagree by 3% on the response
time, and at 56 lanes the decode log puts the landing 0.8 s before the trace's prefill completion. So the
transfer step, about 1.3 s here, is good to about 0.5 s.

The tokens a request needs computed are not in the trace. Two sources agree on them at the best point: 5,084
per request from the server log's `#new-token`, 5,021 from the client's usage (prompt minus cache read). With
the 60 GB pool they do not agree: 8,697 to 8,835 by the log against 4,711 to 4,740 by the usage. There the
prefill recomputed context that the usage counts as read from cache, and that is what the 76 GB pool removed.

### 5.1 The pace of the prefill pipeline

| lanes | batches per second | batches per request | one-batch requests | gaps over 1.5 s | interval, mean (median) | 8 intervals | uncached tokens per request |
|---|---|---|---|---|---|---|---|
| 32 | 3.18 | 2.79 | 33% | 23% | 250 (161) ms | 2.05 s | 4,394 |
| 40 | 3.28 | 2.49 | 38% | 18% | 256 (179) ms | 2.07 s | 4,461 |
| 44 | 3.19 | 2.33 | 43% | 16% | 270 (203) ms | 2.17 s | 4,864 |
| 48 | 3.24 | 2.21 | 47% | 14% | 271 (212) ms | 2.17 s | 5,021 |
| 48 | 3.16 | 2.17 | 47% | 16% | 273 (211) ms | 2.17 s | 4,990 |
| 52 | 3.25 | 2.15 | 52% | 11% | 277 (227) ms | 2.22 s | 5,456 |
| 56 | 3.13 | 2.33 | 58% | 10% | 291 (253) ms | 2.35 s | 6,828 |

Stage 0 over the timed hour. An interval is the time between two batches; gaps over 1.5 s are counted apart.

- The pipeline works through about 3.2 batches per second at every load. Under light load a request is cut into
  more and smaller batches: 2.8 batches per request at 32 lanes, 2.2 at 48. The scheduler does that on purpose
  (`pp_chunk_scheduler.py`, `pending_step_limit`).
- A batch takes 8 intervals from its launch to its result: 2.0 to 2.4 s at every load.
- The bootstrap wait is about as long as those 8 intervals: 1.0 s at 32 lanes, 1.9 s at the best point, 4.7 s
  in the run with 8192-token chunks, whose iterations are 1.8 times as long (`j-dfacb535-0e51-4248-bbc6`).
  The code agrees on the list of bootstrapped requests stage by stage, with the pipeline's iterations, before a
  request may enter the queue (`scheduler_pp_mixin.py`, `event_loop_pp_disagg_prefill`). No timestamp confirms
  that this is the whole wait.
- So about 6.4 s of a request's path at the best point run at the pace of the iterations: 1.9 s of bootstrap
  wait, 1.8 s of queue, 2.7 s in the pipeline.
- The stages hand activations on in lockstep: every device launches one collective permute per round, and a
  round lasts as long as the slowest forward in flight (`pp_wave.py`, and the tree's README). The journal put
  that loss at 1.31x over a timed hour [33] and at 1.10x by another fit [39], both with the 60 GB pool.

### 5.2 The start of the stream

The client's first token comes 1.8 s after the request has left the decode queue. Its first chunk carries a
burst: 54 chunks on average arrive at once at the best point, 1.03 s of decode output, and 78% of the responses
have their second token within 2 ms of the first (`reqstats.py`). The code says why (verified for version 2.1):
the router opens the client's stream only when both servers have answered, and the prefill answers at its
release, which follows the transfer by another round of agreement between the stages.

Opening the stream earlier would lower the reported time to first token by 1.0 to 1.8 s. It is not a lever for
the curve. Interactivity is measured from the first token to the end, so the burst makes responses look faster
today and the reported interactivity would fall without it. Throughput would gain only through short responses
that today end at the release; version 2.1 put that at about +0.5%, unmeasured.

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

## 8. What can be done, easiest first

Throughput is against the best point. "Odds" is my estimate that the direct effect appears at the stated size.
None of these has been run. A structural change has no predicted size here until its probe is read: it has a
ceiling and a probe.

### 8.1 Free

**P1, per-request stage timings.** `"enable_request_time_stats_logging": true` in `MUSE_PD_ARGS_JSON` of both
roles, and `ReqTimeStats` added to the collector's pattern. Each line has one request's bootstrap, queue,
forward and transfer durations. It changes nothing; it turns the estimates of section 5 into measurements. Do it
on every run from now on.

### 8.2 Switches that exist in the serving tree and were never run in this pairing

| # | switch | what it changes | ceiling | probe |
|---|---|---|---|---|
| B1 | `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1` on the prefill | stages hand on point to point; a stage waits only for its own input | iterations 1.10x to 1.31x shorter: +0.8% to +1.9%, about +3% if the queue shrinks faster | one 600 s run: does it start; interval between batches |
| B2 | `SGLANG_RAIDEN_PIPELINE_STAGE_PARTS=1` on the prefill (or `..._EARLY_CLOSE=1`) | each stage ships its KV once its own forwards of the last chunk are done | the 1.3 s between prefill completion and landing: up to +1.7% | one 600 s run: does it start; last batch to first token |

- **B1.** The journal lists a buffered hand-off as needing "a transport torch_tpu does not have" [27]. The tree
  has one (`sglang_tpu/pp_buffered.py`, off by default, in the tree since before the first run of this
  journal). It needs torch_tpu 0.2.0 and libtpu 0.0.50 or later; the image of the runs has torch_tpu
  0.2.1.dev20261028201649 and libtpu 0.0.50. A start-up self-test fails fast if the transport does not work.
  It reserves hand-off buffers out of the device KV budget. It is not supported with DP attention or prefill
  context parallelism; neither is on here. The P/D prefill loop has code paths for it.
  The ceiling takes the journal's two lockstep estimates [33, 39] on the 6.4 s of section 5.1. Those were
  measured with the 60 GB pool, so they give the direction and a rough size, not more. Refuted if the mean
  interval between batches at 48 lanes stays above 250 ms (271 ms today).
- **B2.** By default the closing transfer moves after the prefill finishes (the Raiden README of the tree).
  Three opt-in modes overlap it with the prefill: `SGLANG_RAIDEN_PIPELINE_EARLY_PARTS` (pages that are final
  before the prefill ends), `..._STAGE_PARTS` (each stage's layers once its forwards of the final chunk
  complete) and `..._EARLY_CLOSE` (needs `pp_async_batch_depth` 1; not together with stage parts). They are set
  on the prefill; the decode has `SGLANG_RAIDEN_PIPELINE_COORD_WORKERS`. Both branches define them. Stage
  groups other than the first need a tpu-sync planner that accepts any subset of ranks (same README); whether
  the image's wheel does is not checked. Refuted if "last batch done to first token" at 48 lanes stays above
  3.6 s (4.03 s today).
- Both are 600 s smoke runs first. A 600 s run has a cold cache and is not a curve point.
- B1 also shortens the bootstrap wait and the queue if they follow the iterations as section 5.1 reads them.

### 8.3 Settings with a sized effect

| # | lever | direct effect | throughput | how to read it | odds |
|---|---|---|---|---|---|
| C1 | tuned 4-token plan on 24 and 48 rows too | megakernel -5% at those rows (measured on Anvil), mean step about -0.8% | about +0.4% | step time at 6 and 9 to 12 running requests | measured on the kernel; not served |
| C2 | window share of the prefill's host pool 0.45 to 0.30 | about 400 fewer recomputed tokens per request | under +0.6% | cache read share above 96.8% | 40% |
| C3 | cap 14 or 18 | moves along the curve | -1.7% at 126, +0.8% at 106 | the published point | a curve point |

- **C1**: `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS=16,24,32,48,64` in the decode's environment (the switch is on the decode
  branch, `muse_megakernel_v2/ops.py`). The microbench gave 1.03x at 24 rows and 1.075x at 48 [25]; outputs were
  not compared there. p90 does not move because the 64-row plan is already tuned. Refuted if the step at 10 to 12
  running requests falls by less than 3%.
- **C2**: `SGLANG_HICACHE_SWA_HOST_FRACTION=0.30` with the session cache off and
  `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST=1` on the prefill, as in entry 14. The size comes from the usage's
  cache read: it is 0.74 points under the theoretical hit at 48 lanes and 0.46 to 0.48 points at 32 and 40.
  The pool itself cannot grow: 80 GB failed two starts in three [35, 48, 51].

C1 and C2 together are about +1%. One serving run cannot show that; read each on its own stage.

### 8.4 Needs code in the fork

| # | lever | direct effect | throughput | basis | odds |
|---|---|---|---|---|---|
| S1 | agree on bootstrapped requests without waiting for the pipeline's iterations | up to 1.9 s less before the launch | up to +2.3% | section 5.1: the wait follows the iteration time; code reading | unknown until P1 |
| S2 | megakernel step at long context | step -5% or -10% | +2.4% or +4.5%, p90 121 or 128 | the model | the megakernel author's area |

- **S1** is scheduler work in the pipeline loop, and the request lists must stay identical on all stages. P1
  says how much of the 1.9 s is this agreement; it refutes S1 if the bootstrap time does not follow the
  iteration time. The server turns the optimistic prefill, which would start a request before its bootstrap
  ends, off for a pipeline prefill (`serving_hook.py`).

### 8.5 Prefill kernels, behind the accuracy gate

Dense projections in fp8 (patch in the skill, never run on TPU): the prefill iteration falls 2.2% to 3.3% (Anvil
round 5). On the 6.4 s of section 5.1 that is 0.14 to 0.21 s, +0.2% to +0.3%, and up to +0.7% if the queue
shrinks faster than the iteration. The small-op and expert items are smaller. No accuracy run has been done:
[accuracy-gate.md](accuracy-gate.md).

### 8.6 Not gains, and not now

| lever | status |
|---|---|
| more lanes | measured: 52 lanes is under 48 on both axes, 44 lanes is under too |
| open the client's stream earlier | first token 1.0 to 1.8 s sooner, reported interactivity lower (section 5.2) |
| SP + TP megakernel prefill as the prefill pod | not now: the owner's word, 2026-12-03 |
| decode KV pages reserved when the prefill completes | matters from 56 lanes on, which is past the peak |
| attention redesign | paper only |

### 8.7 Order

1. P1 on every run. Free.
2. B1: a 600 s run with the switch on the prefill. If it starts and the interval falls, a full hour at 48 lanes.
3. B2: the same, on its own.
4. C1 on one run, read on the decode step table.
5. Show section 5.1 to the fork's owner. S1 is their call.
6. Parked: C2, the kernel items.

The gains do not add: every one of them moves the decode closer to its cap. As a size check, the model gives
+5.9% for 4 s less before the decode queue together with a decode step 2% shorter.

### 8.8 Ceilings

| bound | value |
|---|---|
| decode at cap 16, never idle | 1,853 tok/s of output, 32.5K tok/s per chip (+19.5%) |
| decode KV pool | 6.72M tokens, full at 56 lanes |
| aggregated reference | 43,552 at 115.5 on 4 chips: 1.60x, out of this pairing's reach |

## 9. What changed

### 9.1 From version 2.2: the batch trace was misread

A trace line is written when a stage has processed a batch's result, and each entry is the request's state at
that moment. A request with chunks still in flight therefore shows its newest chunk on the lines of its older
batches. Version 2.2 took those repeated entries for empty iterations.

| version 2.2 | version 2.3 | why |
|---|---|---|
| an iteration that repeats a chunk is filler; stage 0 launches new chunks 32% of the time | every line is a real batch; gaps over 1.5 s are 14% of the time | the repeats are a request's newest chunk on the lines of its older batches |
| 47% of the requests get a "zero-length pass" and nothing computed | 47% of the requests are done in one batch | the line with end == prefix is a request's last batch |
| the trace says 2,214 new tokens per request; the log's 5,052 and the client's 5,021 are wrong | the trace does not hold token counts; the log and the client agree and stand | the trace shows states, not chunks |
| the saved prefill log is a biased sample | no sign of bias: its queue lengths match the trace within 6% in four runs | the "66% of the tokens" was a share of a wrong total |
| 5.9 s before a request first appears in a batch | 5.9 s until its first batch is done; 3.6 s before the launch | the line is written when the batch is done |
| S1, launch waiting requests while stage 0 "has nothing new": up to +3.5% | dropped | there is no such idle time |
| the bootstrap wait of version 2.1 replaced by S1; "no 8-iteration floor" | back: 1.9 s, up to +2.3% (the new S1) | trace lines are batches, not loop iterations |
| buffered hand-off: "no such transport" | B1: the tree has it behind a switch | read `pp_buffered.py` and the tree's README |
| dense fp8: +0.2% to +0.3% | +0.2% to +0.7% | the queue may shrink faster than the iteration |

What went wrong in 2.2: I read a new file by its header and not by the code that writes it. Its numbers
contradicted two sources that agreed with each other, the server log and the client. I threw those two out
instead of doubting the new reading, and wrote the lesson down the wrong way round.

### 9.2 From version 2.1, still valid

| version 2.1 | now | why |
|---|---|---|
| F1, 52 lanes: +3.5% to +4.0% | refuted: -1.0% against the two 48-lane runs, p90 111 | tokens per request fall with lanes |
| "the largest item is more lanes" | 48 lanes is the peak | measured |
| cycle = 20.83 + 0.775 x response | 20.90 + 0.733 x response | fitted on the client's response time, not the decode log's |
| requests per second of the 76 GB runs derived (best: 1.463) | measured (1.454) | read from the bench log |
| bootstrap 1.9 s, prefill queue 1.8 s, launch to landing 4.0 s | the same, now with a second source | the trace estimate gives 3.6 s before the launch, 2.7 s in the pipeline |
| F8, 4 ticks beyond the request's compute | the transfer after the prefill, about 1.3 s: B2 | launch to landing 4.0 s less 2.7 s in the pipeline |
| F6, stream start: about 2 s, +0.5% | 1.0 to 1.8 s, and not a curve gain | measured burst; interactivity is first token to end |
| F2, pool share: 0 to +0.5% | C2: under +0.6% | sized on the cache read gap |
| F3, tuned plan: +0.5% to +0.9% | C1: +0.4% to +0.8% | the new slope |
| configuration alone: +4% to +5% | about +1% sized, two switches unknown | F1 gone; B1 and B2 found |
| "the best point is one run" | two runs, 0.7% apart | the repeat |

The steps of the prediction checklist that failed in version 2.1: "convert a component saving into the end
metric" (the model gave requests per second and I quoted tokens per second, although my own table had tokens per
request falling from 166K at 32 lanes to 149K at 48). And outside the list: I wrote that the three finished
runs could not be read from here. I had not tried. They are in the job bucket.

## 10. Reproduce

    A=musespark-optimization/analysis
    python3 $A/fetch_results.py --json runs.json <job id> ...            # section 2 (needs read access to the bucket)
    python3 $A/reqstats.py "<label>" <lanes> profile_export.jsonl          # section 4
    python3 $A/stagejoin.py "<label>" profile_export.jsonl prefill-batches-*.tsv   # section 5
    python3 $A/regime.py [logs directory] --json regime.json               # sections 5 and 6
    python3 $A/cycle_model.py                                              # section 7

Standard library only. The per-request records and the batch traces are not in this repo (36 MB and 5 MB per
run); `fetch_results.py` names their paths in the bucket. `runs-2026-12-03.json` is the client's result of each
run with the decode cap, the pool size and a note added by hand. A note that starts with `new` marks a run read
after the cycle line was first fitted; `cycle_model.py` keeps those out of the fit.

## 11. Verified and not verified

Verified on 2026-12-03 and 2026-12-04:

- every number in sections 2 to 7 is the output of the scripts named there;
- the three new runs finished with exit code 0, and their recipes differ from the best run's only in the lane
  count (`recipe.yaml` in the bucket);
- the trace line and the server log's `Prefill batch` line are written at the end of
  `process_batch_result_disagg_prefill` (`disaggregation/prefill.py`, `metrics_reporter.py`), with the live
  request objects;
- two checks of the trace reading, over the seven runs: 2 of 34,528 requests have fewer batches than their
  uncached tokens need at 4,096 per batch, and no first token comes before its request's last batch;
- the wait before the launch from the trace and from the log's queue lengths agree within 6% in four runs;
- the switches of section 8.2 are defined in `sglang_tpu/envs.py` of the prefill branch (the three Raiden ones
  also on the decode branch), are off by default, and are not set in the runs' recipes or in `agentic.py`;
  `pp_buffered.py` states its version requirement, and a server log of `j-66dbfd95-3be7-4203-89ce` lists the
  image's packages;
- the pipeline prefill loop agrees on bootstrapped requests stage by stage before they enter the waiting queue
  (`scheduler_pp_mixin.py`);
- the code facts of version 2.1 that are still used: the router waits for both servers before it streams, the
  next turn is dispatched a recorded delay after the live response, `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS` and
  `enable_request_time_stats_logging` exist.

Not verified:

- that B1 or B2 starts in this pairing, and anything about their effect;
- that the bootstrap wait is the agreement between the stages and nothing else (section 5.1);
- the launch times: the trace has none, section 5 estimates them;
- the transfer step: two sources that disagree by about 0.5 s;
- why tokens per request fall with the lane count (later trees in the dataset being smaller, or trees being
  younger when the hour ends);
- that the bench pod's and the server pod's clocks agree. The smallest waits are 0.01 to 0.2 s, so the offset
  is small;
- the model away from the best point: its checks cover 32 to 56 lanes with each run's own time before the
  decode queue as an input, and caps 12 and 16;
- the decode-side numbers for the three new runs: their server logs are not saved in this repo;
- every "direct effect" in section 8: none has been run.
