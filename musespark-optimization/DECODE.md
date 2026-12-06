# Muse Spark P/D decode: where a step goes and what can move it

Written 2026-12-06 04:50 PST. Sources: the saved decode logs of 19 serving runs
([logs](../benchmarks/2026-12-01-musespark-pd-perf-analysis/logs)), two decode xprofs in the job bucket
(`j-9324ce54-9c1c-48e8-8dc5` and `j-01fbc592-e567-4046-b51b`, write-back tree of 2026-12-01, megakernel v1,
8-token verify), the TPU metrics Cloud Monitoring keeps for the server pods, Anvil round 6, and the code of the
decode branch `musespark-pd-decode-mkv2` at `bae77fb4ff`. Nothing here was run for this document: no serving job
and no Anvil sweep. Scripts and outputs are in [analysis/](analysis/).

**A request to whoever submits cdk jobs is in section 8.** It is one 600 s job.

## 1. Answer first

1. **The decode pod is limited by its chips, not by the host.** Its TPU duty cycle reads the same as in runs
   whose traces show the device programs back to back (section 5). At most a few percent of a step is idle.
2. **At 16 running requests a step is 26.2 ms: megakernel about 21.8 ms (83%), draft model forward about 2.2 ms
   (9%), the rest of the verify program 0.9 ms, the draft KV write 0.25 ms, small ops 0.2 ms.** The megakernel
   figure is by subtraction; the others are scaled from the two older traces.
3. **This corrects the two addenda of [PLAN.md](PLAN.md).** They said the megakernel is two thirds of a step and
   that 6.6 to 9.6 ms at the cap were unmeasured, with the hand-over of new requests as one candidate. The
   megakernel is the unmeasured part: in serving it takes about 27% longer at 64 rows than Anvil measured.
4. **Anvil's megakernel times are low, more so at large batches** (ratio 1.05 to 1.27, section 6). Its results
   on megakernel switches are relative until its routing is matched to serving at 16 requests.
5. **No untried switch with a large effect was found on the decode.** The decode already runs the tuning of the
   aggregated AgentX submission. What is left is small switches and kernel work (section 7).
6. **Acceptance is pinned in these runs** (the golden acceptance length of the verify width), so nothing that
   changes draft quality or the acceptance rule moves the curve.

## 2. Step time by running requests

`stepfit.py` over 19,441 logged steps of the 19 runs with megakernel v2 and 4-token verify. A step is running
requests x accept length / generation throughput of a `Decode batch` line.

| running requests | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| megakernel rows | 8 | 8 | 16 | 16 | 24 | 24 | 32 | 32 |
| step, median ms | 8.06 | 8.39 | 9.40 | 10.70 | 12.51 | 13.76 | 15.08 | 16.59 |

| running requests | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| megakernel rows | 48 | 48 | 48 | 48 | 64 | 64 | 64 | 64 |
| step, median ms | 18.45 | 19.73 | 20.92 | 22.05 | 23.28 | 24.38 | 25.27 | 26.18 |

- The megakernel is built for 8, 16, 24, 32, 48 and 64 rows (`Muse megakernel built` lines). 13 to 15 requests
  run the 16-request program.
- The step grows by 1.0 to 1.3 ms per request also inside one row size. Rows are padded, requests are not.
- **The same count costs the same at every load.** At 8 requests the median is 16.2 to 17.0 ms in the runs with
  32, 40, 44, 48, 52, 56 and 64 lanes; at 16 requests 25.5 to 26.9 ms. Requests arrive 1.06 to 1.50 times a
  second in those runs. So taking in handed-over requests does not lengthen a step.
- At the best point (`j-39b8b5fc-9b80-4346-875c`) the decode spends 57% of its time in 64-row steps, 18% in
  48-row steps and 25% in smaller ones. 8% of the rows it computes are padding.

## 3. What runs in a step

Read in `sglang_tpu/experimental/speculative/base_spec_worker.py` (the worker the Muse configs select). One step
is: pick the verify rows, run the draft model over one block per request, run the target over the block (the
megakernel, then the head), accept, write the target's features into the draft's KV. Each is a compiled program
or a few small ops. The scheduler launches the next step while the last result is still being processed.

## 4. Device time of each part, from two traces

`xstep.py` on rank 0 of the two decode xprofs. Both are from the write-back tree of 2026-12-01 with megakernel
v1 and 8-token verify, so the megakernel line is not today's. The other lines are the same code path.

| per step, ms | 6 requests, 48 rows | 20 requests, 160 rows |
|---|---|---|
| step period | 23.26 | 56.0 |
| inside programs | 23.18 | 55.7 |
| megakernel op | 20.14 | 49.2 |
| rest of the verify program (head, one all-reduce, KV write) | 0.95 | 2.1 |
| draft model forward | 1.94 | 3.95 |
| draft KV write | 0.20 | 0.46 |
| small ops | 0.15 | 0.3 |

- The device ran back to back in both: 0.08 ms and 0.3 ms per step between programs.
- The draft forward is about 830 small ops per step at 6 requests: 5 attention ops (0.65 ms together), 30 fp8
  linears (0.29 ms), about 70 fusions, about 170 copies, and small all-reduces. The verify program is 51 ops.
- Linear in block tokens between the two points: draft forward 1.1 ms + 0.018 per token, rest of the verify
  program 0.5 + 0.010 per row, draft KV write 0.1 + 0.002 per token. At 16 requests of 4 rows: 2.2, 1.1 and
  0.25 ms. Two points only, and request count and tokens move together in them.

## 5. Is the device busy?

Cloud Monitoring, `kubernetes.io/container/accelerator/duty_cycle` of the decode pod, mean of its 4 chips over
the timed hour (`dutycycle.py`):

| job | decode | duty cycle |
|---|---|---|
| `j-be59f085-239e-4acf-98f2` | megakernel v1, 8-token, 2026-12-01 | 45.7 |
| `j-34b0a5ca-fd81-474f-b7df` | same | 45.4 |
| `j-82c7b424-645e-4c96-8a30` | same | 44.0 |
| `j-d6a71b96-588d-4c8c-9cd1` | same | 45.9 |
| `j-54fbc7c0-2b0c-4c92-905d` | megakernel v2, 4-token, 32 lanes | 43.3 |
| `j-678ab24b-0c38-4654-a820` | megakernel v2, 32 lanes | 44.0 |
| `j-ac1ad226-ea02-41ad-808a` | megakernel v2, 40 lanes | 44.3 |
| `j-39b8b5fc-9b80-4346-875c` | megakernel v2, 48 lanes, the best point | 43.6 |
| `j-ab30f38f-a8e9-4724-a40e` | megakernel v2, 48 lanes, cap 12 | 44.7 |
| `j-285b8d6e-d404-47d8-8b7d` | megakernel v2, 56 lanes, overloaded | 41.5 |

- The traces of section 4 come from the tree and day of the first four rows and show the device back to back.
  So about 45 is what a decode pod reads when its device never waits. In the idle minutes before a profile
  capture the same metric reads 0 to 6.
- Today's runs read 43.3 to 44.7 at every load, 3% under that. A host share that grew with the batch would
  show as a fall from 32 to 48 lanes. There is none.
- Not verified: what exactly the metric counts. The two kernels could differ in it. A trace of the current tree
  settles it (section 8).

## 6. The megakernel in serving against Anvil

Megakernel in serving = 0.97 x step minus the other device work of section 4. Anvil = megakernel v2 plus KV
write, device time, synthetic weights with a routing bias, 149K of context per request (round 6).

| running requests | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| serving, about, ms | 6.1 | 8.1 | 10.9 | 13.4 | 18.3 | 21.8 |
| Anvil, ms | 5.6 | 7.6 | 10.3 | 11.6 | 15.2 | 17.2 |
| ratio | 1.10 | 1.07 | 1.05 | 1.15 | 1.20 | 1.27 |

- The journal already found that a microbenchmark with synthetic weights does not reproduce the experts' share
  [6d]. Anvil's bias was fitted so that 48 rows touch about 100 experts per layer. The 6-request trace has 94
  expert runs per layer at 48 rows, so the fit holds there. Whether it holds at 16 requests is not known.
- Other candidates for the gap: the mix of contexts (Anvil gives every request the same), and sustained load.
- I used Anvil's number for size at a batch it was not fitted for. That was the mistake behind the addenda.

## 7. What can move the step

Throughput is from the model of PLAN.md section 7: a step 10% shorter is +4.5% and p90 interactivity 128.

| lever | what is known | size | state |
|---|---|---|---|
| megakernel at 48 and 64 rows | 83% of the step; its split is not measured on v2 | the bulk | needs the trace of section 8; kernel work is its author's |
| tuned 4-token plan on 24 and 48 rows (C1) | megakernel 5% faster there on Anvil; outputs differ from the served plan (worst row 1.8 and 2.2 on 6 layers, round 7) | about +0.4% | waits for round 8's yardstick or the author's word |
| per-layer hoist of the global chunk loops | v2 ships it off (journal 6c); Anvil round 7: +0.4% and 0.0% at 48 and 64 rows | none | closed |
| draft model forward | 2.2 ms of 26.2 at 16 requests, about 65 small ops | ceiling about +3.8% if it cost nothing | needs code; not started |
| own programs for 13 to 15 requests | they run the 16-request program | under +0.3% | not worth the compile time |
| verify width | per token at 16 requests with the golden lengths: 3 rows 8.86 ms, 4 rows 8.59, 5 rows 8.72 | none expected | closed on paper: 4 and 5 are within 2%, and only 4 has the tuned plan |
| acceptance rule, draft quality | acceptance is pinned to the golden length | none | closed |
| host path, hand-over of new requests | sections 2 and 5 | under 3% | closed |
| cap 14 at 48 lanes | model: 26.8K at p90 126, above the 44-lane point | a curve point | one serving run |

The prefill work of journal entries 64 and 65 brings requests to the decode sooner. The decode then sits at its
cap more often, and the step at the cap is what limits it.

### Runs of 2026-12-06 with the decode unchanged

Three more runs of the best point's configuration finished (prefill-side diagnostics and one prefill switch, journal
64 and 65; results read from the job bucket):

| job | prefill change | tok/s per chip | p90 interactivity | first token, s |
|---|---|---|---|---|
| `j-d46d71ad-aba5-43a0-854a` | none (a debug line) | 27,487 | 116.5 | 10.04 |
| `j-99a80b70-f515-466f-be1a` | chunk sharing from 1,024 tokens | 27,374 | 113.8 | 10.13 |
| `j-716c2628-d912-4270-b6c6` | per-request stage durations logged | 27,440 | 114.4 | 10.12 |

- With the two earlier runs (27,219 and 27,031) the same configuration spans 27,031 to 27,487: 1.7%. p90
  interactivity spans 113.8 to 117.1.
- So a decode switch worth under about 1% cannot be read on one published point. Read it on the decode log's
  step table at the request counts it changes (C1: 5 to 6 and 9 to 12 requests).
- Chunk sharing did not move the time to the first token, and the throughput did not move either.

## 8. Next measurements

**Serving, one job (needs cdk):** a decode xprof at 16 running requests on the trees of the best point. The
journal has the command under "Decode xprof at batch B": cap 16, `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS` 16,
`MUSE_PROFILE_SKIP_DECODE` 40, `SGLANG_TPU_PROFILE_AUTO_STEPS` 10, `SGLANG_TPU_MK_TRACE_REGIONS` 1, 600 s. Read
rank 0 with `python3 musespark-optimization/analysis/xstep.py <trace.xplane.pb>` and with `xregion.py`.

| question | expected | if not |
|---|---|---|
| megakernel op at 64 rows | about 21.8 ms (Anvil: 17.2) | near 17: the step has device work this document missed |
| idle between programs | under 1 ms of 26 | several ms: the host path is back on the list |
| draft forward | about 2.2 ms | |
| experts against attention inside the megakernel | not known | this decides where kernel work goes |
| expert runs per layer at 64 rows | not known | Anvil's routing bias is refitted to it |

**Anvil round 7** ran on 2026-12-06 (results in the skill's
[anvil.md](../skills/musespark-perf/references/anvil.md)): the hoist changes nothing; the megakernel repeats
round 6 within 0.3%; the named regions were not recorded; the q4 plan's outputs differ from the served plan's
by 1.8 to 2.2 in the worst row on 6 layers; the one-stage prefill bench failed a third time and is dropped.

**Anvil round 8** (prepared, 3 sweeps, not run): the megakernel with uniform routing and with half the fitted
bias at 12 and 16 requests, to see how far routing moves it (serving reads about 21.8 ms at 16 requests, Anvil
16.85); and the q4 plan against no q4 plan at 16 and 32 rows, where the pod already serves it, as the yardstick
for the 1.8 to 2.2.

## 9. Verified and not verified

- Verified by reading data: sections 2, 4 and 5. By reading code: section 3, the pinned acceptance
  (`agentic.py`, `agentx.py`: `SGLANG_SIMULATE_ACC_LEN`, `GOLDEN_AL`), the row sizes.
- Derived, not measured: the megakernel in serving (section 6), the split at 16 requests (section 1), the
  verify-width comparison (it uses that split and Anvil's dependence on rows).
- Not verified: what the duty cycle counts; that the draft and verify programs of the decode branch match the
  write-back tree of 2026-12-01; the tuned plan's outputs on 24 and 48 rows.
