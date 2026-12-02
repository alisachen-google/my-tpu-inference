# Muse Spark aggregated serving on TPU7x: headroom against the VR200 curve

Date: 2026-12-02. Status: analysis from existing artifacts only; no new jobs were run.

- TPU datapoint: `j-efba50e6-8112-4bd1-8628` (4 chips, aggregated, TP8, megakernel v2 for decode and prefill,
  4-token DFLASH verify, 20 running requests, concurrency 32, image `muse-submission-dcc5fd2f60`).
- VR200 curve: the six jobs tagged `musespark-vr200-nov19-curve`, of which `j-4fa4fabd-6846-4796-83b2` is the
  point nearest in interactivity. They are published InferenceX targets (recipe `musespark-gpu-target`), not runs
  of ours.

## 1. Bottom line

- At matched p90 interactivity (about 115 to 120 tok/s) VR200 delivers **3.8x** the tokens per accelerator and
  **4.5x** the requests per accelerator. The 4.5x is the honest number: the TPU run's requests carry 18% more
  input tokens, which inflates its tok/s.
- At matched throughput per accelerator (about 44K to 47K tok/s) VR200 runs at p90 interactivity 568 against 115.5:
  **4.9x**.
- On the TPU the four chips spend an estimated **61% to 74% of the timed window in decode steps** and the rest in
  prefill. Decode is the first lever, and inside it the cost that grows with each running request.
- The levers that can be named today are projected at **about 1.9x together**. That closes less than half of the
  4.5x (in log terms). The remaining 2.3x has no identified source in this analysis.

## 2. The points

Throughput is tokens (input + output) per second per accelerator; interactivity is `1000 / p90 TPOT`.

| Job | System | Accel. | Conc. | tok/s per accel. | p90 interactivity | mean TTFT | req/s per accel. |
|---|---|---|---|---|---|---|---|
| `j-efba50e6-8112-4bd1-8628` | TPU7x aggregated, `dcc5fd2f60` | 4 | 32 | 43,552 | 115.5 | 6.05 s | 0.263 |
| `j-82f61031-8bb7-43a5-8db6` | TPU7x aggregated, `9cfa4dfcd0` | 4 | 22 | 36,574 | 137.0 | 1.92 s | 0.225 |
| `j-72cb29f9-b637-4a27-9160` | TPU7x aggregated, `9cfa4dfcd0` | 4 | 16 | 27,353 | 188.2 | 1.53 s | 0.177 |
| `j-2f7cd364-c537-4cef-a91c` | TPU7x aggregated, `9cfa4dfcd0` | 4 | 10 | 17,731 | 293.2 | 1.14 s | 0.108 |
| `j-4fa4fabd-6846-4796-83b2` | VR200 disagg, 1 decode TP4 | 8 | 264 | 165,142 | 120.3 | 5.69 s | 1.178 |
| `j-84cb3796-437c-43bc-b52b` | VR200 disagg, 3 decode TP8 | 40 | 576 | 92,457 | 277.8 | 2.76 s | 0.628 |
| `j-6e299cce-f997-49d4-a380` | VR200 disagg, 4 decode TP8 | 44 | 474 | 73,532 | 400.0 | 2.24 s | 0.498 |
| `j-62699785-5f45-47eb-b3de` | VR200 disagg, 5 decode TP8 | 48 | 334 | 46,985 | 568.2 | 3.51 s | 0.319 |
| `j-008f93e2-b6fc-45a0-a780` | VR200 aggregated TP8 | 8 | 8 | 9,108 | 1,136.4 | 1.02 s | 0.052 |
| `j-078c0a1e-3c4c-4f6a-94e3` | VR200 aggregated TP8 | 8 | 1 | 4,227 | 1,123.6 | 0.23 s | 0.017 |

The three older TPU rows are an earlier commit of the same branch; they are siblings, not the same build.

### Gap at matched interactivity

VR200 is read off the curve by linear interpolation between its neighbouring points.

| TPU job | TPU p90 int. | TPU tok/s per chip | VR200 tok/s per GPU at that int. | Gap |
|---|---|---|---|---|
| `j-efba50e6-8112-4bd1-8628` | 115.5 | 43,552 | 165,142 (nearest point, 120.3; not extrapolated) | 3.79x |
| `j-82f61031-8bb7-43a5-8db6` | 137.0 | 36,574 | 157,400 | 4.30x |
| `j-72cb29f9-b637-4a27-9160` | 188.2 | 27,353 | 133,800 | 4.89x |
| `j-2f7cd364-c537-4cef-a91c` | 293.2 | 17,731 | 90,100 | 5.08x |

The gap widens toward high interactivity: the TPU loses throughput faster than VR200 as the batch shrinks.

### Gap for the headline point, by normalisation

| Metric | TPU `j-efba50e6-8112-4bd1-8628` | VR200 `j-4fa4fabd-6846-4796-83b2` | Gap |
|---|---|---|---|
| tok/s per accelerator | 43,552 | 165,142 | 3.79x |
| requests/s per accelerator | 0.263 | 1.178 | 4.47x |
| output tok/s per accelerator | 265 | 1,174 | 4.43x |
| uncached prefill tok/s per accelerator | 1,211 | 10,030 | 8.3x |
| p90 interactivity | 115.5 | 120.3 | 1.04x |
| mean TTFT | 6.05 s | 5.69 s | 0.94x |
| p90 TTFT | 4.99 s | 8.60 s | 1.72x (TPU better) |

### What is not like for like

- **Request mix.** Mean input is 164.4K tokens on the TPU and 139.2K on VR200; mean output 1,006 and 997. Same
  scenario, but 32 lanes and 264 lanes sample the trace differently. Compare requests/s, not tok/s.
- **Cache hit.** TPU reads 97.2% of input tokens from cache; VR200 93.9% (its theoretical is 97.1%). VR200 therefore
  prefills 8,520 new tokens per request against the TPU's 4,598, and still serves 4.5x the requests.
- **Topology.** The VR200 point is disaggregated on 8 GPUs with one TP4 decode worker; the TPU point is one
  aggregated TP8 engine on 4 chips. The curve mixes configurations of 8 to 48 GPUs: it is a frontier, not one system.
- **Output per chip on the VR200 jobs** (`output_throughput_per_chip` 2,348.6) is divided by the 4 decode GPUs.
  Divided by all 8 it is 1,174, which is what the table above uses.
- **Same on both sides:** 3,600 s window, p90 interactivity definition (checked: 1000 / 8.31 ms = 120.3 and
  1000 / 8.66 ms = 115.5), zero failed requests on the TPU run.
- **Staleness.** The curve was published 2026-11-19 and loaded 2026-11-23. It was not refreshed from the InferenceX
  API for this analysis.
- **Earlier aggregated VR200 reference** (4 GPUs, sheet of 2026-11-03, quoted in the 2026-12-01 journal, not
  re-read here): 137,647 tok/s per GPU at 106.8. Against that the gap is 3.2x in tok/s.

## 3. Where the TPU run spends its time

All numbers are for the timed window of `j-efba50e6-8112-4bd1-8628` (3,628 s, 3,821 requests).

### Client view (measured, from `profile_export.jsonl`)

| Share of the 32 lanes' time | Seconds | Share |
|---|---|---|
| Idle between turns (trace think time) | 65,049 | 56.0% |
| Decoding (first token to last) | 27,925 | 24.1% |
| Waiting for the first token | 23,126 | 19.9% |

- On average 7.7 requests are decoding and 6.4 are waiting for a first token; the other 18 lanes are idle by design
  of the trace.
- TTFT has a long tail: median 1.7 s, p90 5.0 s, p99 118 s, mean 6.05 s. The server queue holds a median of 1 to 2
  requests and 15 at p90.

### Server view (decode measured from the log, prefill by difference)

The log prints one `Decode batch` line per 40 steps (165,240 steps in the window, 45.5 per second) and one
`Prefill batch` line per batch (2,797 batches, 17.57M new tokens, which matches the client's uncached tokens).

| Item | Value | Basis |
|---|---|---|
| Decode step, this run | about `4.4 + 1.17 n` ms for n running requests | fit to the p90 of logged throughput per n; an envelope, so it may be optimistic |
| Decode step, same kernel in our P/D probe | `6.5 + 1.27 n` ms | measured in `j-9554b5de-dcaf-4b1c-8857`, n = 1 to 4 only |
| Decode share of the window | 61% (envelope) to 74% (P/D fit) | steps per n times step time |
| Prefill and everything else | 26% to 39% | by difference; not measured directly |
| Implied prefill speed | 12.4K to 18.5K new tok/s while prefilling | by difference |
| Device time per request | 0.95 s (4 chips busy for the whole window) | 3,628 s / 3,821 |
| Decode per request | 0.58 to 0.70 s | from the two rows above |
| Prefill per request | 0.25 to 0.37 s | by difference |

Decode step by batch (envelope; `n` is the count at the moment the line was printed):

| Running requests | Share of decode lines | Step (ms) | ms per request |
|---|---|---|---|
| 4 | 5.7% | 8.3 | 2.08 |
| 6 | 18.5% | 11.5 | 1.92 |
| 8 | 13.6% | 13.8 | 1.73 |
| 10 | 8.5% | 16.3 | 1.63 |
| 12 | 4.2% | 17.8 | 1.48 |
| 14 | 1.4% | 19.0 | 1.36 |
| 16 to 18 | 0.3% | 33.5 to 35.8 | 2.0 to 2.1 |

- Accept length is 3.06 tokens per step throughout.
- **Prefill interleaving costs interactivity.** A pure decode step at 7.7 requests is about 13.4 ms, i.e. 4.4 ms
  per token; clients see 6.7 ms per token. Without prefill on the same chips the median interactivity would be
  about 228 instead of 146 (estimate).
- **Cache.** 13.7% of cached tokens (83.8M of 611.5M) are read back from host memory; the rest are hit on device.
- **Not available:** an xprof or Perfetto trace (the stored trace is empty), so there is no split inside the step
  and no direct measure of device idle time. The job's `tpu_utilization_score` of 0.555 covers the 75 minutes of
  startup as well and says nothing about the window.

### Same accounting for VR200 (from its published metrics only)

- 9.42 requests/s with 7.6 s of decode each means about 71 requests decode concurrently on 4 decode GPUs at
  7.83 ms per token.
- The TPU holds 7.7 concurrent decodes on 4 chips at 6.7 ms per token, while also prefilling.
- Per running request and step the TPU spends about 1.7 ms; VR200, if its accept length is similar (not
  published), about 0.34 ms. **That 5x is the size of the whole gap.**

## 4. Levers

Gains are on requests per chip at the same p90 interactivity. All are projections unless marked measured.

| # | Lever | Expected gain | Evidence | Experiment to confirm |
|---|---|---|---|---|
| 1 | Cut the decode cost per running request (slope 1.17 ms toward the 0.4 ms of the journal's bandwidth model) | 1.4x | Slope is 9 of the 13.4 ms at the average batch; journal entry 6h puts attention time in waiting for KV | Step microbenchmark (`repro/bench_muse_megakernel_v2_step.py`) at 8, 12, 16 requests and 150K context with inner regions traced; attack the largest region |
| 2 | Faster prefill on the aggregated engine (the branch's own table has the TP8 megakernel prefill 2 to 3x slower than PP8) and merge small batches (30% of batches carry under 4K tokens) | 1.25 to 1.3x | Prefill is 26% to 39% of the window by difference | First measure prefill time directly: xprof for 60 s of steady state on this config. Then the SP + EP prefill, which is not wired for serving |
| 3 | Tune the 4-token kernel for 24 and 48 rows (5, 6 and 9 to 12 requests), which today run untuned | about 1.05x | 60% of decode time is at those batch sizes; the tuned defaults only apply at 16, 32, 64 rows | Microbenchmark 24 rows against 32 padded, 48 against 64 padded |
| 4 | Keep the batch at or under 16 (cap 20 puts 17 to 20 requests on an 80-row kernel at 33 to 36 ms) | under 1.01x throughput, helps the p90 tail | Step table above; only 0.3% of lines | Rerun with 16 running requests |
| 5 | Larger batch at the same interactivity once prefill no longer interleaves | included in 1 and 2 | Fixed 4.4 ms is a third of the step at 7.7 requests | Follows from 1 and 2; no separate run |

- Levers 1 and 2 together: 0.58 s decode x 0.56 + 0.37 s prefill x 0.45 = 0.49 s per request, **1.9x**
  (envelope numbers). With lever 3, about 2.0x.
- Needed: **4.5x**. Not covered: **about 2.3x**.
- The journal's decode roofline (13.3 ms at 6 requests) is already beaten by this run's 11.5 ms, so that model is
  wrong for the 4-token kernel and the 0.4 ms target in lever 1 is not established. It has to be rederived before
  lever 1's gain can be trusted.
- Not levers: the prefix cache (TPU already hits more than VR200) and P/D with an equal chip split (per chip it
  only moves the prefill interference; our best P/D point is 20,833 tok/s per chip in a 600 s probe).

## 5. What could not be determined

- Prefill time on device: only by difference. Needs a trace.
- Device idle time inside the window: no trace.
- VR200 accept length, batch per step and per-GPU bandwidth: not in the published metrics, so the 5x per-request
  figure rests on an assumed accept length, and whether the uncovered 2.3x is hardware or software is open.
- Whether the envelope step fit or the P/D fit is right for this run: they differ by 13 points of decode share.

## Files

- [NOTES.md](NOTES.md): what was read, commands, dead ends.
- [points.json](points.json): metrics of all ten jobs as published.
- [scripts/client_attribution.py](scripts/client_attribution.py), [scripts/server_attribution.py](scripts/server_attribution.py):
  the two analyses; input is the job's `profile_export.jsonl` and `server.log`.
