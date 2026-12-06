# Muse Spark Open on TPU7x, AgentX: roofline of P/D against aggregated

Written 2026-12-03 02:34 UTC. Model `Muse-Spark-Open-816B-A42B-NVFP4`, AgentX trace replay, metric
`token_throughput_per_chip` against `p90_interactivity_tok_s`. Evidence for the measured numbers is in
`JOURNAL.md` (entry numbers in brackets). Every line says whether it is measured, derived or assumed.

## 1. Answer

1. **The kernel floor is the same for both.** A request needs a fixed amount of device work (prefill of its
   uncached tokens, decode of its output). At the floors of section 3 that is 1.05 to 1.4 chip-seconds per
   request, about 107K to 143K tok/s per chip. Neither architecture changes this number.
2. **On throughput per chip alone, aggregated is never worse.** Every chip-second can go to either phase. P/D
   loses whatever the fixed chip split leaves idle, plus the KV hand-off. They are equal only when the
   prefill:decode chip ratio equals the work ratio.
3. **At a fixed interactivity, P/D should be better by about 1.1x to 1.25x at the floor**, provided the chip ratio
   matches the work ratio. Reason: a decode step has a fixed cost (reading the weights, 8.3 ms measured). In an
   aggregated engine every engine pays it while giving 35% to 45% of its time to prefill; in P/D only the decode
   engines pay it and they carry more requests each. Aggregated also stalls every running request for a whole
   prefill chunk, which hits p90 harder than the mean.
4. **Today aggregated wins by 1.6x per request** (3.80 against 6.08 chip-seconds), because our P/D spends the
   advantage twice over: its prefill costs about 1.75x more per token than the aggregated engine's megakernel
   prefill, and its decode pod is 27% idle.
5. **Multi-host aggregated (TP16) is not a way to more throughput per chip.** First kernel timings give 0.35x to
   0.62x per chip against one-host TP8 [45]. It only makes sense if one host's HBM cannot hold the load.

## 2. What is measured today

Per request, in chip-seconds (chips divided by completed requests per second):

| | aggregated `j-efba50e6-8112-4bd1-8628` | P/D, concurrency 48 (mean of 3 runs) | source |
|---|---|---|---|
| chips, hosts | 4, one host (TP8, megakernel prefill and decode) | 8, two hosts (PP8 prefill + TP8 megakernel decode) | recipes |
| tok/s per chip, p90 interactivity | 43,552 at 115.5 | 24,485 at 115.6 | measured |
| requests per second | 1.053 | 1.317 | measured |
| tokens per request (input + output) | 164K | 149K | derived |
| output tokens per request | 999 | 1,028 | derived / measured [35] |
| **chip-seconds per request** | **3.80** | **6.08** | derived |
| of which prefill | not separable from outside; 1.3 to 1.7 if the duty is 35% to 45% (assumed, section 4) | 3.04 (prefill pod, saturated) | |
| of which decode | 2.1 to 2.5 | 2.2 used + 0.8 idle (pod 73% used) [35] | |

Prefill cost per computed token:

| engine | chip-microseconds per token | source |
|---|---|---|
| P/D PP8, device time (246 ms tick, 8 stages, 4096 tokens) | 240 | measured [36, 40] |
| P/D PP8, as served (9,944 computed tok/s on 4 chips) | 402 | measured [42, 43] |
| aggregated megakernel TP8, 8192 tokens at 131K context (Anvil `t21_muse_mk_prefill_tp8ctl_sgl_s1`, 469.8 ms) | 229 | measured by another user; **assumes the case is the whole model**, not verified |
| floor (41 ms fp8 to 74 ms bf16 per stage tick) | 40 to 72 | derived [36] |

## 3. The floor

| part | floor | today | basis |
|---|---|---|---|
| prefill, per computed token | 40 to 72 chip-us | 229 (megakernel TP8) to 402 (PP8 served) | tick floor of entry 36 |
| computed tokens per request | 3.7K (97.5% theoretical cache hit of 149K) | 7.5K in P/D | aiperf figure; 35.8M tokens / 4,740 requests |
| **prefill per request** | **0.15 to 0.27 chip-s** (0.54 if the cache stays as today) | 3.04 (P/D) | derived |
| decode step | 8.3 ms fixed + about 0.4 ms per running request | 8.3 + 1.16 per request | intercept and slope measured [42]; the 0.4 ms slope is the README's target, not rederived for the v2 kernel |
| decode, per output token at 32 running, 3.05 tokens accepted per step | 0.86 chip-ms | 2.12 at 16 running | derived |
| **decode per request** (about 1,000 tokens) | **about 0.9 chip-s** | 2.2 | derived |
| **total per request** | **1.05 to 1.4 chip-s** | 3.80 (aggregated), 6.08 (P/D) | |
| **tok/s per chip at 150K tokens per request** | **107K to 143K** | 43.5K, 24.5K | |

For scale: VR200 is at 165,142 tok/s per chip at 120.3. The floor of this stack is in the same range, so reaching
VR200 means running near the floor in both phases, in either architecture. Today aggregated is 2.7x to 3.6x
above the floor and P/D 4.3x to 5.8x.

Not in this floor: HBM capacity (how many running requests of 172K context fit beside the weights), which caps
the decode batch and therefore how close the decode gets to its per-token floor.

## 4. Where the architectures differ

### 4.1 Aggregated

- Prefill and decode share the devices in time. With duty d on prefill, a running request advances at
  (1 - d) x the decode rate. For `j-efba50e6-8112-4bd1-8628`: 1.053 requests/s x 5K to 7.5K computed tokens x 57
  us per token (the Anvil figure, same assumption as above) gives d of 0.30 to 0.45. Assumed, not measured.
- A prefill chunk blocks every running request for its whole length (318 to 470 ms for 8192 tokens). That goes
  straight into the p90 of interactivity. Median interactivity of this job is 146.3, p90 115.5.
- One host holds the weights, the KV of all running requests and the prefix cache. More running requests or
  longer contexts need a second host, and a second host as TP16 costs 0.35x to 0.62x per chip [45]. So aggregated
  scales by adding independent one-host engines, which keeps per-chip throughput and the same interference.

### 4.2 P/D

- The chip split is fixed per pod (4 chips each). Work ratio prefill:decode is 3.0:2.2 today and 1:1.7 to 1:6 at
  the floor. With 1P:1D the idle share is 13% of all chips today (decode side) and would be 20% to 42% at the
  floor (prefill side). The ratio has to follow the kernels: 1P:2D to 1P:6D once the prefill is fast.
- PP prefill costs: lockstep 1.31x on the wall [33], pipeline bubbles (served 402 against 315 chip-us per token
  with lockstep alone), no megakernel (240 device against 229 for the aggregated one, so the kernels themselves
  are level; the losses are the lockstep and the bubbles).
- The cache lives in host memory, not HBM: 7.5K computed tokens per request against a 3.7K minimum. An
  aggregated engine keeps hot prefixes in HBM.
- The decode is never interrupted, and only decode engines pay the fixed step cost.

### 4.3 Interactivity at equal throughput, both at the floor

Same total chips, same requests. Aggregated: every engine carries n requests and decodes (1 - d) of the time.
P/D with a matched split: (1 - d) of the engines decode all the time and carry n / (1 - d) requests each.

    interactivity(aggregated) = (1 - d) x t / (a + b n)
    interactivity(P/D)        = (1 - d) x t / ((1 - d) a + b n)

a is the fixed step cost (8.3 ms), b the per-request cost. With d = 0.35 and n = 16: today's b (1.16 ms) gives
P/D 1.12x; the floor's b (0.4 ms) gives 1.25x. This is the mean; the p90 gap is larger because aggregated
stalls are bursty. The condition is HBM: n / (1 - d) requests must fit on a decode host.

## 5. What it means for the work

| question | answer |
|---|---|
| Which should be better at the floor? | P/D, by about 1.1x to 1.25x at a fixed interactivity, if the chip ratio is matched; aggregated if it cannot be matched (small deployments, 1P:1D only). |
| Why does aggregated win today? | Its prefill is the megakernel (about 1.75x cheaper per served token than PP8), its cache hits are in HBM, and it has no idle pod. |
| What closes the gap for P/D? | (1) prefill cost per served token from 402 to at most 229 chip-us: remove the lockstep and bubble loss (1.67x of device time) and shorten the tick [44]; (2) computed tokens per request from 7.5K toward 3.7K; (3) a chip ratio that follows the work. |
| Is multi-host aggregated worth pursuing for per-chip throughput? | No on today's numbers (0.35x to 0.62x per chip). It is a capacity tool. |

## 5a. Update 2026-12-06: prefill host pool 76 GB

Measured after this document was written [60, 62]. Concurrency 48 with a 76 GB prefill host pool: 27,125 tok/s
per chip at p90 interactivity 116.2 (mean of `j-39b8b5fc-9b80-4346-875c` and `j-8f160f96-a4e0-4de6-933a`),
against 24,485 at 115.6 with 60 GB: +10.8% at equal interactivity. That is 5.49 chip-seconds per request
(derived the same way as section 2, from the 6.08 above), so aggregated now wins by 1.61x on throughput per chip
instead of 1.78x. The gain comes from item (2) of section 5: fewer computed tokens per request. The numbers in
sections 2 to 4 are the 60 GB ones and were not recomputed.

## 5b. Update 2026-12-06: early close of the pipeline transfer

With `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` on the prefill (each stage registers its share of the closing
transfer at the launch of the final chunk instead of after the release vote), concurrency 48 gives 28,405 tok/s
per chip at 113.8 (three runs, spread 1.2%) against 27,294 at 115.8 (four runs, spread 1.7%): +4.1% [68, 69].
Mean TTFT goes from 10.0 s to 8.7 s. The gain holds from concurrency 32 to 56 (+1% to +4.5%). Aggregated now
wins by 1.53x. This is item (1) of section 5 in a small way: it removes ticks a request spends waiting, not
device time.

## 6. Open

- The Anvil prefill cases were read by name and bucket only. If they cover a slice of the model, the 229
  chip-us figure and the duty estimate change; the measured 3.80 and 6.08 chip-seconds per request do not.
- The decode floor for the v2 megakernel (the 0.4 ms slope) has not been rederived.
- The aggregated engine's prefill duty and computed tokens per request should be read from its server log
  instead of assumed.
