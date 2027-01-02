# Muse Spark P/D with a pipeline-parallel (PP8) prefill: what was improved, where it stands, what is left

[Jan 2 priorities, external designs and test status](PP8_PRIORITIES_JAN02_ZH.md) · [Four simultaneous hours and the routing analysis](PP8_CC76_JAN02_ZH.md)

Exos 1/16 PP8 reached 32,137 total and 227.11 output tokens/s/chip at P90 335.03. Relative to the simultaneous SP+EP arm, total +14.39%, output +19.61%, P90 −4.38%. Four new hours are a supplement to the earlier 82-hour sample.

Historical baseline as of 2026-12-24 01:30 UTC. See the December 27 pilot below. Day-by-day detail, predictions and falsifiers: [MAIN_PORT.md](MAIN_PORT.md).
Kernel comparison with GLM: [GLM_PD_COMPARISON.md](GLM_PD_COMPARISON.md) section 8.

Every number is **measured** (run name or job id given, one run unless a pair is named) or marked **estimate**.
Numbers from different clusters are never compared with each other; each table is one cluster.

Unless otherwise specified, comparisons use TPU7x, AgentX replay, decode cap 16, bf16 draft as shipped, decode-DRAM offload on, PP and
SP+EP differing only in the prefill kernel (plus the PP changes listed, which are what this document is about).
1P:1D = 8 chips, 1P:2D = 12 chips.

## 2026-12-27 · 96 clients, higher throughput and lower P90

Default CDK, depth five on b541bcecd9, cap 12, 1P:2D. The two one-hour profiles overlap by 2,779 s. PP led in total throughput and lost in P90 in both the full and overlapping windows. Replication and other load points are needed.

| SP+EP → PP8 | Total tok/s/chip | Output tok/s/chip | P90 tok/s | Mean TTFT s |
|---|---:|---:|---:|---:|
| f27-spep96-4 → f27-pp96-4 | 35,775.66 → 37,880.17 | 267.8 → 303.1 | 190.48 → 172.45 | 20.27 → 13.03 |
| Wall clock overlap | 37,041.76 → 37,461.53 | 272.51 → 307.31 | 190.96 → 173.70 | 22.70 → 13.49 |

Total +5.88%, output +13.18%, P90 −9.47%. Over the common clock, the total advantage was 1.13%. Paired P90 −9.47% on 10,384 turns, mean TTFT −7.16 s and end-to-end latency −6.58 s. Even with a similar number of other streams, active input load and request lengths, P90 was down 7.54%.

The two PP decoders handled 6,275 and 6,224 transfers at room granularity, but received an average 264 and 84 full pages per room. Check KV occupancy and arrivals separately from request counts.

## 2026-12-27 · One-hour PP8 depth-five comparisons at decode limit 12

Build b541bcecd9 includes #11, #12, #15 and the #18 deferred wait repair. PP uses the 75 GiB stage store at 12 full pages per window page. Both sides keep decode-DRAM offload, use bf16 draft with simulated acceptance, and run for 3,600 seconds plus drain. Only compare within a site and client count. One pair per site. The results measure the integrated configuration, with no isolated performance claim for the repair.

| Site, clients | SP+EP → PP8 | Total tok/s/chip | Output tok/s/chip | P90 tok/s | Mean TTFT s |
|---|---|---:|---:|---:|---:|
| Default, 40 | f27-spep40-3 → f27-pp40-3 | 32,864.30 → 31,206.87 | 211.7 → 206.2 | 185.98 → 184.32 | 2.40 → 3.09 |
| West8, 80 | f27-spep80-4 → f27-pp80-4 | 37,774.30 → 37,670.55 | 284.3 → 294.5 | 192.38 → 178.53 | 9.35 → 8.21 |

At 40 clients PP8 was behind by 5.04% total throughput, 2.60% output and 0.89% P90. At 80 clients total throughput was within 0.27% and output was up 3.59%, but P90 was down 7.20%. Across 10,742 identical-length responses with a valid rate on both sides at 80, mean latency improved 1.03 s. For 3,131 long responses of at least 1,024 tokens it worsened 0.93 s. PP8 has yet to match both axes.

At 80, PP8 admitted more work into active decoding. In the common steady interval the average number of other streams in the second before the first token was 16.23 → 18.02. Balancing observed request lengths, active stream count and input load narrowed the P90 deficit to 4.46%. Decode steps at matched load took 14.447 → 15.101 ms. Minute counters show more slow steps while taking more incoming KV. The remaining experiments test cap 10, extra request rows, transfer granularity and admission overhead.

## 2026-12-27 · NAP 80-lane pilot with a lower decode cap

Shared NAP, 1P:2D, one 900 s trial per cell plus drain. The two caps use the same PP8 configuration at prefill. Only the decode profile changes between cap settings. Overlap within the cap-12 pair was under five minutes. These are tuning observations pending replication.

| Decoder cap | Jobs (SP+EP → PP8) | Total tokens/s/chip | P90 tokens/s | Mean TTFT s |
|---|---|---:|---:|---:|
| 16 | k27-spep16-80-1 → k27-pp16-80-1 | 32,866.56 → 31,075.81 | 185.03 → 170.14 | 5.36 → 5.05 |
| 12 | k27-spep12-80-1 → k27-pp12-80-1 | 32,683.73 → 30,922.22 | 197.84 → 187.06 | 5.93 → 5.82 |

On PP8 the lower cap gained 9.94% P90 at a cost of 0.49% total throughput and 0.77 s TTFT. At cap 12 PP8 was behind SP+EP by 5.39% and 5.45% on total throughput and P90. Lower mean tokens per turn accounted for most of the throughput gap. See [the breakdown](MAIN_PORT.md) and [paired inputs](repro/pp-handoff/perreq/common_inputs.py).

## 2026-12-27 · 80-lane PP8 scheduling and memory comparison

One matched wave, 900 s plus drain. Every arm completed without a client error. The last two use early close and early transfer voting. The two scheduler changes are admission-aware chunk sharing and same-iteration result relay. Each pair measures both changes together.

| PP8 arm | Total tokens/s/chip | P90 tokens/s | Mean TTFT s | KV release after result s | Launch delay, stages 1–7 ms/batch |
|---|---:|---:|---:|---:|---:|
| `v-ctl27`, 2.81M | 27,427.26 | 196.19 | 10.24 | 1.93 | 261 |
| `v-c27`, 2.81M plus scheduler changes | 28,943.68 | 186.54 | 8.00 | 1.84 | 52 |
| `v-mv27`, 4.12M | 31,415.48 | 176.27 | 5.02 | 0.50 | 102 |
| `v-mvc27`, 4.12M plus scheduler changes | 30,610.49 | 169.47 | 5.10 | 0.65 | 15 |

The larger pool with close and vote raised throughput 14.54% and reduced P90 10.15% against the smaller baseline. Of the time with five or more queued, the share with at least 90% of the full KV pool locked fell from 45% to 10%. The engine queue fell from 4.59 to 1.25 s per request. More decodes ran concurrently. See [the load analysis](MAIN_PORT.md) and [the paired-stream diagnostic](repro/pp-handoff/perreq/loadmix.py).

The schedule changes improved both local mechanisms but lost throughput and P90 on the larger pool. Use the 4.12M configuration without those two changes for the 80- and 96-lane 3,600 s trials on tree `4bdc541b18`. This wave has no SP+EP arm. [Short-run dashboard](http://go/cdk-portal/dash/d-af659615-7e3f-4848-9430).

## 2026-12-27 · Default CDK pilot, 80 lanes

One aligned 1P:2D wave with queue bypass 3. Early close raised PP throughput from 28,187 to 28,924 total tok/s per serving chip (+2.6%) and P90 interactivity from 190.30 to 217.65 (+14.4%). Against the simultaneous SP+EP point (32,874 and 184.35), that is −12.0% and +18.1%. Early close improved mean time from request start to completion on matched turns. More short outputs arrived in bursts, so the client rate gain overstates any change in decode speed. See [the run log](MAIN_PORT.md) for the streaming audit and run IDs. The larger-pool tests below use separate waves.

## 2026-12-27 · Default CDK pilot, 40 lanes

One 1P:1D pair at cap 16, 900 s. PP8 with the larger pool and early close (`f27-pp1`) reached 27,168 total tok/s/chip and P90 interactivity 154.12. SP+EP (`f27-spep1`) reached 27,827 and 158.24. PP trails by 2.4% and 2.6%, with mean TTFT 2.32 vs 1.68 s. Five or more requests waited for just six seconds on PP. Shortening the pipeline transit time could help more than expanding the pool at this load. See [the paired run log](MAIN_PORT.md) for the post-ramp and matched-turn checks.

## 2026-12-27 · Original scheduling predictions before TPU validation

All three are in branch `muse-main-pd-pp-relay` @ `327c418677`. Gains are *estimates* for 1P:2D, 80 lanes. Cause, tests and predictions: [MAIN_PORT.md](MAIN_PORT.md), "Why the stages launch late".

| Change | Why (measured) | Requests/s |
|---|---|---|
| A stage passes a result on as soon as it has it, not in its next step | stages 2, 4 and 6 launch 37 to 64 ms late, all together 202 to 261 ms a batch | +4% to +5% |
| A long prompt's chunk is cut only for requests that memory admits | 11% of the launches under load carry 1,024 tokens for nobody's benefit | +1% to +2% |
| With early close, every stage reports its transfer as soon as it has ended | the KV is held 1.5 s after the result even with early close (pilot above) | +1 to +4 points on top of early close |

## 1. Short answer (December 24 baseline)

- **The PP8 stage kernel is cheaper than the SP+EP prefill kernel**: 28.5 µs per new token and stage against 45.6 µs per
  new token (measured in the same hour, `q-kb80` and `q-s80`), about 1.6x the token capacity at equal utilisation
  (estimate from those two costs).
- **End to end PP is still behind SP+EP**: 87% of its requests/s at 1P:2D with 80 lanes, 95% at 1P:1D with 40 lanes,
  at equal or higher interactivity and about twice the time to first token.
- **Why**: the pipeline is under-fed. When saturated a PP stage is in a forward 56% of the time; the SP+EP prefill
  computes 96% of the time it has a request. The losses are around the kernel (hand-over to the decode, pool locks,
  loading prefixes back from host, a release decision that rides the pipeline), not in it.

## 2. Best PP points today against SP+EP

### 1P:2D, 80 lanes (prefill-bound layout; nap, 2026-12-23)

| Run | Setup | requests/s | tok/s per chip | interactivity p90 / p50 | TTFT mean / p90 (s) |
|---|---|---|---|---|---|
| `q-s80` | SP+EP | 3.239 | 32,094 | 183.8 / 271.7 | 6.0 / 18.5 |
| `q-s80b` | SP+EP (replicate) | 3.256 | 32,758 | 189.9 / 272.7 | 5.5 / 16.5 |
| `q-c80` | PP as it stood on 2026-12-23 morning | 2.274 | 22,310 | 188.8 / 276.1 | 18.9 / 42.9 |
| `q-kb80` | PP: decode keeps prefixes + buffered hand-off | 2.797 | 26,814 | 186.7 / 284.9 | 11.4 / 25.2 |
| **`q-kb80m`** | **same, no transfer-slot limit, 32 running on the prefill (best PP point)** | **2.846** | **26,918** | **211.1 / 307.8** | **11.3 / 23.5** |
| gap of `q-kb80m` to SP+EP (mean of the two) | | **−12.4%** | **−17.0%** | **+13.0% / +13.1%** | **2.0x / 1.3x** |
| gain of `q-kb80m` on `q-c80` | | **+25.2%** | **+20.7%** | **+11.8% / +11.5%** | **−40% / −45%** |

### 1P:1D, 40 lanes (nap, 2026-12-23, same wave)

| Run | Setup | requests/s | tok/s per chip | interactivity p90 / p50 | TTFT mean / p90 (s) |
|---|---|---|---|---|---|
| `q-s40` | SP+EP | 1.870 | 28,218 | 156.4 / 207.3 | 1.5 / 3.1 |
| `q-c40` | PP as it stood | 1.664 | 23,766 | 135.2 / 195.0 | 5.1 / 9.4 |
| `q-k40` | PP: decode keeps prefixes | 1.744 | 25,255 | 156.4 / 226.9 | 3.6 / 6.6 |
| **`q-kb40`** | **PP: decode keeps prefixes + buffered hand-off** | **1.779** | **25,934** | **151.8 / 206.8** | **3.0 / 5.8** |
| gap of `q-kb40` to SP+EP | | **−4.9%** | **−8.1%** | **−2.9% / −0.2%** | **2.0x / 1.9x** |
| gain of `q-kb40` on `q-c40` | | **+6.9%** | **+9.1%** | **+12.3% / +6.1%** | **−41% / −38%** |

### 1P:1D, 64 lanes (highest PP tok/s per chip; default cdk cluster, 2026-12-23, same hour)

| Job | Setup | requests/s | tok/s per chip | interactivity p90 / p50 | TTFT mean (s) |
|---|---|---|---|---|---|
| `j-84b4fbfe-7331-4c90-821e` | PP as it stood | 1.602 | 28,224 | 129.9 / 156.7 | 21.1 |
| `j-56c63dfa-85fc-491f-b0c2` | PP: decode keeps prefixes | 1.716 | 30,534 | 135.3 / 158.4 | 18.1 |
| gain | | +7.1% | +8.2% | +4.2% / +1.1% | −14% |

No SP+EP run exists on that cluster that day. On other clusters SP+EP at this layout gives 37.6K to 38K tok/s per chip
and 2.09 to 2.11 requests/s; in the last same-cluster pair (phx, 2026-12-23 early) PP was at 67% of it. At 64 lanes one
decode cannot keep 64 conversations in its 6.6M-token pool, so the decode gates and the PP changes move little there.

### How the share of SP+EP moved

| Layout | Before | Now | Measured on |
|---|---|---|---|
| 1P:1D, 64 lanes, tok/s per chip | 50% (19,479 against 38K to 39K, 2026-12-22) → 67% (phx, 2026-12-23 early) | no same-cluster pair since | us-west8, phx |
| 1P:1D, 40 lanes, requests/s | 89% (`q-c40`) | 95% (`q-kb40`) | nap |
| 1P:2D, 80 lanes, requests/s | 70% (`q-c80`) | 87% to 88% (`q-kb80m`) | nap |

## 3. What was improved for PP

Changes are listed in the order they were made. Trees are local branches of the serving fork (not pushed).

| # | Change | What it fixed | Measured effect | Where |
|---|---|---|---|---|
| 1 | Offload reach: push lead sized to the chip pool, not half the host pool | Decode store held copies of what the prefill's host already had; each request recomputed 16.0K tokens against 5.1K on SP+EP | reach 12.6M → about 21M tokens; found share to 95.3%–95.5% (SP+EP 96.3%) | branch `muse-main-pd-pp-budget`, 2026-12-22 |
| 2 | Prefill host pool 13.7M tokens | Prefixes dropped from the prefill host tier | +5.2% requests/s at 64 lanes | `f2eaf5ec5e` |
| 3 | Fused draft kernels on the decode behind PP (bf16 draft kept) | Decode behind PP ran without the fused DFlash2 draft kernels: 19%–37% fewer tokens a row | +7.1% requests/s at 64 lanes, +5.0% at 56 (two same-hour pairs); +4.4% on phx | comb-g `24b407461a` |
| 4 | Same offload mechanism as SP+EP: write-back on PP, decode frees at finish, bounded landing (256-page parts) | PP ran its own store/evict policy; a request landed as one copy | recall checks pass (558 = control 558); matched setup became possible | comb-h `ccba159c74` |
| 5 | Landing copy size on the decode 32 MiB | 28% of decode step lines stalled behind landing copies | +8.2% tok/s per chip, +9.0% requests/s; stalled lines 28% → 8% (phx, one run each) | comb-ix `abc8fe21ce` |
| 6 | **GLM's hand-over pattern: the decode behind a PP prefill keeps the prompts it served on its chips** (and only there; dropped at eviction, no host copy, offload still on) | The whole prompt crossed on every turn; with the decode holding the prefix only the tail moves (about 14.5K of 124K tokens; prefix held for 94%–98% of later turns) | 1P:1D 64 lanes +7.1% requests/s, +8.2% tok/s (default cluster pair); 40 lanes +4.8% requests/s, +15.7% p90 interactivity, TTFT 5.1 → 3.6 s (nap) | `muse-main-pd-pp-decode-keep` `f671554b98`; recall checks `k-keep` 532/720, `k-keepd` 528/720, 0 failed |
| 7 | **Buffered point-to-point hand-off between stages, with a per-stage reserve** | Lockstep hand-off: a stage computed 39% and sat in the wave program 51% of the time. The stock buffered hand-off cut the last stage's pool from 2.78M to 1.02M tokens (−33% tok/s); the reserve fix sizes each stage's reserve to what its hand-off can hold | pool 2,807,040 tokens on every stage; **1P:2D 80 lanes +23.0% requests/s, +20.2% tok/s per chip, TTFT 18.9 → 11.4 s** (`q-kb80` on `q-c80`); stage compute share 39% → 48.5%; new tokens/s 13,380 → 17,018 | `muse-main-pd-pp-keep-buf` `4936a4b42f`; recall check `k-kb` 567/720, 0 failed; run with partition 8,8,8,8,8,8,8,6 |
| 8 | No transfer-slot limit on the decodes, 32 running requests on the prefill | 12 slots were full 98% of the time a request waited for pre-allocation (4.7 s of TTFT) | waiting for pre-allocation 6.8 → 0.2; p90 interactivity +13%, p50 +8%; requests/s +1.8% (inside noise: the wait moved into the prefill's queue) | settings, `q-kb80m` |
| 9 | Lane rule: about 40 lanes a decode | With prefixes kept, a decode's 6.6M-token pool holds about 40 conversations; 64 thrash | 40 lanes with the pattern beat 64 lanes without it on every metric (`q-g1b` against `q-c1`) | operating rule |

Tried and not adopted (each with a logged prediction and result):

| Change | Result |
|---|---|
| 6 coordinating threads on the decode | neutral at 1P:1D (−1.9%, nap) and at 1P:2D (`j-06c47c70-63fb-4402-a356`: 2.773 requests/s, default cluster, no control: the control run `j-362fd6d2-9c46-466c-b265` failed without a result) |
| 24 transfer slots at 1P:1D | neutral |
| Covered-offer change (a stage drops a covered store offer without a vote), `c45bc6b5f1` | neutral at 1P:2D (−2.4%, `q-kbc80`); recall check passes; kept local |
| `--pp-async-batch-depth 3` | neutral to negative: `q-kb80d3` 2.749 requests/s against `q-kb80m` 2.846 (−3.4%, nap), `j-dd649fc9-2ab4-4862-83f0` 2.762 (default cluster). **Not a verdict on a deeper pipeline:** the setting had hardly any effect on the batches in flight (found 2026-12-27, see the end of this page) |
| Settings-only GLM pattern (offload off) | +10.9% requests/s at 40 lanes, neutral at 64; superseded by change 6, which keeps the offload |
| Unlocking the decode-held prefix when a request enters transfer | ruled out before a run: eviction is leaf-first and the sent tail sits below the prefix, so nothing is freed |
| Stock buffered hand-off without the reserve fix | −33% tok/s (measures the lost pool) |

## 3a. The tree and settings every run uses

Branches stay local (not pushed, no pull request yet). One tree is the end-to-end tree for both arms:

| | |
|---|---|
| Branch, commit | `muse-main-pd-pp-keep-buf` @ `4936a4b42f` (changes 1 to 7 of the table above; verified: every adopted commit is an ancestor or cherry-picked, working tree clean) |
| PP kernel in it | identical to the head of upstream PR #3020 (`3adf07f62c`) in `prefill/pp`, `batched_rpa` and `moe/pallas` (checked 2026-12-24) |
| Not in it | the covered-offer change (neutral), the changes in progress (load-ahead, recall time estimate, diagnostics), the draft kernel PR #3089 |
| PP settings | buffered hand-off on, layer partition 8,8,8,8,8,8,8,6, no decode transfer-slot limit, 32 running requests on the prefill, 32 MiB landing copies, about 40 lanes a decode |

How it is enforced: the launcher (`matched.sh`) reads the tree's path and commit from one file (`BEST_TREE`), uses it when
no tree is named, applies the PP settings above by default on it, prints branch and commit at every launch, records them
with the job id, and refuses to launch a tree with uncommitted changes or the pinned path at another commit (a job stages
the directory as it is). The engine log of a run prints the commit it staged. A new tree replaces the pinned one only after
unit tests, the recall check and an AgentX pair.

## 4. Why PP is still behind, in numbers (1P:2D, 80 lanes)

| Prefill, timed phase (measured) | PP `q-kb80m` | SP+EP `q-s80` |
|---|---|---|
| in a forward | 49.5% (56.1% in the saturated stretch) | 83.4% |
| waiting on upstream data | 19.2% | none |
| idle | 31.0% | 15.2% |
| new tokens/s | 17,085 | 18,278 |
| new tokens computed per request | 5,846 (`q-kb80`) | 5,293 |
| kernel cost | 28.5 µs per token and stage | 45.6 µs per token |

Requests/s = new tokens/s ÷ tokens per request: PP loses about 7% on tokens/s and about 10% on tokens per request.

Where the first stage's time goes when saturated (`q-kb80m`, % of wall, measured):

| First stage | Share |
|---|---|
| requests queued, nothing launched, chip pool 85% locked or more | 13.9% |
| requests queued, nothing launched, pool not full (cause not in the logs) | 10.9% |
| 8 micro-batches in flight (the limit) | 16.7% |
| loading prefixes back from host | 11.1% |

- A finished request holds its pool lock 2.5 s after its last chunk (SP+EP 0.62 s). Requests in transfer lock about 37%
  of the prefill pool (estimate). Six coordinating threads did not shorten it, so the senders are not the cause; what is
  left is the release decision, which waits for all eight stages and then travels down the pipeline (2.1 s long when
  saturated).
- **Corrected 2026-12-27:** depth 3 did not lift the in-flight limit, so that run says nothing about the 16.7%. The limit is
  real; the fix is in draft #11.

## 4a. What the saved logs added on 2026-12-24 (measured; no new runs)

- **Prefix loads from host block the launch.** PP finds about 20% of cached tokens on its chips and loaded 215M tokens
  from host in the timed phase (SP+EP: 55%, 110M). Each PP stage's scheduler spends 10.8% of wall making room for those
  loads (1,505 evictions in 10 minutes, 43 ms each), and the forward is not submitted until the copy lands. SP+EP pays a
  similar share (8.9%) but under a forward already on the device.
- **Tokens computed per request, by cause** (client export):

| Tokens per request | PP `q-kb80m` | SP+EP `q-s80b` |
|---|---|---|
| turn growth | 3,203 | 3,107 |
| first request of a conversation | 1,797 | 1,734 |
| prefix lost by the cache | 578 | 137 |
| history rewritten by the client | 141 | 150 |
| resume granularity | 131 | 135 |
| total | 5,851 | 5,263 |

  Of the 578: 269 are recalls a stage refused as too slow although the decode store held the whole prefix (the estimate
  used the last pull's per-page rate; a pull is mostly a fixed 0.43 s); 202 are a warm-up transient of 15-minute runs.
- **Correction:** an earlier note that the host tier dropped prefixes "never pushed" to the decode store came from a
  collector that read one of the two decodes. Of 29.1M tokens dropped, 26.0M were covered by a stored copy and 0.5M were
  never pushed.

## 5. What to do next, ranked

Gains are estimates (upper bounds, not additive). Items 1 to 3 are written and unit-tested on local branches and have
not run on chips yet (state of 2026-12-24 02:50 UTC).

| # | Change | State | Estimated gain in requests/s |
|---|---|---|---|
| 1 | Load-ahead: load queued requests' host prefixes while a stage waits for a result slot (`muse-main-pd-pp-load-ahead` @ `64495494bb`) | reviewed, unit tests pass; recall check running; AgentX pair owed | +4% to +10% |
| 2 | Recall time estimate: fixed part plus per-page part over the last 8 pulls (`muse-main-pd-pp-recall-time` @ `1efa73036b`) | reviewed, unit tests pass; recall check running; AgentX pair owed | up to +5% (269 fewer tokens per request) |
| 3 | Diagnostic lines for passes that launch nothing and for the release hold (`muse-main-pd-pp-formdiag` @ `bcf7cc9c00`) | unit tests pass; first run owed | sizes items 4 and 5 |
| 4 | Larger copy-ahead window on the PP prefill (524,288 and 1,048,576 tokens; today 32,768, below one admission's eviction) | settings run owed | +3% to +8% |
| 5 | Release decision off the pipeline (hold 2.5 s → under 1 s) | after the diagnostic | +7% to +10% |
| 6 | Kernel: prefix-attention key-chunk loop (`batched_rpa/transposed.py:208-252`) | separate kernel work | up to 14% of a stage step, once the pipeline is compute-bound |
| 7 | Replicate pairs (4 or more) against SP+EP at 40 and 80 lanes, and a full-length recorded run | measurement | sizes the numbers above |

In the saturated stretch of `q-kb80m` the PP prefill computes 20.7K new tokens/s (3.27 forwards/s of 6,323 tokens,
measured) with its stages in a forward 56% of the time; SP+EP computes 18.3K over its whole phase at 83%. Removing the
first stage's idle with work queued (24.8% of wall) would put the PP prefill near 25K new tokens/s when saturated, about
1.2x to 1.3x SP+EP in requests/s at today's tokens per request (estimate; it assumes the stages behind keep up).

## Update 2026-12-25 01:55 UTC

Copy-ahead 1,048,576 is rejected (-4.5% requests/s, one same-hour pair). Measured with the new diagnostic lines, the first stage waits 64.6% of wall time
for an in-flight slot and only 5.6% for memory, so the ranked list above overrates freeing memory sooner. Next: what each stage waits for between
forwards. Details at the end of `MAIN_PORT.md`.

## Update 2026-12-25 03:25 UTC: recall time estimate, first AgentX pair

| | control `w-ctl80b` `j-ccc0e1df-8021-46ca-84ff` | recall time `w-rt80` `j-ea3e63d6-9a63-4ff8-994d` | gain |
|---|---|---|---|
| requests/s | 2.820 | 2.869 | +1.7% |
| tok/s per chip | 27,038 | 27,433 | +1.5% |
| interactivity p90 | 203.2 | 198.6 | -2.3% |
| interactivity p50 | 302.2 | 290.1 | -4.0% |
| TTFT mean / p90 | 11.0 / 23.7 s | 10.4 / 20.0 s | 5.5% / 15.6% shorter |
| new tokens computed per request | 5,894 | 5,629 | -4.5% |
| prompt tokens served from cache | 94.83% | 95.05% | +0.22 points |
| recalls refused as too slow (PP0) | 16 | 12 | -25% |
| KV pages in those refusals | 13,210 | 1,271 | -90% |

The estimate stops refusing large recalls and the prefill computes 265 fewer tokens per request, as predicted. +1.7% requests/s in one pair is a direction,
not a size. It stays a candidate until three more pairs agree. All four runs of the day: [`results-2026-12-25-pp-agentx.csv`](results-2026-12-25-pp-agentx.csv).

## Update 2026-12-27: three more changes adopted, the gap today

| # | Change | What it fixed | Measured gain in requests/s | Where |
|---|---|---|---|---|
| 10 | Recall time estimate: a fixed part plus a per-page part | large recalls refused as too slow although the decode's store held the prefix | +3.1% (four pairs, SE 1.1) | in the pinned tree `ded96a5168` |
| 11 | Covered-offer drop | requests waited in bootstrap for offers that brought nothing new | +1.6% (15 pairs, SE 1.0) | in the pinned tree `ded96a5168` |
| 12 | Queue bypass (junyanxu's #3104), 3 skips | a queue head too large for the free memory blocked every smaller request behind it | **+2.0% (four pairs, SE 0.5); mean TTFT -10.5%, p90 interactivity unchanged** | `muse-main-pd-pp-next`, `M_BYP=3` |

**The gap:** on the pinned tree, in the same hour, PP is at -14.8% and -10.2% requests/s against SP+EP (default cluster, 2026-12-25, without the bypass on either side). PP loses
after admission: 4.4 and 4.2 s a request against 1.6 and 1.5 s. The bypass does not touch that part. **Next:** early close, which aims at it, passed its recall checks and is ready
for AgentX. State and next steps: [handoff](../../handoff/muse-pp-prefill-2026-12-25.md), sections 8 and 10.

## 2026-12-27 08:41 UTC · Larger pool plus early close is the next candidate

Same-hour default CDK, PP8 1P:2D, 80 lanes, 900 s plus drain, bypass 3. Dropping 7.70 GiB of unused draft weights on the final stage and using a 0.92 static memory fraction increased KV capacity by 46.7%. On its own the larger pool hurt P90. Combined with early close it moved **27,991 → 30,429 total tokens/s per serving chip (+8.7%)**, 2.945 → 3.195 requests/s and 196.20 → 200.85 P90 tok/s (+2.4%). Mean TTFT fell from 9.33 to 6.19 s. Mean engine queue time fell 2.31 s. Oldest-result blocking per PP0 launch stayed near 23 ms. P90 fell 1.8% in 111 matched turns with at least 4,096 output tokens. Small responses can be buffered, so keep this split.

Single PP-only comparison, no change to the pinned tree. Use simultaneous SP+EP at each lane count for the frontier. The four-arm loop comparison is in progress. See the 08:41 entry in [the experiment log](MAIN_PORT.md).

## 2026-12-27 10:16 UTC · Large pool, early close and vote advance to matched tests

At 80 lanes in one PP-only default CDK wave, the joint change in `4bdc541b18` lifted total tokens/s/chip from 27,427.26 to 31,415.48 (+14.54%), cut mean TTFT 10.24 → 5.02 s and lowered P90 interactivity 196.19 → 176.27 (−10.15%). Result-to-release 1.93 → 0.50 s, mean post-first-token concurrency for matched long responses 14.16 → 17.64. Adding chunk sharing and relay to that stack reduced both metrics despite earlier downstream launches. See [the log](MAIN_PORT.md) for the trace and matched traffic. The same-hour SP+EP comparisons are underway. Keep the previous pin until replicated and checked.

## 2026-12-27 11:27 UTC · The pipeline holds only eight batches; the loop needs a fix before a deeper one can help

With the larger pool, early close and early vote, seven other batches are in the pipeline at 73% to 80% of the launches made while three or more requests queue (`v-mv27`, `v-mvc27`, measured). Eight in
total is the most the loop allows, and the stages compute only 64% to 73% of that time.

`--pp-async-batch-depth 3` should allow ten and did not: the last stage held each result back by as many launches as the depth, so the first stage still waited for the last stage's
launch seven back. In the two runs at depth 3, nine other batches were in the pipeline at 2% of the launches.

| Coded, not yet run on TPU | Branch | Expected at 1P:2D (*estimates*) | Owed |
|---|---|---|---|
| **The last stage sends a result after its next launch at any depth**, so that depth 5 puts twelve batches in the pipeline ([#11](https://github.com/alisachen-google/sglang-torchtpu/pull/11)) | `muse-main-pd-pp-ring` @ `5ac732a242`; without the relay `muse-main-pd-pp-early-vote-ring` @ `21bd3153d3` | launches a second +22% (replay of measured batches through the real loop); requests/s +3% to +8% at 80 lanes, +6% to +12% at 96 | recall check at that depth, AgentX pairs |
| **The decode hashes an arriving prompt once, on the array it already is** ([#12](https://github.com/alisachen-google/sglang-torchtpu/pull/12)) | `muse-main-pd-pp-offer-hash` @ `e8e5baca74`; with #11 and the early vote `muse-main-pd-pp-early-vote-ring-hash` @ `c73561cf6d` | decodes idle 2 to 3 points less; P90 +2% to +5%, requests/s up to +1% | AgentX pair; no recall check of its own (no KV is moved or named differently) |
| A resume window per 32,768 tokens, and the decode's store keeps the windows a turn needs ([#8](https://github.com/alisachen-google/sglang-torchtpu/pull/8)) | `muse-main-pd-pp-resume-points` @ `fbe4a497d7` | at most 0.8% of the computed prompt tokens | one cold compile shared with #9, recall check |
| 32 pushes to decode DRAM in flight instead of four ([#9](https://github.com/alisachen-google/sglang-torchtpu/pull/9)) | `muse-main-pd-pp-push-window` @ `49d53d6e1e` | at most 2.4% of the computed prompt tokens | the same |

**The cache is close to its ceiling with the larger pool.** 87% of the computed prompt tokens are new to the run and 5% are worded differently by the replay client; 6% could still be saved (measured,
four runs). More throughput has to come from the pipeline and from 96 or more lanes. Evidence: the entries of 11:15 and 11:25 UTC in [the log](MAIN_PORT.md).

## 2026-12-27 12:40 UTC · The hour-long comparisons

The early vote and larger KV pool on `4bdc541b18` still trail SP+EP on both **total tokens per active chip** and **P90 interactivity**. Four verified points are on the [full dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641). Each row compares only runs from its own cluster with overlapping measured time. One pair per row, with extra offload tracing on PP. All rates are tokens/s.

| Site, shape, lanes | Total/chip PP vs SP+EP | P90 PP vs SP+EP | Mean TTFT PP vs SP+EP |
|---|---:|---:|---:|
| West8 1P:1D 40 | 30,823 vs 32,739 (−5.85%) | 155.71 vs 161.47 (−3.57%) | 2.55 vs 1.64 s |
| Default 1P:2D 96 | 32,160 vs 33,393 (−3.69%) | 155.60 vs 184.42 (−15.63%) | 18.65 vs 20.75 s |

At 96 lanes PP completed 0.51% more turns but served 4.18% fewer tokens per turn. On 562 common 400K+ turns PP computed 14,395 uncached tokens per turn vs 8,042 and took 24.20 s to first token vs 15.97 s. A lower overall mean TTFT masks that penalty on long turns. On stage 0 an eighth outstanding result coincided with 467 of 977 idle seconds in matched spans, compared with 129 of 2,492 at 40 lanes. Test a deeper pipeline under load, and measure decode gaps separately at both loads. The 80-lane clients did not overlap after a restart. See the [engineering log](MAIN_PORT.md) for traces, pilot results and job IDs.

### 12:57 UTC · Reuse at 96 lanes

The full 96-lane replay makes retention important again. Of 101 common turns where PP missed over 65,536 more tokens, 85 had the equivalent source prefix in a completed request at least 120 s earlier. For 51 there is a host eviction and a decoder eviction since the last store of the same first 1,024 tokens. They account for 10.11M of 17.38M gross extra tokens. A shared beginning can name different branches. At 40 lanes PP computed slightly fewer prompt tokens in total on common turns. Measure a change to retention on the full high-load run, and check the low-load latency separately.

The first fixed-input depth-5 check of #11 on the relay tree put 12 batches in flight and improved cold throughput 18.58%, but repeat throughput fell 74.80% with two capped generations. Correct final values fell from 748 to 729 of 864. Hold #11 for replication. The table of estimates above predates the TPU validation.

## 2026-12-27 13:43 UTC · Why PP falls back within an hour, and the second depth-5 run

**Update of the two lines above.** #11 is no longer on hold from the KV side. Its second run at depth 5 (with #12) got 623 values right in the rounds that read stored KV, the six runs without it 612 to 627; the 604 of the
first run did not repeat. Cold throughput rose by 18.6% and 21.1%.

**One hour, 1P:2D, 80 lanes (measured, one pair):** PP 35,169 tok/s per chip at p90 166.4, SP+EP 38,757 at 176.3. That is -9.3% and -5.6%; requests/s -6.2%. In the first 15 minutes requests/s differ by only 0.8%.

**The cause: the store on PP's decodes has too few windows.** All 400 are taken after about 12 minutes. A stored prompt without a window cannot be continued, so the prefill computes it again: 10% to 24% of its tokens after
the first 15 minutes, on both hour-long runs.

| Fix | Setting | Store per decode | Computed tokens, replay of the 96 and the 80-lane run (*estimates*) | Owed |
|---|---|---|---|---|
| [#14](https://github.com/alisachen-google/sglang-torchtpu/pull/14), settings only | `M_WPP=12 M_SGB=92` | 59,424 pages, 619 windows, 600 GiB | -11.2%, -11.5% | recall check (running), one hour at 80 lanes |
| [#15](https://github.com/alisachen-google/sglang-torchtpu/pull/15), the store sizes itself | `M_WPP=12 M_SGB=75` (the launcher passes 16 unless told otherwise) | the same | the same | the same, cheap after #14 |
| #15, as much RAM as SP+EP's decode | `M_WPP=12 M_SGB=80` | 63,360 pages, 660 windows, 639 GiB | -11.7%, -12.6% | memory headroom of the pod |

Expected at 80 lanes over an hour: +5% to +11% requests/s, level with SP+EP (*estimate*). The statement above that the cache is close to its ceiling holds for 15-minute runs only. Details: [the gap report](PERF_GAP_REPORT.md),
section 3, and [the log](MAIN_PORT.md), 12:59 to 13:34 UTC.

### 13:44 UTC · Full PP80 and the next two comparisons

The [one-hour dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) now includes the successful PP80 replacement, 35,169.13 total tokens/s/chip, P90 166.41. Its measured interval had no overlap with SP+EP80. Keep that comparison out of the matched frontier. The 80-client store replay agrees with the 96-client replay on the direction of the change, −11.5% and −11.2% estimated work at 92:12. Independently, extending the pipeline to 12 batches with #11 and #12 cut time idle with a pending return from 18.84 to 2.88s in the fixed-input cold run. Test these separately before combining. See [the static data](PP8_STATIC_RESULTS.md) and the 13:34 and 13:44 entries in [the log](MAIN_PORT.md).

### 14:32 UTC · Both store variants passed the fixed-input reload check

[Measured results and length sensitivity](PP8_STATIC_RESULTS.md) now cover #14 and #15. The 92:12 settings on the original tree and 75:12 on #15 both yielded 59,424 pages and 619 windows per decode. The fixed test exercised reloads but did not exhaust the original store. Neither static result proves a speedup from capacity. The default cluster is testing #14 against 72:16 and SP+EP at 96, West8 is testing #11 plus #12 against SP+EP at 80. See [the log](MAIN_PORT.md) for IDs and the predeclared integrated test. No new frontier claim.

### 15:10 UTC · West8 matched 80-client rerun

The [one-hour dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) now includes f27-pp80-2 and f27-spep80-2. At decode cap 12 the original PP8 setup trails by 14.84% total tokens/s/chip, 10.58% output tokens/s/chip and 10.71% P90. The gap persists on the common 3,459.5 seconds. Among 10,738 common turns only 51 account for 11.79M of 12.06M net excess tokens computed. Perfetto also shows 483.767 s waiting on full pipeline returns. See [the log](MAIN_PORT.md) for the separate store, pipeline and decode metadata experiments. No crossover demonstrated.

### 15:19 UTC · Matched 40-client rerun

f27-pp40-2 trails f27-spep40-2 by 6.32% total, 3.45% output and 4.03% P90. At 40 clients the hit rates are within 0.01 percentage point. Matching running load, client streaming prompt length and transfer bands leaves a 0.601 ms step gap, including 0.384 ms of empty time before operations other than the two main forward programs. See [the log](MAIN_PORT.md) for the planned #11 and #12 comparison.

### 15:33 UTC · Deeper loop blocked under pressure

The West8 f27-pp80-3 attempt stalled before profiling. With a matching receive required for progress, the eight-stage CPU test reproduced a circular wait at depth 5. [Draft #18](https://github.com/alisachen-google/sglang-torchtpu/pull/18) passes this test and awaits real-acceptance TPU validation. Existing short-run speedups do not establish safe progress for an AgentX hour. See [the log](MAIN_PORT.md).

### 15:44 UTC · The pipeline can fill twelve slots

[Static fork tests](PP8_STATIC_RESULTS.md) have 383 cold and 641 repeat batches per arm. In 373 of the 383 cold starts at depth five the device already had more than eight batches in flight including the new launch. Cold throughput increased 21.63% with #11 and #12, with a 20.18% P90 loss. After excluding one entire round with a capped control response in a secondary check, repeat throughput and P90 improved 14.61% and 7.20%, with 12 fewer correct values out of 576. Keep the progress and accuracy checks for #18 before using this path on AgentX.

### 16:53 UTC · Higher throughput at 96, interactivity still behind

One matched 1P:2D triple, one hour on the default cluster. Kernel 3adf07f62c, serving code 4bdc541b18, decode cap 12, bf16. [One-hour dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641).

| Prefill and decode store | Total tok/s/chip | Output tok/s/chip | P90 tok/s | Mean TTFT s |
|---|---:|---:|---:|---:|
| SP+EP | 34,361.79 | 259.5 | 188.16 | 22.15 |
| PP8 72:16 | 33,598.80 | 266.2 | 165.65 | 20.21 |
| PP8 92:12 | 35,586.31 | 281.4 | 166.13 | 16.87 |

[Cache sizing #14](https://github.com/alisachen-google/sglang-torchtpu/pull/14) gained 5.92% total and 0.29% P90 over the PP control. Peak decode memory increased 751 → 859 GiB. PP leads SP+EP by 3.56% total but trails by 11.71% P90. The same directions hold in the shared 3,210 seconds. The full pipeline wait is still 498 seconds, and at similar streamed context sizes and concurrent load the decode step takes 1.74 ms longer in PP. See [the log](MAIN_PORT.md) for event counts, the overlapping windows and reproducible diagnostics. This is a single observation. The curve comparison remains open.

### 17:24 UTC · At 40 clients PP8 is close in P90, behind on throughput

One full default-cluster 1P:1D pair with #11 and #12, cap 12. [CDK](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) reports 31,149.17 vs 32,841.73 total tokens/s/chip (PP −5.15%), 206.1 vs 211.8 output tokens/s/chip and 184.25 vs 185.32 P90 (−0.58%). During the common interval total throughput was 2.61% behind. Of 5,402 common turns, PP spent 0.975 s more before the first token and 0.093 s less streaming on average. At matched load decode took 13.21 vs 13.04 ms per step. Queue gaps associated with large arrivals look similar in this pair. Only 16.2 seconds overlapped waits on a full pipeline. See [the experiment record](MAIN_PORT.md) for trace and KV details. Further depth-five runs use the #18 repair.

### 17:59 UTC · Isolated decode prefix lookup on West8

[Draft #12](https://github.com/alisachen-google/sglang-torchtpu/pull/12) on 40 clients raised P90 from 177.12 to 181.48 tok/s (+2.46%). After ≥200K-token arrivals the estimated empty time on the decode fell from 43.81 to 20.72 ms per request. SP+EP measured 20.76 ms. Both PP arms completed 5,143 turns over the same 3,460 seconds with virtually identical output throughput. The full hour still trails SP+EP by 4.91% total throughput and 1.78% P90. See the [three-arm results](MAIN_PORT.md) and [CDK](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641). This is one paired observation.

### 19:37 UTC · Different limits at 40 and 96

The integrated b541bcecd9 pair at 40 and cap 10 on the default site lost 4.98% total, 2.73% output and 1.31% P90. Among 5,325 matched turns, PP8 added 1.004 s to mean TTFT and saved 0.050 s while streaming. Only 18 s of 2,496 s of stage-zero gaps overlap an outstanding oldest result at full depth. At 96 and cap 12 PP8 gained 5.88% total and 13.18% output while losing 9.47% P90. The 96-client total advantage narrowed to 1.13% on the common clock. No joint win. See [full runs](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) and [the experiment log](MAIN_PORT.md) for pairing, ramp effects and transfer pressure.

### 20:32 UTC · 96 clients, NAP pilot, simultaneous four-way test

At cap 12 PP8 achieved 33,228.71 total tokens/s/chip and P90 180.40 tokens/s vs SP+EP 33,358.84 and 192.22. At cap 10 PP8 achieved 31,989.19 and 189.39 vs SP+EP 33,032.61 and 198.19. PP8 output throughput was 8.64% and 3.83% higher respectively. Total throughput depends on which interval is counted. The P90 gap persisted with matched requests. A preallocation backlog often coincided with the nominal request row limit. High KV traffic coincided with more tail stalls. The next comparisons isolate these effects. See MAIN_PORT.md for within-run evidence, client alignment and CDK IDs.

### 2026-12-28 · Cap-ten hour pairs and right-side tests

[Full details and job IDs](MAIN_PORT.md) and [fixed-answer diagnostics](PP8_STATIC_RESULTS.md). At 80 clients on West8, PP vs SP+EP changed total throughput −0.29%, output +2.15%, P90 −7.33%. At 96 on default, +3.03%, +7.98%, −8.40%. Both used integrated b541bcecd9, 1P:2D, 12 active chips. At 80 clients the average decode service gap remains 0.651 ms at matched load. At 96 the prefill recompute attribution assigns 22.0% of computed tokens to evictions on PP vs 10.2% on SP+EP. No joint win. Check the fused bf16 path, including the low-cap regime, and validate whether a larger compiled prefill bucket is actually faster given the same prefix work.

[Original full dashboard](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) and [Dec 19 VR200 overlay](http://go/cdk-portal/dash/d-f6d68140-0323-4133-aca9). Both track the PP8 and SP+EP frontier sheets. The new single-host series are separate experimental points with one dropped record apiece.

### 2026-12-28 · Integrated PP8 at 80 and 56 clients

[Measurements, IDs and reproduction](MAIN_PORT.md). The West8 cap-14, 1P:2D hour reached **38,747.35 tok/s/chip at P90 181.12**. Against concurrent SP+EP the direction was +3.53% total, +8.47% output, −12.37% P90. One SP+EP DNS failure limits the comparison. Only PP was added to the chart. Matching by decode load and active prompt length narrowed the step-time gap from 1.263 to 0.229 ms. Verify scheduling and KV load balance next.

At 56 clients and two decode rows per replica, 1P:3D reached **20,967.57 tok/s/chip at P90 397.00**. The PP arm had no concurrent reference. The PP points remain below the cost-adjusted VR200 line. [Stage compression #26](https://github.com/alisachen-google/sglang-torchtpu/pull/26) and [bounded PP load-ahead #27](https://github.com/alisachen-google/sglang-torchtpu/pull/27) are in fixed-input testing. Neither is enabled in these results.

### December 28, 23:14 UTC. Lossless decode storage

[Draft #28](https://github.com/alisachen-google/sglang-torchtpu/pull/28#issuecomment-8167370217) on #26 reduced 200 MiB CPU restore from 182.94 to 46.61 ms with four workers. The 96-client trace replay estimates 0.67% fewer computed tokens at the proposed stage size. This is within the replay error. No measured TPU gain yet. [Method and limitations](MAIN_PORT.md).

**[Default PP kernel integration](PP8_STATIC_RESULTS.md)**. On the fixed reuse workload, PP0 service fell from 24.90 to 22.67 µs per new token. Total throughput rose 9.0% but output throughput fell 13.8% and P90 fell 14.9%. No production gain established. Keep the earlier kernels as the reference for routing tests.
