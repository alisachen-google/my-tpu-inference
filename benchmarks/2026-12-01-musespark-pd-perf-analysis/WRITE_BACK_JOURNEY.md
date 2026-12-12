# Write-back on the P/D prefill: optimization journey and design

Muse Spark, P/D disaggregated serving on TPU7x. Prefill TP8 megakernel, HiCache with a device KV pool
(5.0M tokens) and a host RAM tier, policy `write_back`. This document follows one question from first
measurement to the current code: **why does the prefill device sit idle while requests are queued, and how
do we remove that without losing cache hits?**

State: 2026-12-12. Day-by-day log: `MAIN_PORT.md`. Policy comparison: `skills/hicache-write-policy/SKILL.md`.
Idle audit method: `skills/tpu-device-idle-audit/SKILL.md`.

## 1. The two write policies in one picture

| | `write_back` | `write_through` |
|---|---|---|
| When KV is copied device → host | when it is evicted from the device | when it is inserted in the cache |
| Cost at eviction | copy + wait for the acknowledgement | none (the copy exists) |
| Host tier holds | only what left the device | everything, including what is still on the device |
| Distinct KV the two tiers hold | device + host (about 17.3M tokens at 72 GB) | host only (about 12.3M tokens) |
| Fails when | the prefill is at its limit: the wait idles the device | the host tier is small: useful KV is pushed out |

Write-back keeps more distinct KV, so it has the better hit rate. Its price is the wait at eviction. Every
step of this journey is an attempt to keep the first and remove the second.

## 2. The cycle we started from

The prefill scheduler runs an overlap loop: while the device executes forward N, the scheduler prepares
batch N+1. With write-back, preparing a batch that needs device pages means evicting first.

```mermaid
gantt
    title Baseline write-back: one scheduler cycle (ms)
    dateFormat x
    axisFormat %L
    section Device
    Forward N                         :active, d1, 0, 320
    idle (nothing launched)           :crit, d2, 320, 365
    Forward N+1                       :active, d3, 365, 685
    section Scheduler
    pick victim, issue backup copy    :s1, 0, 15
    wait for backup acknowledgement   :crit, s2, 15, 350
    allocate pages, launch batch N+1  :s3, 350, 365
    section Copy channel
    copy parked behind forward N      :done, c1, 15, 320
    device to host copy               :c2, 320, 350
```

```
device     |======== forward N ========|..idle..|======== forward N+1 ========|
scheduler  |evict| wait for backup ack ......... |alloc+launch|
copy                parked until forward N ends  |copy|
                                                 ^ the batch is late by the copy + bookkeeping
```

Measured (one-hour AgentX, 1P:1D, 64 lanes): the prefill was idle with requests queued about 20% of the
time; the scheduler spent 48 to 51 s of every 60 s inside "choose the next batch", almost all of it waiting
for a backup acknowledgement.

## 3. Journey

Serving numbers are tok/s per chip on 1P:1D at 64 lanes unless noted; controls at that point are 29,750 to
30,360 tok/s per chip and 1.82 to 1.85 requests/s. Static numbers are from the stress workload of section 5.

| # | Step | What it changed | Result | Verdict |
|---|---|---|---|---|
| 1 | Copy-ahead (32,768 tokens) | copy likely victims to host before they are evicted | part of the baseline; holds one window-slice victim | kept |
| 2 | Free-ahead (262,144 tokens) | keep free pages in the full-KV pool | part of the baseline; does not cover the window-slice pool | kept |
| 3 | Backups not held behind the write horizon (PR #2767) | a backup of old pages may run under a newer forward | part of the baseline | kept, draft PR |
| 4 | Larger copy-ahead (262K) | copy more ahead | 28,599 (-4% to -6%): the wait moved to the load copy (`h2d_blocked` 12.5%) | dropped |
| 5 | Deferral v1 (PR #2851 first version) | leave a turn that needs a host load in the queue, run the others | 28,492 to 28,934 (-2% to -3.5%); 1P:2D -4% to -13% | regression |
| 6 | Stress dataset built to hit the case | reproduce the regression in minutes | rounds 55 / 101 / 115 s against 36 / 44 / 54 s; hit rate 0.574 → 0.433 | cause found: the deferred turn lost its unpinned host prefix and waited ~14 batches |
| 7 | Deferral fixes | pin the deferred turn's host prefix, bound of 4 batches, room only from free host room, busy-channel gate | static: no turn loses its prefix; deferral fires on 1 to 3 turns, refused 25 to 49 times | safe, neutral |
| 8 | Room may evict host (tunable on) | let the deferral free host room | static rounds 46 / 63 / 114 s, hit rate 0.57 → 0.49 | harmful, stays off |
| 9 | Early load | issue the deferred turn's load when room is free, admit after the ack | static: never fired under host pressure | safe, untested in effect |
| 10 | Batched window backups | issue all of a victim's copies, wait once | waits per eviction 2 → 1; total wait unchanged | neutral |
| 11 | Default-on, no flags | steps 7, 9, 10 and extend deferral become write-back behaviour | static vs base: rounds, hit rate, errors unchanged | no regression |
| 12 | Diagnosis | read the fence and the timers | the wait is the **rest of the running forward** (95%), not the copy; all of it from window-slice backups | root cause |
| 13 | Allocation reserve | issue window-slice backups one forward early, allocate from free pages | static idle 6% → 1%; waits behind a forward 150 → 1-3 per min; rounds flat | idle fixed, speed not |
| 14 | `write_through` (for comparison) | no wait at eviction | 64 lanes 30,984 (+2% to +4%); 1P:2D 72 lanes 22,860 vs 20,270 (+12.8%); 2P:3D 112 lanes 28,387 vs 26,663 (+6.5%, TTFT p90 23.0 → 11.2 s) | wins where the prefill is the limit and host RAM is ample |
| 15 | Chunk-cap take-back | a chunk capped for waiting requests runs full size when none joined | static: +15% to +20% tokens/s, but hit rate 0.75 → 0.70, short prompts 1.5 → 2.1 s, rounds flat | removed (regresses two metrics) |
| 16 | Memory diagnosis | pool sizes, locks, demand | the static workload is bounded by host full-KV room (hits) and device full-KV room (admission), not by the scheduler | scheduler headroom exhausted on this workload |

## 4. Root cause

Three facts from the code and the logs (step 12):

1. **The acknowledgement waits for the forward, not for the copy.** A backup reads device pages. If a
   running forward may still write those pages, the KV free fence parks the read until that forward ends.
   Per minute: 143 to 150 device syncs, about 320 ms each, about 95% of all `ack_wait`. An unfenced copy of
   the same size costs a few tens of milliseconds.
2. **All of it comes from window-slice backups.** The victims are internal nodes whose sliding-window slice
   the eviction walk drops. The free-ahead reserve covered only the full-KV pool; the full pool was 8% to
   36% used while the window pool was short on every batch.
3. **Only one victim was copied ahead per batch.** The refill's copy locks the walk's first victim; the
   eviction a few milliseconds later takes the next one and backs it up synchronously. Counts per minute:
   168 batches, 183 copies ahead, 189 synchronous copies.

What cannot be removed: a victim's pages are not reusable before its copy is acknowledged on every rank.
What was only ordering: the copy was issued in the same step as the allocation that needed it.

## 5. The static workload

Built to reach the case in minutes (`repro/kvfast.sh`, stress mode): 24 conversations that grow to 130K to
140K cached tokens, 8 at a time, 4 rounds, 48 fresh prompts of about 150 tokens mixed into each round, host
tier deliberately small (16 GB) so it is full. Round 1 fills the cache; rounds 2 to 4 are the measurement.
Idle is the share of rounds 2 to 4 spent in gaps between consecutive forwards, excluding gaps with an empty
queue. Each run also scores right answers per round against the control.

| Run | Rounds 2 / 3 / 4 (s) | Idle in 5-500 ms gaps | Hit rate | Errors |
|---|---|---|---|---|
| control `ub-kv4-ctl` | 35.9 / 44.6 / 54.8 | 6.7% | 0.590 | 0 |
| control `ub-kv5-ctl` | 35.8 / 44.8 / 56.1 | 6.1% | 0.574 | 0 |
| base, no deferral code `ub-kv6-base1` | 36.3 / 46.4 / 61.0 | 5.6% | 0.564 | 0 |
| base, no deferral code `ub-kv6-base2` | 38.0 / 46.7 / 54.6 | 6.1% | 0.574 | 0 |
| default-on `ub-kv6-new1` | 31.9 / 44.9 / 54.7 | 6.4% | 0.582 | 0 |
| default-on `ub-kv6-new2` | 36.3 / 47.6 / 54.6 | 5.7% | 0.575 | 0 |
| **+ allocation reserve `ub-kv7-res1`** | 39.5 / 50.1 / 55.6 | **1.0%** | 0.574 | 0 |
| **+ allocation reserve `ub-kv7-res2`** | 38.2 / 47.3 / 61.8 | **0.9%** | 0.564 | 0 |
| `write_through` `ub-kv4-wt` | 68.5 / 93.2 / 95.2 | 0.2% | 0.365 | 0 |

Round 4 is bimodal (about 55 or 61 s) in the base as well; single-run differences there are noise.

## 6. Design: the cycle now

### 6.1 Allocation reserve (step 13)

Once a pool has needed an eviction, keep N batches of new tokens free in it (N = 4,
`SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES`; the batch size is the largest of the last 16 batches). The
refill runs at the cache's regular poll, right after a batch is launched.

```mermaid
gantt
    title With the allocation reserve (ms)
    dateFormat x
    axisFormat %L
    section Device
    Forward N                              :active, d1, 0, 320
    Forward N+1 (launched from free pages) :active, d2, 322, 640
    Forward N+2                            :active, d3, 642, 960
    section Scheduler
    form batch N+1 from the reserve        :s1, 0, 20
    issue backups for batch N+3's room     :s2, 20, 35
    wait for forward N's result            :done, s3, 35, 320
    form batch N+2 from the reserve        :s4, 322, 342
    issue backups for batch N+4's room     :s5, 342, 357
    section Copy channel
    copies issued at N, parked             :done, c1, 35, 320
    copy runs under forward N+1            :c2, 322, 352
    acknowledged, pages join the reserve   :milestone, c3, 352, 352
```

```
device     |======== forward N ========|======== forward N+1 ========|======== forward N+2 ====
scheduler  |form N+1|issue copies for N+3| wait for result |form N+2|issue copies for N+4| ...
copy                 parked ............ |copy| -> ack: pages free two batches after they were chosen
reserve    [####] -> take a batch -> [###.] -> ack arrives -> [####]
```

Rules that keep it correct:

- A page is never reused before its backup is acknowledged on every rank; a reserve copy's victim stays
  locked until then.
- The reserve takes exactly the victims an eviction of the same size would take, in the same order; only
  the time changes.
- If the reserve is empty, the batch takes today's synchronous path. If a pool's walk frees nothing, that
  pool's reserve is dropped for good and reported (`window reserve dropped`).
- All ranks issue the copies at the same loop point; no local clock decides anything.

Measured per minute on the static workload: 235 batches, 162 served from free room, 73 evicted for room of
which 57 waited for a copy that was already issued (about 35 ms each); waits behind a running forward 2
(from about 150); scheduler time choosing a batch 7 to 12 s (from 38 to 51 s).

### 6.2 Deferral and early load (steps 7 and 9)

For a turn whose cached KV must be loaded from host RAM when the device has no room for it:

```mermaid
flowchart TD
    A[Turn X needs a host load] --> B{Device room free?}
    B -- yes --> C[Issue the load now<br/>pages stay out of the tree]
    B -- no --> D{Can room be freed<br/>from free host room?}
    D -- no --> E[Admit X the normal way<br/>batch waits]
    D -- yes --> F[Pin X's host prefix<br/>leave X in the queue]
    F --> G[Run the batch with the other turns]
    G --> H{Room free now<br/>or 4 batches passed?}
    H -- room free --> C
    H -- 4 batches --> E
    C --> I[Load copy runs under<br/>other turns' forwards]
    I --> J[Ack on every rank:<br/>commit pages to the tree]
    J --> K[Admit X: its forward<br/>starts with nothing to wait for]
```

```
before   |== forward N ==|...wait: room + load copy for X...|== forward N+1 (X and others) ==|
after    |== forward N ==|== forward N+1 (others) ==|== forward N+2 (X) ==|
                          load copy for X runs here ^
```

On the static workload this path almost never fires, because the host tier is full and room cannot be
freed without evicting host KV (allowing that was step 8, which is harmful). It is safe and default, and it
is not where the measured gain comes from.

### 6.3 Batched window backups (step 10)

```
before   evict victim A: copy -> wait | evict victim B: copy -> wait | allocate
after    copy A, copy B -> wait once                                 | allocate
```

### 6.4 What write-back now looks like next to write-through

| Per minute, static workload | write-back, start | write-back, now | `write_through` |
|---|---|---|---|
| Scheduler time choosing the next batch | 38 to 51 s | 7 to 12 s | 3 to 4 s |
| Scheduler time waiting for the forward | 7 to 17 s | 39 to 48 s | 53 to 54 s |
| Waits behind a running forward | about 150 | 1 to 3 | 0 |
| Device idle in 5-500 ms gaps | 5.6% to 6.7% | 0.9% to 1.0% | 0.2% |
| Hit rate | 0.56 to 0.59 | 0.56 to 0.57 | 0.37 |

### 6.5 The improvement curve for device idle

Static workload, rounds 2 to 4, idle in 5-500 ms gaps between forwards (mean of the runs in section 5).

```mermaid
xychart-beta
    title "Prefill device idle between forwards (%)"
    x-axis ["baseline", "deferral+fixes", "default-on", "reserve", "write_through"]
    y-axis "idle %" 0 --> 7
    bar [6.1, 5.8, 6.1, 0.95, 0.2]
    line [6.1, 5.8, 6.1, 0.95, 0.2]
```

```
idle between forwards, % of the cached rounds
1. write-back baseline (4 runs)                 6.1  ##############################
2. + deferral, pin and bound fixes (2 runs)     5.8  #############################
3. + extends, batched backups, early load,
   default-on, no flags (2 runs)                6.1  ##############################
4. + allocation reserve (2 runs)                0.95 #####
   target: write_through (1 run)                0.2  #

scheduler seconds per minute spent choosing the next batch
1. write-back baseline                          44.5 ##############################
3. default-on                                   42.5 #############################
4. + allocation reserve                          9.5 ######
   target: write_through                         3.5 ##
```

Steps 2 and 3 are inside the run-to-run spread of the baseline (5.6% to 6.7%): they made the path safe, not
faster. Step 4 is the one that moved the curve: 84% of the idle removed, 0.75 points from the target.

## 7. What the idle fix did not buy, and why

Rounds did not get faster with the reserve. The device is 96% busy instead of 90%, but it runs about 30%
more forwards (563 to 571 against 432 to 445), each smaller (4.5K to 4.7K new tokens against 5.9K to 6.0K),
for the same 17.6K to 18.7K new tokens per second.

Working explanation, being verified: the old wait delayed forming the next batch until the running forward
was nearly done, so each batch collected more of what had arrived. Ready early, the scheduler launches what
is queued at that moment, and every small forward pays the fixed cost of a forward (floor about 140 ms, and
each chunk of a long conversation attends over its 130K context).

Lesson: **device idle is not the metric; new tokens per device-second and round time are.** Removing a wait
that was accidentally doing useful batching exposes the batching as the next problem.

## 7.5 Impact on end-to-end performance: an estimate

No AgentX result of the reserve exists yet (the pairs are running), so this section is an estimate with its
inputs shown. It will be replaced by the measurement.

### How idle on the prefill turns into end-to-end numbers

```mermaid
flowchart LR
    A[Eviction wait removed] --> B[Prefill device busy<br/>instead of idle]
    B --> C{Batches as efficient<br/>as before?}
    C -- yes --> D[More prompt tokens<br/>per second]
    C -- no: smaller batches --> E[Same tokens per second<br/>no gain: static result]
    D --> F{Is the prefill<br/>the limit?}
    F -- yes: 1P:2D, 2P:3D,<br/>1P:1D past the knee --> G[More requests per second<br/>lower TTFT]
    F -- no: decode-bound --> H[TTFT lower only]
    G --> I[Decodes carry more requests:<br/>throughput up, interactivity<br/>moves down the curve]
```

The fix acts on one quantity: prefill requests per second. Throughput per chip follows it only where the
prefill is what limits the system, and interactivity then falls along the curve because the decodes carry
more concurrent requests. So the gain must be read at equal interactivity, not at equal lanes.

### Inputs (all measured)

| Input | Value | Source |
|---|---|---|
| Prefill idle with requests queued, write-back, 1P:1D 64 lanes | about 20% | one-hour AgentX |
| Same with `write_through` | 1.3% | one-hour AgentX |
| Static: idle between forwards, base → reserve | 6.1% → 0.95% | section 5 |
| Static: new tokens per second, base → reserve | 18.3K-18.7K → 17.6K-18.2K (flat) | section 5 |
| `write_through` against write-back, 1P:1D 64 lanes | +2% to +4% tok/s per chip, 1.88 against 1.82-1.85 req/s | same queue |
| `write_through` against write-back, 1P:2D 72 lanes | +12.8% tok/s per chip, +12.3% req/s, p90 interactivity 209 → 163 | same queue |
| `write_through` against write-back, 2P:3D 112 lanes | +6.5% tok/s per chip, +4.3% req/s, TTFT p90 23.0 → 11.2 s | same queue |
| Extra prompt tokens `write_through` recomputes, 64 lanes | 34.4M against 30.8M-32.2M uncached (+7% to +11%) | OFFLOAD_TRACE.md, B |
| Who is the limit at 1P:1D, 48-52 lanes | the decode (91% to 94% busy); the prefill is 44% to 46% idle because the work needs chips 1 : 1.7 | README 17.7 |
| Roofline with no idle and chips in the ratio the work needs | 3.35 chip-seconds per request (1P:1D today: about 4.2) | README 17.7 |

`write_through` is the natural experiment: it removes the same wait, and pays for it with a lower hit rate.
Write-back with the reserve aims at the same removal without that payment.

### Estimate

| Layout, load | Low: batching loss holds in serving | Central: equals `write_through`'s gain | High: also keeps write-back's hit rate |
|---|---|---|---|
| 1P:1D, 48-52 lanes (best point; decode-bound) | 0% | 0% to +2% req/s; TTFT lower | +2% to +3% (the decode is 91% to 94% busy) |
| 1P:1D, 64 lanes (past the knee) | 0% | +2% to +4% tok/s per chip | +5% to +8%, capped by the decode |
| 1P:2D, 72 lanes (prefill is the limit) | 0% | about +13% tok/s per chip | +18% to +22% |
| 2P:3D, 112 lanes | 0% | about +6% tok/s per chip, TTFT p90 about halved | +12% to +15% |

How each column is derived:

- **Low.** The static workload: the device got busier (90% → 96%) and tokens per second did not move,
  because forwards became smaller. If serving behaves the same, the gain is zero until batch formation is
  fixed (step 15). AgentX has a deeper queue and 56% of batches already at the token cap, so this is the
  pessimistic end.
- **Central.** The wait removed is the one `write_through` removes, so its measured gain is the reference.
- **High.** `write_through` computed 7% to 11% more prompt tokens for the same requests. Write-back does not
  pay that, so its prefill request rate could be higher by about that factor on top: (1 + central) × 1.07 to
  1.11. This assumes the reserve reaches `write_through`'s idle level in serving (static: 0.95% against 0.2%)
  and that the reserve's earlier eviction of window slices does not cost hits (static: hit rate unchanged).
- **Ceiling.** At 1P:1D the decode is the limit, so most of the prefill's idle there is ratio idle (4 prefill
  chips for work that needs 1 : 1.7), which no eviction fix removes. The fix pays in the layouts that give the
  prefill more decode to feed: 1P:2D and 2P:3D. The roofline of 3.35 chip-seconds per request needs both the
  right ratio and no idle.

### Measured: 1P:1D (2026-12-12, nap queue, 2,700 s, offload on, base = same branch without this work)

| Run | Lanes | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 (s) | Hit rate | Errors |
|---|---|---|---|---|---|---|---|
| base `ub-ax-base52` | 52 | 33,511 | 1.880 | 132.4 / 152.0 | 5.2 / 12.0 | 0.9513 | 1 |
| reserve `ub-ax-new52` | 52 | 33,230 | 1.867 | 127.1 / 150.4 | 5.4 / 12.5 | 0.9508 | 3 |
| gain | | -0.8% | -0.7% | -4.0% / -1.1% | +4% / +4% | -0.05 pt | |
| base `ub-ax-base64` | 64 | 29,929 | 1.836 | 119.6 / 141.7 | 16.6 / 30.3 | 0.9387 | 6 |
| reserve `ub-ax-new64` | 64 | 30,292 | 1.854 | 120.8 / 140.9 | 16.2 / 29.6 | 0.9399 | 6 |
| gain | | +1.2% | +1.0% | +1.0% / -0.6% | -2% / -2% | +0.12 pt | |

Prefill scheduler, per 60 s mid-run:

| | base 52 | reserve 52 | base 64 | reserve 64 |
|---|---|---|---|---|
| waiting for a backup acknowledgement | 10.3 s | 2.6 s | 15.8 s | 6.9 s |
| choosing the next batch (total) | 16.3 s | 14.8 s | 23.0 s | 14.7 s |
| waiting for the forward's result | 24.4 s | 26.2 s | 20.8 s | 28.1 s |
| batches served from free room | | 84% | | 68% |
| waits behind a running forward (45 min) | | 11 | | 27 |

The mechanism works in serving (acknowledgement waits down 56% to 75%, hit rate unchanged), and at 1P:1D it
buys nothing end to end, as the estimate said: the decode is the limit there. Both pairs are inside run-to-run
noise except the p90 interactivity at 52 lanes (-4.0%), which is a single pair and needs a repeat before it is
called noise or a regression. In serving the base's wait was 10 to 16 s per minute, a third of what the static
workload showed (38 to 51 s), so the static test overstated the prize. 1P:2D pairs (`ub-ax2-*`, 60 and 72
lanes), where the prefill is the limit, are running.

### Measured: 1P:2D (2026-12-12, nap queue, 2,700 s, offload on, 12 chips)

| Run | Lanes | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 (s) | Hit rate | Errors |
|---|---|---|---|---|---|---|---|
| base `ub-ax2-base60` | 60 | 24,159 | 2.118 | 190.1 / 298.9 | 10.8 / 29.5 | 0.9423 | 0 |
| reserve `ub-ax2-new60` | 60 | 24,478 | 2.146 | 186.2 / 284.7 | 10.5 / 28.1 | 0.9415 | 0 |
| gain | | +1.3% | +1.3% | -2.1% / -4.8% | -3% / -5% | -0.08 pt | |
| base `ub-ax2-base72` | 72 | 21,134 | 1.881 | 185.9 / 286.9 | 22.5 / 62.3 | 0.9275 | 2 |
| reserve `ub-ax2-new72` | 72 | 21,073 | 1.830 | 198.0 / 286.9 | 23.0 / 58.3 | 0.9288 | 8 |
| gain | | -0.3% | -2.7% | +6.5% / 0% | +2% / -6% | +0.13 pt | |

Prefill scheduler, per 60 s mid-run:

| | base 60 | reserve 60 | base 72 | reserve 72 |
|---|---|---|---|---|
| waiting for a backup acknowledgement | 15.3 s | 7.2 s | 17.0 s | 5.8 s |
| choosing the next batch (total) | 26.4 s | 17.8 s | 24.9 s | 14.8 s |
| waiting for the forward's result | 19.1 s | 27.3 s | 22.7 s | 32.0 s |
| new prompt tokens per second | 19.4K | 19.8K | 22.7K | 22.2K |
| batches served from free room | | 74% | | 72% |

**The central estimate is wrong; the low column holds.** The wait is gone from the scheduler (acknowledgement
waits down 53% to 66%) and the time went straight into waiting for the forward: the prefill computes the same
19K to 23K new tokens per second with or without the fix. In serving the eviction wait was overlapping the
running forward, not idling the device. The prefill is **compute-bound**, and its request rate is set by how
many prompt tokens it must compute per request, that is by the hit rate: 0.942 at 60 lanes gives 2.12
requests/s, 0.928 at 72 lanes gives 1.83 to 1.88.

Consequences:

- The reserve is correct and harmless (hit rate unchanged, no metric outside noise) but it is **not** a
  throughput feature. It does not earn a place in a PR as a performance change.
- The `write_through` gain at 1P:2D (22,860 tok/s per chip, 1.987 req/s) is smaller than first reported:
  against today's base (21,134, 1.881) it is +8% and +5.6%, and two identical write-back bases differ by 4% to
  6% (20,270 and 21,134; 1.769 and 1.881). It needs a repeat before it counts.
- **1P:2D runs better at 60 lanes than at 72 on every metric** (24.2K to 24.5K tok/s per chip at p90 186 to
  190, against 21.1K at 186 to 198): 72 lanes is past the prefill's knee. At p90 near 188 the 1P:1D curve gives
  about 22.9K (between its 24- and 32-lane points), so 1P:2D at 60 lanes is about 6% above it.
- The lever on the prefill is now the tokens it must compute: cache capacity and hit rate (host tier, the
  offload's coverage and recall), not waits.

### Measured: 2P:3D (2026-12-12, nap queue, 2,700 s, offload on, 20 chips, 112 lanes)

| Run | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 (s) | Errors |
|---|---|---|---|---|---|
| base `ub-2p3d-ctl` (morning) | 26,663 | 4.309 | 151.1 / 245.8 | 8.6 / 23.0 | 6 |
| base `ub-ax3-base112` | 26,959 | 4.291 | 156.4 / 223.0 | 7.7 / 18.2 | 0 |
| `write_through` `ub-2p3d-wt` (morning) | 28,387 | 4.496 | 148.2 / 214.9 | 6.3 / 11.2 | 2 |
| reserve `ub-ax3-new112` | 29,397 | 4.575 | 150.2 / 206.6 | 5.1 / 11.4 | 5 |
| reserve against `ub-ax3-base112` | +9.0% | +6.6% | -4.0% / -7.4% | -34% / -37% | |

Per prefill, per 60 s: acknowledgement wait 7.6 and 15.0 s (base) → 3.4 and 3.2 s (reserve); new tokens per
second 16.3K + 19.7K = 36.0K (base) → 18.4K + 18.4K = 36.8K (reserve, +2.4%); hit rate 0.946 / 0.937 → 0.949 /
0.940.

This is the one layout where the reserve run is ahead by more than the spread of its bases (the two bases agree
within 1.1%). It is **one run**, and the mechanism is not shown: the prefills computed only 2.4% more tokens,
while requests per second rose 6.6%, and the base's two prefills were unevenly loaded where the reserve's were
even. Two repeats of the reserve and one more base are running (`ub-ax4-*`). Not claimed until they agree.

**Repeats (same day): the 2P:3D gain did not hold.**

| 2P:3D, 112 lanes | tok/s per chip | req/s | p90 interactivity | TTFT p90 (s) | Errors |
|---|---|---|---|---|---|
| base, three runs | 26,663 / 26,959 / 28,356 | 4.309 / 4.291 / 4.550 | 151.1 / 156.4 / 153.5 | 23.0 / 18.2 / 15.9 | 6 / 0 / 0 |
| reserve, three runs | 29,397 / 29,010 / 26,184 | 4.575 / 4.510 / 4.153 | 150.2 / 150.6 / 159.0 | 11.4 / 11.6 / 22.0 | 5 / 1 / 5 |

The groups overlap completely; identical 2P:3D runs differ by up to 10% (which prefill gets the heavier
sessions). One pair cannot show a gain of this size at 2P:3D. **Verdict over all three layouts: the reserve and
the default-on deferral are correct, leave the hit rate unchanged, and give no demonstrated throughput gain.**
The earlier `write_through` gains at 1P:2D and 2P:3D were single pairs against single controls and are inside
the same spread: they are withdrawn until repeated.

### What it means against the targets

- Against aggregated serving at equal interactivity (p90 about 125): P/D is at 34,004 tok/s per chip against
  39,715 aggregated, a 14% gap. The central estimate at 1P:1D near the knee does not close it; the high
  estimate at 2P:3D (28,387 → about 32,000 at p90 148 to 155) narrows the 2P:3D gap to aggregated from 14%
  to a few percent. The idle fix alone is not expected to pass aggregated.
- Against VR200 the gap is far larger than anything on this path; this work moves the P/D curve by percent,
  not by multiples.
- The certain benefit is latency: where the prefill is past its knee, time to first token falls sharply
  (2P:3D: p90 23.0 → 11.2 s with the same wait removed).

### What would prove the estimate wrong

- Reserve AgentX run with prefill idle-with-queue still near 20%: the reserve does not keep up at serving
  demand (check `served from free room` against `evicted for room` on the defer diag line).
- Idle gone but requests per second flat and batches smaller than the base: the low column, and batch
  formation is the next fix.
- Hit rate below the base: the reserve evicts window slices too early; lower
  `SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES` from 4 to 3.

## 7.6 Why the rounds did not move, and where the limit is now

The "formed too early" explanation of section 7 was wrong. Measured from the batch sequences:

- Batches were formed at the same point of the cycle before and after the reserve; the old wait delayed the
  launch, not the decision. Short prompts running alone are 14 to 16 batches of 430 to 570 in every run.
- The small forwards are **capped chunks**: chunk sharing (`prefill_chunk_share_min_tokens: 1024`) caps a
  long prompt's next chunk to leave batch room for waiting requests; when none joins, a 1,024 to 3,072-token
  forward runs at nearly the cost of a full one (150 to 176 ms against 354 ms for 8,192 tokens).

| Cached rounds | base (2 runs) | reserve (2 runs) |
|---|---|---|
| capped chunks that ran alone / batches | 141/444, 134/430 | 308/569, 274/560 |
| device time in them | 28 s, 25 s | 51 s, 45 s |
| lone full chunk, ms per period | 378, 388 | 354, 355 |

The reserve made full chunks faster; twice as many capped chunks used the gain up. 73 of 75 unused caps per
minute ended because the waiting request was refused **for memory**.

Step 15 (let the chunk take back a cap nobody used) raised the rate to 21K tokens/s but lost the waiting
request's own host prefix more often (host-hit admissions 55-57 → 52 of 72; hit rate 0.74-0.75 → 0.70) and
slowed short prompts (1.5 → 2.1 s), because full chunks take device room seven times faster while the head
request waits unpinned. Removed.

Where the limit is on this workload (pool sizes of the static configuration):

| Pool | Size | Demand |
|---|---|---|
| Device full KV | 524,288 tokens | one 135K-145K conversation takes 26% to 28%; 3.6 fit, 8 run at a time |
| Device window slices | 32,768 tokens | the reserve's 4-batch target (33.8K) is larger than the pool: it holds about 2 batches free |
| Host full KV | 2.73M tokens | 24 conversations need 3.25M to 3.48M: at least 13 of 72 turns must recompute (measured 15 to 17) |
| Host window slices | 407,808 tokens | |

Hit rate is bounded by host full-KV room, admission by device full-KV room. **The scheduler has no headroom
left on this workload**; the capped forwards are the prefill pacing itself while the head request waits for
room. Levers that remain are memory and ordering, not waits:

- Host pool split: `hicache_swa_fraction` 0.3 → 0.2 gives host full KV about 3.13M tokens; forced recomputes
  13 → about 5 of 72, rounds 2 to 4 from about 143 s to an estimated 75 to 85 s. Configuration only; risk: a
  smaller host window pool.
- Clamp the window reserve target to what the pool can hold (stops 5K to 6K futile walks a minute).
- Take-back done right: pin the memory-refused head request's host prefix and let short prompts pass it
  under the 4-batch bound first; then the +15% rate could become about -15% round time.

## 8. Open

1. Pin the memory-refused head request's host prefix and let short prompts pass it; then revisit the chunk-cap
   take-back (section 7.6). Clamp the window reserve target to the pool.
2. AgentX pairs of the reserve against its base (1P:1D, 52 and 64 lanes, offload on): running. AgentX has a
   deep queue and 56% of batches at the cap, so the small-batch effect should be weaker there.
3. The remaining 1%: 73 of 235 batches still evict for room; the window reserve averages 17K of a 33.8K
   target.
4. Whether free-ahead was in effect in the static runs (its start-up line is missing from the kept logs).
5. `test_prefill_result_polling.py` fails on the base branch (fake schedulers lack `req_to_token_pool`);
   not from this work, not yet investigated.

## 9. Code

Local branch `muse-main-defer-load` (not pushed; on `muse-main-best-offload-diag`):

| Commit | What |
|---|---|
| `6d24220dd3` … `d1b4014ec1` | deferral, extend deferral, batched window backups, fixes (pin, bound, host room, busy channel) |
| `a9adf558e9` | early load (pages out of the tree until the all-rank ack) |
| `9fcd768e84` | diag wrapper passes later keyword arguments through (found by the static test) |
| `d434894fe8` | the four on/off switches removed: default behaviour of a write-back P/D prefill |
| `e819235382`, `c2de462a8f` | allocation reserve and its wiring |
| `0511d2c9e1` | diag: batches served from free room / evicted for room / waited behind a running forward |

Tunables (no on/off flags): `SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES` (4),
`SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_BATCHES` (4), `SGLANG_TPU_PREFILL_DEFER_BUSY_COPY_TOKENS`,
`SGLANG_TPU_PREFILL_DEFER_EXTEND_AHEAD_CHUNKS` (4), `SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST` (off).

Upstream: draft PR sgl-project/sglang-torchtpu#2851 holds the first version of the deferral only; it will be
updated when the AgentX pairs pass the no-regression rule on every metric.

## 10. Process lessons

- Build the static workload first. It reproduced in six minutes a regression that cost three one-hour runs
  to see, and it found a crash (a diag wrapper with a fixed signature) before any serving run.
- A feature that never fires is not a pass: report how often it fired next to the result.
- Check the measurement window. "71% busy" for one run was a window that ended at a 1-token probe batch.
- Controls in the same place and of the same length, twice: round 4 alone varies by 10% between identical
  runs.
- Write the prediction before the run. The reserve's idle prediction held and its speed prediction failed,
  and the failed half is what pointed at batch formation.
