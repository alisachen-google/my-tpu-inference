---
name: hicache-write-policy
description: Choose and test the HiCache write policy (write_back, write_through, keeping host duplicates, copy-ahead) for a TPU serving engine, in particular a P/D prefill. Use when a prefill is idle with requests queued, when eviction or backup waits show up in the scheduler stages, when a layout has more decode than one prefill can feed (1P:2D, 2P:3D), or before closing a cache-policy experiment as "no gain".
---

# HiCache write policy on a P/D prefill

The policy decides when KV is copied from device memory to host RAM. It does not change what is cached; it
changes where the engine waits. Measure with the `tpu-device-idle-audit` skill.

## 1. The two policies

| | `write_back` | `write_through` |
|---|---|---|
| Copy to host happens | at eviction, when the device needs the pages | in the background, once the node is written and first used |
| Eviction | the victim without a host copy is copied, the scheduler waits for the acknowledgement (about 190 ms), then frees | the victim already has a host copy: pages are freed at once |
| Copied | only KV that is evicted | every node, evicted or not |
| KV lost | none: nothing is freed before its copy | a node evicted before its background copy landed is dropped and recomputed |
| Host tier | holds evicted KV | holds a copy of everything, fills and turns over faster |

Related knobs under `write_back`:
- copy-ahead (`SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS`, default 32,768): backs up the coldest KV in
  advance. A larger window does not help by itself: the backups then fill the copy channel when the load needs
  it (waiting to make room 31% -> 11%, forward blocked on the load copy 4% -> 12.5%, requests -4%).
- `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`: keep the host copy of a prefix after it is loaded back, so
  evicting it again unchanged needs no second backup.
- `SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON=1`: issue a backup without waiting for the running forward when
  that forward does not write the victim's pages.

## 2. What was measured (Muse Spark AgentX, main + KV offload to decode DRAM, 2026-12-12)

1P:1D, 64 lanes (past the capacity knee), one hour on gsc; nap runs of 2,700 s agree:

| | `write_back` (five controls) | `write_through` | Host duplicates kept |
|---|---|---|---|
| Tok/s per chip | 29,747 to 30,360 | 30,984 (nap 30,735) | 30,985 (nap 29,737) |
| Requests per second | 1.82 to 1.85 | 1.88 | 1.89 (nap 1.78) |
| p90 interactivity | 113.6 to 121.1 | 107.5 | 109.8 |
| Scheduler time waiting to make room | 30% to 34% | 0.4% | 12% |
| Prefill idle with requests queued | 20% | 1.3% | not read |
| Hit rate, timed hour | 0.961 | 0.955 | |
| Tokens computed new in the hour | 33.2M | 39.8M (+20%) | |

Reading:
- `write_through` removes the prefill's stall (20% -> 1.3% idle with requests queued). At 1P:1D that is worth
  only +3% to +4%, because the decode becomes the limit again, and p90 interactivity falls 8%.
- Its price is about 20% more recomputed tokens.
- Keeping host duplicates: +4% on gsc, +1% on nap. Not established.

1P:2D, 72 lanes (prefill-bound layout), `write_back`: 19,592 tok/s per chip at p90 204.8, 1.796 requests per
second (gsc, 3,600 s); 20,270 at 209.2, 1.769 (nap, 2,700 s). `write_through` at 1P:2D and at 2P:3D: runs
`ub-wt-1p2d`, `ub-2p3d-wt` on 2026-12-12; numbers go here when they finish (see the day log).

## 3. Which to use

- Cache fits on the device (up to the knee; 48 to 52 lanes at 1P:1D here): `write_back`. Little is evicted, so
  nothing is copied that never leaves, and the hit rate is highest.
- Prefill is the bound (past the knee; one prefill feeding more than one decode): try `write_through` first.
  The wait it removes is what holds the prefill back. Check the recompute it adds.
- Do not judge either at a point bound by the decode. `write_through` was closed as "no effect" on 2026-12-08
  for exactly that reason and was the right lever four days later.

## 4. How to test a policy change

1. Set the policy the way the launcher takes it and READ THE STORED JOB. In `repro/submkep.sh` it is `WP=`; an
   override through the extra-args hook lost silently to the script's default and produced a fake result.
2. Run a control in the same place and of the same length (gsc cdk runs are 3,600 s, nap ubench runs 2,700 s).
3. Read, in this order: idle with requests queued (`rung.sh`), scheduler stages (`cwsum.py`), a host load split
   into its parts (`lbsum.py`), tokens moved (`kvflow.py`), then throughput.
4. Count the cost: tokens computed new, hit rate over the timed hour, KV dropped without a backup.
5. A fixed-prompt accuracy check compares texts only with one request at a time; under concurrency two rounds
   of one run already differ.

## 5. Open

- Copy volume under `write_through` (its background copies are not in the current counters).
- A direct count of KV dropped before its copy landed.
- Whether the gain at 1P:2D and 2P:3D is as large as the removed wait suggests.
