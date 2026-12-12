---
name: tpu-device-idle-audit
description: Find and remove time a TPU serving engine spends idle while requests are queued. Use when reviewing or writing scheduler, KV cache, HiCache, eviction, load-back, transfer or P/D code; when a benchmark shows chips under 90% busy with a non-empty queue; before judging a cache or scheduling change by throughput alone; and before closing a lever as "no gain".
---

# TPU device idle audit

A serving engine has one scheduler thread per rank and a device that runs one program at a time. **Every
synchronous wait on the scheduler thread becomes device idle time as soon as the running forward finishes.**
Throughput and latency do not show it; a unit test never shows it. This skill is the habit of measuring it.

Origin: Muse Spark P/D prefill, 2026-12. The chips could compute about 3 requests per second and delivered 1.9;
19% of the hour was idle with 16 requests queued. The code was correct. Nobody had measured idle-with-queue.

## 1. The one number

**Idle with requests queued, as a share of wall time**, per engine, split by what the next batch was waiting for.
Not "device busy %" alone (an engine waiting for its peer is idle for a good reason) and not scheduler stage
time alone (a wait that overlaps the running forward costs nothing).

Report it for every run you judge. A change to scheduling or cache movement is judged by this number first and
by throughput second.

## 2. How to measure

| Tool (in `benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/`) | What it gives |
|---|---|
| `rung.sh <job> [chips] [ndecode]` | device busy / idle from the launch log, idle gaps of 100 ms or more attributed by the next batch line (queue empty or not, host load or not) |
| `pfidle.py`, `decstep.py` | prefill gaps; decode step time by batch size |
| `cwsum.py`, `lbsum.py` | scheduler time by cache stage; a host load split into making room, allocator sync, copy, forward blocked |
| `kvfast.sh` with `KVCONC`, `KVROUNDS`, `KVFRESH` | a synthetic stress that forces loads from host next to requests that need none, with known answers |

Rules:
- **Time it, do not infer it.** An attribution from gap sizes ("282 ms is about one forward") was wrong in its
  emphasis; the timer showed the allocator sync at 0.6% and the backup acknowledgement wait at 30%.
- A stage timer on the scheduler thread overstates the cost when the wait overlaps a running forward. Pair it
  with the device log.
- Read the stored job (`cdk job recipe <id>`) before the run: an override that silently lost produced a "result".
- Past the capacity knee, repeat a run that has several times the usual request errors before using it.
- A lever closed at a point bound by something else is not closed. Write what bound the engine at the point
  where you judged it, and re-judge when the bound moves.

## 3. Reading code for idle

For each place the scheduler thread can block, write one line: what it waits for, how long, and whether the
device can be busy meanwhile.

| Pattern | Why it idles the device | What to do instead |
|---|---|---|
| wait for an acknowledgement inside batch formation (`wait_for_acks`, `synchronize`, a poll loop) | nothing else is formed while waiting | issue, keep forming, reap later; or do it ahead of need |
| one request's cache movement holds the whole batch (`break` out of the admission loop) | ready requests behind it wait too | pass over it, admit the ready ones, admit it when its pages are ready, with a bound |
| waits taken one after another for independent copies | cost is the sum | issue all, wait once: cost is the longest |
| make room at the moment of need | eviction, backup and load serialize | keep a reserve, back up ahead; but check the copy channel is not the bound |
| device sync before a copy "to be safe" | waits for every forward in flight | prove which pages the forward writes and skip the sync for the others |
| a copy issued only when the request is picked | never overlaps the previous forward | issue when the request enters the queue, if its target pages are invisible until it lands |

Then separate **what must wait** from **what merely waits**. In the prefill case only two things were real
constraints: a page is not reused before its backup copy has read it, and a forward does not start before the
pages it reads have landed. Everything else was scheduling.

Check the volume too: moving a wait does not help when the copies themselves fill the channel (846M tokens
loaded in an hour; backing up ahead moved the wait from eviction to the load copy and throughput fell 4%).
Count tokens copied per hour and ask what would not need copying at all.

## 4. Why code ends up this way (so you look for it)

1. The cache tier was written for aggregated serving, where a host-side wait is covered by queued decode steps.
   In P/D the same wait is idle device.
2. Each safety wait was added for a real hazard and is reasonable alone; nobody owned their sum.
3. No metric or assert watches idle-with-queue; CI gates run below the capacity knee, where nothing is evicted.
4. Changes were judged end to end at points bound by the other engine, where prefill idle is invisible.
5. Unit tests use stand-ins and plain lists; the real queue and pool types were never driven under pressure.

## 5. Acceptance for a scheduler or cache change

- Idle-with-queue before and after, at a point where that engine is the bound, two runs a side or a tight
  set of controls.
- Stage timers before and after, and the tokens copied per hour.
- The four cache rules: frees nothing it should not; KV served equals a fresh computation (fixed-prompt check,
  texts compared with a control; a stress variant when the change only acts under load); no new blocking wait,
  lock order or rank-local decision; one small unit, no model constants.
- State what the change does not remove, and what would show it is wrong.
