# Muse Spark on TPU7x: the gap to VR200 and to aggregated serving, and what can close it

2026-12-27, updated 13:45 UTC with the first one-hour pairs of PP against SP+EP. Built from saved runs and from the public InferenceX data fetched today.

**Words.** *P/D*: prefill and decode run on separate 4-chip engines; 1P:2D is one prefill and two decodes (12 chips). *SP+EP* and *PP*: our two prefill
kernels. SP+EP spreads each batch over all devices, PP sends it through 8 stages. *Cap*: the most requests one decode runs at once. *Lanes*:
conversations running at once. *p90 interactivity*: the tokens/s that 90% of requests reach or exceed. *Store*: host RAM on a decode that keeps KV for the prefill.
*Measured* means a run; *estimate* means calculated.

## 1. Short answer

- **VR200, per dollar: we are 17% to 30% behind.** To be level we need +21% to +42% tok/s per chip. Per chip VR200 does 4 to 5 times as much; that is not a target tuning can reach.
- **GB300, per dollar: we are 8% to 121% ahead**, more the higher the interactivity.
- **Aggregated serving on the same TPU: caught up.** Against the published sheet P/D is -1.5% at p90 149, **+5% at 176** (new one-hour run) and +65% at 555.
- **PP prefill against SP+EP, one hour each: still behind.** At 80 lanes -9.3% tok/s per chip, -6.2% requests/s and -5.6% P90. At 96 lanes equal requests/s, but -15.6% P90. In the first 15 minutes the
  two are level at 80 lanes (-0.8% requests/s).
- **Why PP falls back, found today: its cache on the decodes runs out of room after about 12 minutes.** The prefill then computes a fifth to a third of its tokens a second time. The fix is a
  setting (draft #14) or a small code change (draft #15). A replay of both runs gives 11% less prefill work, which would put PP about level with SP+EP at 80 lanes (*estimate*).
- **The next limit, eight batches in the pipeline, has a fix that works on the TPU:** +19% and +21% cold throughput in two fixed tests (draft #11), with unchanged answers. AgentX is not run yet;
  *estimate* +3% to +8% requests/s at 80 lanes.
- **Both together would leave PP 8% to 17% short of VR200's level per dollar** (*estimate*, section 4). At 80 lanes that level needs a mean first-token wait of about 3.5 s; PP has 9.4 s, SP+EP 7.4 s.

## 2. Where we stand

![Million tokens per dollar against p90 interactivity](data/gap-per-dollar-2026-12-27.png)

Best measured P/D point (SP+EP prefill) at each interactivity. GPU and aggregated values are interpolated between their published or measured points.

| p90 interactivity | P/D tok/s per chip | Job | VR200 per GPU | Per $ against VR200 | tok/s per chip needed | Per $ against GB300 | Against the aggregated sheet |
|---|---|---|---|---|---|---|---|
| 148.7 | 39,070 | `j-471b8079-9af7-4fc3-aac7` | 177,921 | -23% | 50,764 (+30%) | +8% | -1.5% |
| **176.3** | **38,757** | `j-c08c6724-3f0d-414a-8719`, new | 168,726 | -19% | 48,141 (+24%) | +15% | +5.4% |
| 226.4 | 33,927 | `j-030bf46f-19c5-4633-bb2c` | 152,036 | -22% | 43,379 (+28%) | +18% | +9.9% |
| 259.8 | 32,949 | `j-a6004413-ebed-4137-8a17` | 140,909 | -18% | 40,204 (+22%) | +35% | +22.4% |
| 317.1 | 30,048 | `j-7623f97a-087f-4e71-adff` | 127,644 | -17% | 36,419 (+21%) | +64% | +28.5% |
| 422.3 | 24,038 | `j-88286878-250a-4f97-a919` | 105,890 | -20% | 30,212 (+26%) | +97% | +41.3% |
| 453.4 | 23,151 | `j-cc141baa-de18-4a47-9531` | 99,459 | -18% | 28,377 (+23%) | +110% | +53.1% |
| 554.6 | 15,078 | `j-e687af02-7be9-4b45-a886` | 75,279 | -30% | 21,479 (+42%) | +112% | +64.6% |

- Prices per chip-hour: TPU7x $1.03, GB300 $2.31, VR200 $3.61. At $1.21 for the TPU every per-dollar value of ours is 15% lower.
- The aggregated sheet is `kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c`. Against our own aggregated line with small caps, P/D is level: -7% to +6%.

**PP against SP+EP, one hour each, 1P:2D, cap 16, same cluster (measured, one pair per row; PP and SP+EP at 80 lanes ran 75 minutes apart):**

| Lanes | | PP | SP+EP | PP against SP+EP |
|---|---|---|---|---|
| 80 | Total tok/s per chip | 35,169 | 38,757 | -9.3% |
| | p90 interactivity | 166.4 | 176.3 | -5.6% |
| | Requests/s | 3.158 | 3.367 | -6.2% |
| | Mean first token, s | 9.4 | 7.4 | +28% |
| | Prompt tokens found in the cache | 95.5% | 96.4% | 23% more to compute |
| 96 | Total tok/s per chip | 32,160 | 33,393 | -3.7% |
| | p90 interactivity | 155.6 | 184.4 | -15.6% |
| | Requests/s | 3.030 | 3.017 | +0.4% |
| | Mean first token, s | 18.6 | 20.7 | -10% |
| | Prompt tokens found in the cache | 94.6% | 96.0% | 30% more to compute |

- PP: `j-79bc982e-b9fe-4386-9fa0` and `j-e968f84c-b023-4d54-b5a6`. SP+EP: `j-c08c6724-3f0d-414a-8719` and `j-94b34f59-a5e4-44b7-83e9`.
- **96 lanes are too many for both prefills today:** requests/s fall by 4% (PP) and 10% (SP+EP) against 80 lanes.
- PP's best point is 28% behind VR200 per dollar (35,169 at p90 166.4). Until 2026-12-25 it was 40% to 47%.

## 3. What limits us

### SP+EP: the prefill is too slow to keep the decodes full

| Region | Layout of the best point | tok/s per chip if the decodes were always full (*estimate*) | Needed for VR200's level | Still missing |
|---|---|---|---|---|
| p90 149 | 1P:1D, cap 16 | 43,200 | 50,764 | 15% |
| p90 260 | 1P:2D, cap 6 | 38,900 | 40,204 | 3% |
| p90 453 | 1P:3D, cap 2 | 25,700 | 28,377 | 10% |

- **The decodes run at their cap only 63% to 76% of the time** (measured, these three points). In the rest of the time requests are in the prefill, in transfer, or waiting for decode memory.
- **At p90 149 full decodes are not enough.** One decode per prefill is too little. Two are needed, and then the prefill is the limit.
- **Above p90 530 the decode step itself is the limit.** That needs kernel work on batches of 1 to 4 requests.

### PP: five limits found, each with a fix

| Limit | What the logs show (measured) | Fix | State |
|---|---|---|---|
| KV memory on the chips locked by requests that already left | Pool over 90% full in 53% of the seconds with a queue; new tokens/s fall from 30.5K to 12.9K | Larger pool, early close, early vote | **In all one-hour runs**: +13.0% requests/s in 15 minutes |
| Stages wait for each other's results | Three of eight stages launch 37 to 64 ms late, four 17 to 24 ms | Pass results on at once | Works: 1 to 3 ms late. Not in the one-hour runs, as it gains nothing while only eight batches fit |
| The decodes hash every arriving prompt twice | Decodes idle 7% to 8% of the time, 5% behind SP+EP | Hash once (draft #12) | In code, answers checked; no AgentX run |
| Only eight batches fit in the pipeline | First stage computes 70% to 75% of the time while requests queue | The last stage passes results on one launch later at any depth (draft #11) | **Works on the TPU**: 88% busy, +19% and +21% cold throughput; no AgentX run |
| The store on the decodes runs full | All 400 window slots taken from about minute 12 on | More slots (drafts #14, #15) | In code; recall check running |

### The new one: the store runs full within the hour

A model with sliding-window attention can continue a stored prompt only where a stored *window* (2,048 tokens) ends. Each decode's store had 51,200 pages of full KV but only 400 windows. Once the
windows are taken, old ones are dropped. Their pages stay but are useless.

| Minutes | Requests/s, PP against SP+EP, 80 lanes | Computed tokens a request, PP / SP+EP, 80 lanes | Share of PP's computed tokens that a decode still stored without a window, 80 lanes | The same share, 96 lanes |
|---|---|---|---|---|
| 0 to 15 | -0.8% | 5,007 / 5,157 | 1.3% | 1.5% |
| 15 to 30 | -4.5% | 6,194 / 5,157 | 11.1% | 12.2% |
| 30 to 45 | -4.9% | 6,048 / 4,443 | 10.1% | 13.6% |
| 45 to 60 | **-16.7%** | 7,316 / 4,919 | **24.4%** | 19.1% |

- **Cached earlier, lost, and computed again:** PP 23% (80 lanes) and 31% (96 lanes) of all computed tokens, SP+EP 5% and 12%. New tokens are the same for both, so it is not the workload.
- **Two causes, both in how the store is sized.** Our launcher asked for one window per 128 pages, set on 2026-12-22 together with a larger store and never tested alone. And the one device
  that also holds the draft model set the size for all eight, so the other seven left 13 of their 72 GB unused.
- **PP's decodes had less RAM for the store than SP+EP's:** 488 against 647 GiB. The pair was not matched in this.
- **Replaying every push and lookup of both runs through the real store code** (*estimate*, computed tokens against today):

  | Store per decode | 96 lanes | 80 lanes |
  |---|---|---|
  | Fewer windows, more pages (341 / 54,560) | +14.0% | +13.8% |
  | 619 windows, 59,424 pages, 600 GiB (draft #14, or #15 at 75 GB) | **-11.2%** | **-11.5%** |
  | 660 windows, 63,360 pages, 639 GiB, as much RAM as SP+EP (#15 at 80 GB) | -11.7% | -12.6% |

- **The cache is not where VR200 is ahead.** Its own points find 95.3% to 96.5% of the prompt tokens cached over their hour (its counters, chips plus host; the ceiling is 97%), SP+EP 96.0% to 96.4%, PP 94.6% to
  95.5%. It is where PP is behind SP+EP: 95.5% instead of 96.4% means a quarter more tokens to compute.

## 4. How far it is to VR200, in requests

Prompt length differs between runs and distorts tok/s, so this ladder counts requests per chip and second. All measured rows are runs of 45 to 60 minutes.

| | Requests per chip-second | Kind |
|---|---|---|
| SP+EP, 1P:2D, 96 lanes, p90 184 | 0.251 | measured, `j-94b34f59-a5e4-44b7-83e9` |
| PP, 1P:2D, 96 lanes, p90 156 | 0.253 | measured, `j-e968f84c-b023-4d54-b5a6` |
| **PP, 1P:2D, 80 lanes, p90 166** | **0.263** | measured, `j-79bc982e-b9fe-4386-9fa0` |
| Aggregated, 32 lanes on 4 chips | 0.264 | measured, `j-34ab7828-8c77-454d-aa22` |
| SP+EP, 1P:1D, 64 lanes, p90 149 | 0.265 | measured, `j-471b8079-9af7-4fc3-aac7` |
| **SP+EP, 1P:2D, 80 lanes, p90 176** | **0.281** | measured, `j-c08c6724-3f0d-414a-8719` |
| PP at 80 lanes with the larger store | 0.277 to 0.292 | *estimate* |
| the same with twelve batches in the pipeline | 0.285 to 0.315 | *estimate* |
| **VR200's level per dollar at p90 190 / 165 / 149** | **0.326 / 0.343 / 0.355** | its own requests per GPU-second x 1.03 / 3.61, interpolated |

**The same in seconds.** At 80 lanes a conversation's turn takes 25.3 s with PP: 9.4 s to the first token, 5.0 s of answer, 11.0 s of pause that the trace prescribes. VR200's level is 4.1 requests/s on 12
chips, a turn of 19.4 s. **So the first token has to come after 3.5 s instead of 9.4 s** (*estimate*, answer time unchanged). The decodes have room for it: they would run 20 requests of the 32 they can hold.

**The kernel is fast enough for that.** 4.1 requests/s at SP+EP's cache rate are 20K new tokens/s. PP has shown 30.5K with a filled queue and an unlocked pool, SP+EP 21.9K at 100% busy. What is missing is a full
pipeline and, for PP, a cache that lasts the hour. VR200's own points use a pipeline prefill too (4 stages).

## 5. What can close it, in order

| # | Step | Effect | State |
|---|---|---|---|
| 1 | **Larger store on the decodes** (draft #14 as a setting, #15 in code) | **+5% to +11% requests/s over an hour** (*estimate*); level with SP+EP at 80 lanes | recall check running; then the 80-lane hour |
| 2 | **Twelve batches in the pipeline** (draft #11) | **+19% and +21% cold throughput, measured** in fixed tests. AgentX +3% to +8% at 80 lanes, +6% to +12% at 96 (*estimates*) | answers checked in two runs; ready for AgentX |
| 3 | The decode hashes a prompt once (draft #12) | +2% to +5% P90 (*estimate*) | answers checked; goes with step 2 |
| 4 | Results passed on at once; chunks cut only for requests that memory admits | +5.1% requests/s on the small pool, -1.3% on the large one (measured, one pair each); 7% more launches a second under step 2 (replay) | recall check passed; after step 2 |
| 5 | 96 lanes, once steps 1 and 2 are in | today 96 lanes cost 4% to 10% requests/s (measured) | after steps 1 and 2 |
| 6 | Queue bypass for SP+EP too | 0% to +3% (it gave PP +2.0%, measured) | a setting, not run |
| 7 | Fuller decodes at caps 2 to 6 (p90 250 to 450), through a faster first token | up to +11% to +18% (*estimate*) | follows if PP is used there |
| 8 | Shorter decode step at 1 to 4 requests (p90 over 530) | +37% to +42% needed | kernel work |
| | Small ones: a resume window per 32,768 tokens (draft #8), 32 pushes in flight (draft #9) | at most +0.8% and +2.4% of the computed tokens saved | answers checked; share one cold compile |

Done before: larger KV pool, early close, early vote (+13.0% requests/s and +14.5% tok/s per chip at 80 lanes in 15 minutes, one pair).

**What does not help:** a third decode (model: 23% to 25% fewer requests per chip than two at the same 96 or 112 lanes), a larger chip pool for SP+EP (its pool is not locked), a packed 4.5-bit KV cache (it changes the
model's numbers), letting the decode compute short new parts of a prompt itself (P90 -6% to -25%, model), another order of dropping windows (at most 1.4%, replay), and moving memory from windows to pages (worse, replay).

**Decisions.** Step 1 falls if requests/s in the last quarter hour at 80 lanes stay under 2.55 (PP now 2.33, SP+EP 2.80). Step 2 falls if launches a second while three or more requests queue rise by less than 10%.

## 6. What is not certain

- **Each comparison is one pair of runs; equal runs differ by 3% to 4%.** Second pairs at 80 and 40 lanes are running.
- **15-minute runs flatter PP.** Its store is not full before then: the same tree gave 0.272 requests per chip-second in 15 minutes and 0.263 in an hour. Use an hour for anything that touches the cache.
- The store replay keeps the pushes of the recorded run, so it is a first-order estimate. It reproduces today's store within 3% to 7% of the computed tokens in the log. Differences of two points between two sizes are noise.
- The AgentX gains of step 2 come from two closed-loop models that leave out slower decodes and a lower hit rate. Such models have been off by up to 4 points before, in both directions.
- PP and SP+EP differed in two more settings than the prefill kernel: the store size (section 3), and an event trace on the PP decodes that costs about 1% of their time. Both count against PP.
- **The first 300 s of every run are light load:** about half of the conversations start only then (measured).
- The points of a curve come from different clusters and days. Only same-hour pairs carry a percentage between two of our own setups.

## 7. How to repeat it

```bash
curl -s 'https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open' -o muse.json
python3 repro/gpucurve.py muse.json vr200 gb300                       # GPU points, checked against total tokens
python3 repro/gapreport.py muse.json spep.rows pp.rows agg.rows aggs.rows   # section 2; *.rows come from repro/pp-handoff/dashrows.sh <sheet>
python3 repro/gapfig.py muse.json spep.rows pp.rows agg.rows out.png  # the figure
python3 repro/pp-handoff/poolsize.py                                  # the pool per stage and memory share
python3 repro/pp-handoff/perreq/lockfill.py w-ctl80                   # section 3, needs the collected log of the run
python3 repro/pp-handoff/perreq/stagewait.py w-ctl80.prefill.gz 01:40:03 01:49:33   # how late the stages launch, last line
python3 repro/pp-handoff/perreq/cutalone.py b-ctl1 b-ctl2 b-ctl3 b-ctl4    # chunks cut for nobody
python3 repro/pp-handoff/perreq/ringsim.py b-ctl1,b-ctl2,b-ctl3,b-ctl4 steps   # the model of section 5, needs the per-request files; also relay, known, check; a lane count as third argument
python3 repro/pp-handoff/perreq/relaysim.py w-ctl80.prefill.gz 01:40:03 01:49:33   # measured batches replayed with results passed on at once
bash repro/pp-handoff/relayloop.sh <tree> BATCHES=<batches.json>           # the real scheduler loop on eight CPU processes, old against new
python3 repro/pp-handoff/perreq/satstage.py v-mv27.prefill.gz 09:38:42 09:53:42    # the pipeline while requests queue: stages busy, batches in it
python3 repro/pp-handoff/perreq/ringhost.py g-d80.prefill.gz 18:35:01 18:50:01 3   # what the first stage's launches wait for, at a given depth
bash repro/pp-handoff/perreq/ringloop.sh <tree> RUNS=now:1:late,now:5:sent BATCHES=<batches.json>   # launches a second of a deeper loop
python3 repro/pp-handoff/perreq/kvcauses.py v-mv27                                 # computed prompt tokens by cause
python3 repro/pp-handoff/perreq/storesize.py h-pp80 12:20:10                       # the decode store: tokens held without a window, and other sizes replayed
python3 repro/pp-handoff/perreq/static_pool.py <dir> <patched run> <control>...    # does a patched run answer like the runs without the patch?
```
