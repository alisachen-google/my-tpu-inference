# Muse Spark on TPU7x: the gap to VR200 and to aggregated serving, and what can close it

2026-12-27. Built from saved runs and from the public InferenceX data fetched today; no new benchmark run. It replaces the README section
"Update 2026-12-25", which used the older VR200 curve of 2026-12-08.

**Words.** *P/D*: prefill and decode run on separate 4-chip engines; 1P:2D is one prefill and two decodes (12 chips). *SP+EP* and *PP*: our two prefill
kernels. SP+EP spreads each batch over all devices, PP sends it through 8 stages. *Cap*: the most requests one decode runs at once. *Lanes*:
conversations running at once. *p90 interactivity*: the tokens/s that 90% of requests reach or exceed. *Measured* means a run; *estimate* means calculated.

## 1. Short answer

- **VR200, per dollar: we are 17% to 30% behind.** Its new curve (2026-12-19) is 9% to 27% higher than the one we used before. To be level we need
  +21% to +42% tok/s per chip. Per chip VR200 does 4 to 5 times as much; that is not a target tuning can reach.
- **GB300, per dollar: we are 8% to 121% ahead**, more the higher the interactivity.
- **Aggregated serving on the same TPU: caught up.** Against the published sheet P/D is -1.5% at p90 149, +4% at 181 and +65% at 555. Only below p90 150 does
  aggregated still show more tok/s per chip, because its runs have longer prompts; in requests per chip-second the two are level there (section 4).
- **The PP prefill is not there yet:** 10% to 15% fewer requests/s than SP+EP in same-hour pairs.
- **Nothing we know today closes the VR200 gap.** At the high-throughput end the steps of section 5 would take us about half of the way, on paper. The first one,
  freeing the PP prefill's memory, is coded and waits for a run.

## 2. Where we stand

![Million tokens per dollar against p90 interactivity](data/gap-per-dollar-2026-12-27.png)

Best measured P/D point (SP+EP prefill) at each interactivity. GPU and aggregated values are interpolated between their published or measured points.

| p90 interactivity | P/D tok/s per chip | Job | VR200 per GPU | Per $ against VR200 | tok/s per chip needed | Per $ against GB300 | Against the aggregated sheet |
|---|---|---|---|---|---|---|---|
| 148.7 | 39,070 | `j-471b8079-9af7-4fc3-aac7` | 177,921 | -23% | 50,764 (+30%) | +8% | -1.5% |
| 180.6 | 37,859 | `j-f2cacc68-614b-4543-9c8b` | 167,294 | -21% | 47,732 (+26%) | +14% | +4.4% |
| 226.4 | 33,927 | `j-030bf46f-19c5-4633-bb2c` | 152,036 | -22% | 43,379 (+28%) | +18% | +9.9% |
| 259.8 | 32,949 | `j-a6004413-ebed-4137-8a17` | 140,909 | -18% | 40,204 (+22%) | +35% | +22.4% |
| 317.1 | 30,048 | `j-7623f97a-087f-4e71-adff` | 127,644 | -17% | 36,419 (+21%) | +64% | +28.5% |
| 422.3 | 24,038 | `j-88286878-250a-4f97-a919` | 105,890 | -20% | 30,212 (+26%) | +97% | +41.3% |
| 453.4 | 23,151 | `j-cc141baa-de18-4a47-9531` | 99,459 | -18% | 28,377 (+23%) | +110% | +53.1% |
| 554.6 | 15,078 | `j-e687af02-7be9-4b45-a886` | 75,279 | -30% | 21,479 (+42%) | +112% | +64.6% |

- Prices per chip-hour: TPU7x $1.03, GB300 $2.31, VR200 $3.61. At $1.21 for the TPU every per-dollar value of ours is 15% lower.
- The aggregated sheet is `kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c`. Against our own aggregated line with small caps, P/D is level: -7% to +6%.
- The PP prefill's best points are 40% to 47% behind VR200 per dollar (27,433 at p90 198.6, `j-ea3e63d6-9a63-4ff8-994d`).

## 3. What limits us

| Region | Layout of the best point | tok/s per chip if the decodes were always full (*estimate*) | Needed for VR200's level | Still missing |
|---|---|---|---|---|
| p90 149 | 1P:1D, cap 16 | 43,200 | 50,764 | 15% |
| p90 260 | 1P:2D, cap 6 | 38,900 | 40,204 | 3% |
| p90 453 | 1P:3D, cap 2 | 25,700 | 28,377 | 10% |

- **The decodes run at their cap only 63% to 76% of the time** (measured, these three points). In the rest of the time requests are in the prefill, in
  transfer, or waiting for decode memory.
- **At p90 149 full decodes are not enough.** One decode per prefill is too little. Two are needed, and then the prefill is the limit.
- **Above p90 530 the decode step itself is the limit.** That needs kernel work on batches of 1 to 4 requests.

### Why the PP prefill stands still: its KV memory is locked

New today, measured on `j-7312c122-48f9-42db-b564` (`w-ctl80`, 1P:2D, 80 lanes, 923 s), only stretches with 5 or more requests queued:

| Share of the KV pool locked by running requests | Time | Tokens per launch (limit 8,192) | New tokens/s |
|---|---|---|---|
| under 60% | 100 s | 7,730 | 30.5K |
| 60% to 80% | 109 s | 7,604 | 27.0K |
| 80% to 90% | 88 s | 5,837 | 18.5K |
| **over 90%** | **183 s** | **4,255** | **12.9K** |

- With the pool nearly full the next request does not fit, so batches leave half empty. Longer prompts are not the reason: at equal context the rate halves too.
- A request keeps its KV about 4.0 s on the first stage, 16 pipeline steps. With SP+EP, less than 40% of the pool is locked in 99% of the time with a queue.
- **One stage sets the pool size for all eight.** The last stage also holds the draft model, and 7.70 GiB of that are weights a prefill never runs. It has room for
  2.81M tokens; the middle stages would have 4.13M (*calculated*).

## 4. How far it is to VR200, in requests

Prompt length differs between runs and distorts tok/s, so this ladder counts requests per chip and second.

| | Requests per chip-second | Kind |
|---|---|---|
| PP prefill, 1P:2D, 80 lanes, p90 190 | 0.245 | measured, four runs |
| Aggregated, 32 lanes on 4 chips | 0.264 | measured, `j-34ab7828-8c77-454d-aa22` |
| SP+EP prefill, 1P:1D, 64 lanes, p90 149 | 0.265 | measured, `j-471b8079-9af7-4fc3-aac7` |
| SP+EP prefill, 1P:2D, 80 lanes, p90 190 | 0.271 | measured, nap run `q-s80b` |
| PP prefill, 1P:2D, 96 lanes, pool of 4.15M tokens | 0.27 to 0.30 | *estimate* |
| the same with early close and early vote | 0.30 to 0.31 | *estimate* |
| **VR200's level per dollar at p90 190 / 165 / 149** | **0.326 / 0.343 / 0.355** | its own requests per GPU-second x 1.03 / 3.61, interpolated |

**So the known steps would put PP 10% to 15% above SP+EP's best, and still 10% to 15% short of VR200.** (A faster prefill fills the decodes, which lowers p90 from 190 toward
150 to 165, so the estimate rows compare with 0.343 to 0.355.)

VR200's level is 4.1 to 4.3 requests/s on 12 chips. The prefill then has to compute 22K to 25K new tokens/s. SP+EP reaches 21.9K at 100% busy, so it cannot
get there. PP has shown 30.5K with a filled queue and an unlocked pool (table above): its kernel is fast enough, the engine around it is not. VR200's own points use a pipeline prefill too (4 stages).

## 5. What can close it, in order

| # | Step | Helps at | Expected (all *estimates*) | State |
|---|---|---|---|---|
| 1 | **Larger KV pool on the PP prefill:** drop the unused draft weights (part of junyanxu's #3106) and raise the static memory share from 0.90 to 0.92. 2.81M → 4.15M tokens | 1P:2D | +3% to +12% requests/s at 80 lanes, +9% to +21% at 96 | code `muse-main-pd-pp-mem` @ `2759857869`, unit tests pass; `wave1227d.sh` ready, **not run** |
| 2 | Early close: hand the KV over while the later stages still compute | 1P:2D, first token | -2% to +3% in the model, +4% to +8% from the split of the first-token time | ready (`wave1227c.sh`), not run |
| 3 | Early vote: a stage frees its KV once its own transfer has ended | 1P:2D | with 2 but without 1: +5% to +15% at 80 lanes; with 1 and 2 at 96 lanes: +21% to +28%. It relieves the same lock as step 1, so the gains do not add up | idea, not coded |
| 4 | Queue bypass for SP+EP too | every 1P:2D point | 0% to +3% (it gave PP +2.0%, measured) | a setting, not run |
| 5 | Fuller decodes at caps 2 to 6, through a faster first token | p90 250 to 450 | up to +11% to +18% | follows from 1 to 3 if PP is used there |
| 6 | Shorter decode step at 1 to 4 requests | p90 over 530 | +37% to +42% needed | kernel work |

**What does not help:** more lanes with today's pool (model: no clear gain at 96, -8% to 0% at 120), a third decode at 80 lanes (model: no gain), a larger pool for SP+EP (its pool is not locked), and a
packed 4.5-bit KV cache (it changes the model's numbers; withdrawn on 2026-12-19).

**First decision after step 1:** if `mem` gains less than 1% over at least four pairs, the lock is a symptom and steps 1 and 3 fall; the work goes back to the time a
batch takes through the stages.

## 6. What is not certain

- Steps 1 to 3 rest on a queueing model (`repro/pp-handoff/perreq/poolqueue.py`). It matches the measured control within 7% in requests/s and in decode load, but its
  first token is 1 to 4 s too slow, and it gets the queue bypass wrong (-1% to -6% against +2.0% measured). Use it to rank steps, not to promise sizes.
- The 4.15M pool is calculated, not read from a boot log. A pool of 4.13M was neutral on 2026-12-22, with the old lockstep hand-off at 1P:1D.
- **More lanes need more cache.** At 96 lanes an older PP tree found 93.6% of its prompt tokens in the cache (`nh2d96`), at 80 lanes today's finds 95.0%. The ranges for
  96 lanes assume 0% to 15% more new tokens per request. At 30% more, step 1 is worth only +4% to +10%.
- The 1P:2D rows of section 4 come from 900 s phases, the 1P:1D and aggregated rows from 45 to 60 minutes. Longer phases have longer prompts.
- The points of a curve come from different clusters and days. Only same-hour pairs carry a percentage between two of our own setups.

## 7. How to repeat it

```bash
curl -s 'https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open' -o muse.json
python3 repro/gpucurve.py muse.json vr200 gb300                       # GPU points, checked against total tokens
python3 repro/gapreport.py muse.json spep.rows pp.rows agg.rows aggs.rows   # section 2; *.rows come from repro/pp-handoff/dashrows.sh <sheet>
python3 repro/gapfig.py muse.json spep.rows pp.rows agg.rows out.png  # the figure
python3 repro/pp-handoff/poolsize.py                                  # the pool per stage and memory share
python3 repro/pp-handoff/perreq/lockfill.py w-ctl80                   # section 3, needs the collected log of the run
python3 repro/pp-handoff/perreq/poolqueue.py b-ctl1,b-ctl2,b-ctl3,b-ctl4   # the queueing model, needs the per-request files
python3 repro/pp-handoff/perreq/poollanes.py b-ctl1,b-ctl2,b-ctl3,b-ctl4   # the same for 96 and 120 lanes and more new tokens a request
```
