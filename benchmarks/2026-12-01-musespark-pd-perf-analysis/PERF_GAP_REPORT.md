# Muse Spark on TPU7x: the gap to VR200 and to aggregated serving, and what can close it

2026-12-27, updated 07:38 UTC with the first early-close pilot, a second cause of the PP prefill's gap and a calibrated model. Built from saved runs and from the public
InferenceX data fetched today. It replaces the README section "Update 2026-12-25", which used the older VR200 curve of 2026-12-08.

**Words.** *P/D*: prefill and decode run on separate 4-chip engines; 1P:2D is one prefill and two decodes (12 chips). *SP+EP* and *PP*: our two prefill
kernels. SP+EP spreads each batch over all devices, PP sends it through 8 stages. *Cap*: the most requests one decode runs at once. *Lanes*:
conversations running at once. *p90 interactivity*: the tokens/s that 90% of requests reach or exceed. *Measured* means a run; *estimate* means calculated.

## 1. Short answer

- **VR200, per dollar: we are 17% to 30% behind.** Its new curve (2026-12-19) is 9% to 27% higher than the one we used before. To be level we need
  +21% to +42% tok/s per chip. Per chip VR200 does 4 to 5 times as much; that is not a target tuning can reach.
- **GB300, per dollar: we are 8% to 121% ahead**, more the higher the interactivity.
- **Aggregated serving on the same TPU: caught up.** Against the published sheet P/D is -1.5% at p90 149, +4% at 181 and +65% at 555. Only below p90 150 does
  aggregated still show more tok/s per chip, because its runs have longer prompts; in requests per chip-second the two are level there (section 4).
- **The PP prefill is not there yet:** 10% to 15% fewer requests/s than SP+EP in same-hour pairs, 8% fewer with early close (one pair).
- **Two causes are known, and both have a fix in code:** its KV memory is locked up, and its stages wait for each other's results (section 3).
- **Nothing we know today closes the VR200 gap.** All steps of section 5 together would put PP level with SP+EP's best or up to 12% above it, and 11% to 24% short of VR200, on paper.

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
  2.81M tokens. Without them, and with a memory share of 0.92, the boot log reads 4.11M.

### The second reason: its stages wait for each other's results

Measured on eight runs from two clusters: stages 2, 4 and 6 launch a batch 37 to 64 ms after its input has arrived and their device is free, stages 1, 3, 5 and 7 only 17 to 24 ms. Together
202 to 261 ms of a trip of about 2 s.

- Results travel back through the stages on their way to the first one. A stage passed a result on one step after it had received it, and stages took turns by even and odd number. So a
  stage could not launch until an earlier stage had formed the batch after next.
- Passing results on at once takes the interval between two launches from 280 to 261 ms with the real scheduler loop on CPU (+7.1% launches a second).
- Smaller, in the same loop: 11% of the launches under load carry only 1,024 tokens, because a long prompt's chunk is cut to make room for requests that memory then refuses (measured).

## 4. How far it is to VR200, in requests

Prompt length differs between runs and distorts tok/s, so this ladder counts requests per chip and second.

| | Requests per chip-second | Kind |
|---|---|---|
| PP prefill, 1P:2D, 80 lanes, p90 190 | 0.245 | measured, four runs |
| Aggregated, 32 lanes on 4 chips | 0.264 | measured, `j-34ab7828-8c77-454d-aa22` |
| SP+EP prefill, 1P:1D, 64 lanes, p90 149 | 0.265 | measured, `j-471b8079-9af7-4fc3-aac7` |
| SP+EP prefill, 1P:2D, 80 lanes, p90 190 | 0.271 | measured, nap run `q-s80b` |
| PP prefill with all of steps 1 to 5 below, 80 lanes | 0.25 to 0.28 | *estimate* |
| the same, 96 lanes | 0.27 to 0.30 | *estimate* |
| the same, 112 lanes | 0.25 to 0.33 | *estimate* |
| **VR200's level per dollar at p90 190 / 165 / 149** | **0.326 / 0.343 / 0.355** | its own requests per GPU-second x 1.03 / 3.61, interpolated |

**So at 96 lanes the known steps would put PP level with SP+EP's best or up to 12% above it, and still 11% to 24% short of VR200.** The upper end needs the cache hit rate of 80 lanes, the lower
end has 28% more new tokens per request, as an older tree showed at 96 lanes. (A faster prefill fills the decodes, which lowers p90 from 190 toward 150 to 165, so the estimate rows
compare with 0.343 to 0.355.)

VR200's level is 4.1 to 4.3 requests/s on 12 chips. The prefill then has to compute 22K to 25K new tokens/s. SP+EP reaches 21.9K at 100% busy, so it cannot
get there. PP has shown 30.5K with a filled queue and an unlocked pool (table above): its kernel is fast enough, the engine around it is not. VR200's own points use a pipeline prefill too (4 stages).

## 5. What can close it, in order

| # | Step | Requests/s at 1P:2D, 80 lanes (*estimates*) | State |
|---|---|---|---|
| 1 | **Larger KV pool on the PP prefill:** drop the unused draft weights (part of junyanxu's #3106), memory share 0.92. 2.81M → 4.11M tokens | +3% to +6% | recall check passed; AgentX running (`m-mem27`) |
| 2 | Early close: hand the KV over while the later stages still compute | +2% to +4% | **+2.9% measured**, one pair (`e-ctl27`, `e-ec27`); p90 +14%, partly because short answers arrive in one burst |
| 3 | **Results passed on at once between the stages** (new) | +4% to +5% | coded, unit-tested, not run |
| 4 | A long prompt's chunk is cut only for requests that memory admits (new) | +1% to +2% | same branch as 3 |
| 5 | Early vote: with early close every stage reports its transfer as soon as it ended, so the KV is freed about 1.4 s sooner | +1 to +4 points on top of 2, 0 to 1 once 1 is in | same branch as 3 |
| | **1 to 5 together** | **+3.5% to +16%; at 96 lanes +11% to +24%** | branch `muse-main-pd-pp-relay` @ `327c418677`, wave `wave1227e.sh`: recall check first |
| 6 | Queue bypass for SP+EP too | 0% to +3% (it gave PP +2.0%, measured) | a setting, not run |
| 7 | Fuller decodes at caps 2 to 6 (p90 250 to 450), through a faster first token | up to +11% to +18% | follows from 1 to 5 if PP is used there |
| 8 | Shorter decode step at 1 to 4 requests (p90 over 530) | +37% to +42% needed | kernel work |

The lower ends of 1 to 5 are lower bounds: there a lane of the model stops when its recorded turns are over, while the real client starts the next conversation. More lanes help only as far as
the cache hit rate holds (section 6).

**What does not help:** a third decode (model: 23% to 25% fewer requests per chip than two at the same 96 or 112 lanes), a larger pool for SP+EP (its pool is not locked), a tenth slot in the pipeline
(model: +1 point), and a packed 4.5-bit KV cache (it changes the model's numbers; withdrawn on 2026-12-19).

**Decisions.** If the larger pool gains less than 1% over at least four pairs, the lock is a symptom and steps 1 and 5 fall. If step 3 does not bring the lateness of the stages under 100 ms a
batch, results are not what holds the launches on TPU.

## 6. What is not certain

- Steps 1 to 5 rest on a model of the scheduler loop (`repro/pp-handoff/perreq/ringsim.py`), calibrated on four runs. Where a measurement exists that it was not calibrated on:

  | | Model | Measured |
  |---|---|---|
  | early close | +2.1% to +3.6% | +2.9% (one pair) |
  | 9% fewer new tokens a request | +2.6% to +3.3% | +3.1% (four pairs) |
  | queue bypass | +0.4% to +0.5% | +2.0% (four pairs) |
  | smaller chunk spread | +0.1% to +0.3% | -3.1% (four pairs, standard error 2.0) |

  It shows the pool over 90% full for half as long as measured, so freeing the pool may be worth more than it says. Use it to rank steps, not to promise sizes.
- A pool of 4.13M was neutral on 2026-12-22, with the old lockstep hand-off at 1P:1D.
- Steps 3 to 5 have run on CPU only. Step 5 frees KV earlier, so its recall check comes before any AgentX run.
- **More lanes need more cache.** At 96 lanes an older PP tree found 93.6% of its prompt tokens in the cache (`nh2d96`), at 80 lanes today's finds 95.0%. That is 28% more new tokens per
  request. The ranges for 96 lanes assume 0% to 28% more, those for 112 lanes 0% to 50%.
- **The first 300 s of every run are light load:** about half of the conversations start only then, when the client's cap on idle gaps ends (measured). Compare prefill changes over 300 to 900 s too.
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
python3 repro/pp-handoff/perreq/stagewait.py w-ctl80.prefill.gz 01:40:03 01:49:33   # how late the stages launch, last line
python3 repro/pp-handoff/perreq/cutalone.py b-ctl1 b-ctl2 b-ctl3 b-ctl4    # chunks cut for nobody
python3 repro/pp-handoff/perreq/ringsim.py b-ctl1,b-ctl2,b-ctl3,b-ctl4 steps   # the model of section 5, needs the per-request files; also relay, known, check; a lane count as third argument
python3 repro/pp-handoff/perreq/relaysim.py w-ctl80.prefill.gz 01:40:03 01:49:33   # measured batches replayed with results passed on at once
bash repro/pp-handoff/relayloop.sh <tree> BATCHES=<batches.json>           # the real scheduler loop on eight CPU processes, old against new
```
