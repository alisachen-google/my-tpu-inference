# Muse Spark on TPU7x: the gap to VR200 and to aggregated serving, and what can close it

2026-12-27, updated 11:26 UTC: steps 1 to 5 are measured (+13% requests/s), and the next limit of the PP prefill is found and has a fix in code. Built from saved runs and from the public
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
- **The PP prefill has made up most of its gap to SP+EP:** +13% requests/s and +14.5% tok/s per chip at 80 lanes from three changes (larger KV pool, early close,
  early vote; one same-hour pair). Before them it was 10% to 15% behind in requests/s. The matched one-hour comparison with SP+EP at 40, 80 and 96 lanes is running.
- **Its next limit is the number of batches in the pipeline:** eight, and the stages compute only 70% of the time while requests queue. The setting that should allow more
  did not work; the fix is in code (draft #11) and gives +22% launches a second in a replay, about +3% to +8% requests/s at 80 lanes and +6% to +12% at 96 (*estimates*).
- **Behind PP the decodes are idle 7% to 8% of the time, behind SP+EP 5%.** Found today: they hash every arriving prompt twice in their main loop. Fixed in code (draft #12), worth
  +2% to +5% P90 (*estimate*).
- **Nothing we know today closes the VR200 gap.** With that fix PP at 96 lanes would come to 0.29 to 0.34 requests per chip-second on paper; VR200's level there is 0.343 to 0.355.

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
- The PP prefill's best point is 35% behind VR200 per dollar: 31,415 tok/s per chip at p90 176.3 (`v-mv27`, `j-6007bf5b-7a95-4e83-8ac0`, 900 s). Until yesterday it was 40% to 47%.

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

### The PP prefill, first reason: its KV memory was locked

Measured on `j-7312c122-48f9-42db-b564` (`w-ctl80`, 1P:2D, 80 lanes, 923 s), only stretches with 5 or more requests queued:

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

**Measured since (default cluster, 80 lanes, 900 s, one run each):** with the pool at 4.12M tokens, early close and early vote (`v-mv27`) the pool is over 90% full in 9% of the
seconds with a queue instead of 53%, and the prefill puts out 23.7K new tokens/s then instead of 19.9K.

### The second reason: its stages wait for each other's results

Measured on eight runs from two clusters: stages 2, 4 and 6 launch a batch 37 to 64 ms after its input has arrived and their device is free, stages 1, 3, 5 and 7 only 17 to 24 ms. Together
202 to 261 ms of a trip of about 2 s.

- Results travel back through the stages on their way to the first one. A stage passed a result on one step after it had received it, and stages took turns by even and odd number. So a
  stage could not launch until an earlier stage had formed the batch after next.
- Passing results on at once takes the interval between two launches from 280 to 261 ms with the real scheduler loop on CPU (+7.1% launches a second).
- Smaller, in the same loop: 11% of the launches under load carry only 1,024 tokens, because a long prompt's chunk is cut to make room for requests that memory then refuses (measured).

- **Measured since:** passing results on at once cut the later stages' own delay from 8 to 40 ms to 1 to 3 ms a launch. Together with the chunk change it gave +5.1% requests/s on the small
  pool, but nothing measurable on the large one (-1.3%, one pair, inside the noise): there the first stage waits for a free place in the pipeline.

### The third reason: only eight batches fit in the pipeline

Measured on `v-mv27` and `v-mvc27` while three or more requests queue: seven other batches are in the pipeline at 73% to 80% of the launches, the most the loop allows. Every stage
computes 64% to 73% of the time. The first stage idles 74 to 84 ms a launch, 48 to 54 ms of it with all places taken.

- `--pp-async-batch-depth 3` should allow ten. It did not, because the last stage held each result back by just as many launches. So the runs of 2026-12-23 that rejected the setting
  had tested almost nothing: nine other batches in the pipeline at 2% of the launches.
- With the fix (draft #11), launches a second against today in a replay of measured batches through the real scheduler loop: +12.8% with ten, **+22% with twelve**, +30% to +33% with
  fifteen.
- At 80 lanes three or more requests queue only a third of the time with the larger pool. So the gain shows at 96 lanes and more.

### The cache is close to its ceiling

Of the prompt tokens the PP prefill computes with the larger pool, 87% are new to the run and 5% are worded differently by the replay client. Only 6% could still be saved: 2.4% evicted, 2.1%
being computed by a sibling at that moment, 1.5% without a window to resume from (measured, four runs).

## 4. How far it is to VR200, in requests

Prompt length differs between runs and distorts tok/s, so this ladder counts requests per chip and second.

| | Requests per chip-second | Kind |
|---|---|---|
| PP prefill until 2026-12-26, 1P:2D, 80 lanes, p90 190 | 0.245 | measured, four runs |
| Aggregated, 32 lanes on 4 chips | 0.264 | measured, `j-34ab7828-8c77-454d-aa22` |
| SP+EP prefill, 1P:1D, 64 lanes, p90 149 | 0.265 | measured, `j-471b8079-9af7-4fc3-aac7` |
| SP+EP prefill, 1P:2D, 80 lanes, p90 190 | 0.271 | measured, nap run `q-s80b` |
| **PP prefill with steps 1, 2 and 5 below, 1P:2D, 80 lanes, p90 176** | **0.272** | measured, `v-mv27` `j-6007bf5b-7a95-4e83-8ac0` |
| PP prefill with steps 1 to 5, 80 lanes, p90 169 | 0.269 | measured, `v-mvc27` `j-d413c3f9-06e0-4a86-8da3` |
| the same, 96 lanes | 0.27 to 0.30 | *estimate*; one-hour run in progress |
| the same with step 6, 96 lanes | 0.29 to 0.34 | *estimate* |
| **VR200's level per dollar at p90 190 / 165 / 149** | **0.326 / 0.343 / 0.355** | its own requests per GPU-second x 1.03 / 3.61, interpolated |

**So at 96 lanes the known steps would put PP 6% to 24% above SP+EP's best 80-lane point, and 2% to 19% short of VR200.** The upper end needs the cache hit rate of 80 lanes. A faster
prefill also fills the decodes, which lowers p90 from 176 toward 150 to 165, so the estimates compare with 0.343 to 0.355.

VR200's level is 4.1 to 4.3 requests/s on 12 chips. The prefill then has to compute 22K to 25K new tokens/s. SP+EP reaches 21.9K at 100% busy, so it cannot
get there. PP has shown 30.5K with a filled queue and an unlocked pool (table above): its kernel is fast enough, the engine around it is not. VR200's own points use a pipeline prefill too (4 stages).

## 5. What can close it, in order

| # | Step | Requests/s at 1P:2D, 80 lanes | State |
|---|---|---|---|
| 1 | Larger KV pool on the PP prefill: drop the unused draft weights (part of junyanxu's #3106), memory share 0.92. 2.81M → 4.12M tokens | **+6.4% measured**, one pair (estimate was +3% to +6%) | recall check passed |
| 2 | Early close: hand the KV over while the later stages still compute | +2.9% alone; **1 + 2: +8.5% measured**, one pair | recall check passed |
| 5 | Early vote: every stage reports its transfer as soon as it ended, so the KV is freed 1.4 s sooner | **1 + 2 + 5: +13.0% measured**, one pair | recall check passed; the candidate for the one-hour runs, `4bdc541b18` |
| 3, 4 | Results passed on at once; a chunk is cut only for requests that memory admits | **+5.1% measured** on the small pool, -1.3% on top of 1 + 2 + 5 (one pair each) | recall check passed; worth another 7% launches a second under step 6 (replay) |
| 6 | **Twelve batches in the pipeline instead of eight** (new) | +3% to +8%; at 96 lanes +6% to +12% (*estimates*) | coded, unit-tested, draft #11; static test on TPU planned, then AgentX |
| 7 | 96 lanes instead of 80 | -2% to +10% on top of steps 1, 2 and 5 (*estimate*; the +11% to +24% written here before counted from the old 80-lane control) | one-hour runs in progress |
| 8 | **The decode hashes an arriving prompt once, not twice** (new) | up to +1%, and **+2% to +5% P90** (*estimates*) | coded, unit-tested, draft #12 |
| 9 | Queue bypass for SP+EP too | 0% to +3% (it gave PP +2.0%, measured) | a setting, not run |
| 10 | Fuller decodes at caps 2 to 6 (p90 250 to 450), through a faster first token | up to +11% to +18% (*estimate*) | follows if PP is used there |
| 11 | Shorter decode step at 1 to 4 requests (p90 over 530) | +37% to +42% needed | kernel work |
| | Small ones: a resume window per 32,768 tokens (draft #8), 32 pushes in flight (draft #9) | at most +0.8% and +2.4% of the computed tokens saved | coded, unit-tested, share one cold compile |

More lanes help only as far as the cache hit rate holds (section 6). The gains of step 6 come from two closed-loop models that leave out slower decodes and a lower hit rate.

**What does not help:** a third decode (model: 23% to 25% fewer requests per chip than two at the same 96 or 112 lanes), a larger pool for SP+EP (its pool is not locked), a packed 4.5-bit KV cache (it changes the model's numbers; withdrawn on 2026-12-19), and letting the decode compute short new parts of a prompt itself (model: first token 0.5 to 1.8 s sooner, but P90 -6% to -25% and no more requests/s, because every such pass stalls the 8 to 10 requests that are decoding).

**Decisions.** Step 6 falls if launches a second while three or more requests queue rise by less than 10%, or if the recall check at the new depth fails. The older statement that a tenth place in the
pipeline is worth +1 point came from a model in which the KV pool was the limit. With the larger pool it no longer is.

## 6. What is not certain

- Every measured step above is one pair of runs; the noise between equal runs is about 3% to 4%. The one-hour runs and more pairs have to confirm the sizes.
- The older estimates rest on a model of the scheduler loop (`repro/pp-handoff/perreq/ringsim.py`), calibrated on four runs. Where a measurement exists that it was not calibrated on:

  | | Model | Measured |
  |---|---|---|
  | early close | +2.1% to +3.6% | +2.9% (one pair) |
  | 9% fewer new tokens a request | +2.6% to +3.3% | +3.1% (four pairs) |
  | queue bypass | +0.4% to +0.5% | +2.0% (four pairs) |
  | smaller chunk spread | +0.1% to +0.3% | -3.1% (four pairs, standard error 2.0) |
  | larger pool, early close and vote | +3.9% to +9.2% | +13.0% (one pair) |

  It undervalues freeing the pool. Use it to rank steps, not to promise sizes.
- A pool of 4.13M was neutral on 2026-12-22, with the old lockstep hand-off at 1P:1D.
- Step 6 has run on CPU only. Its recall check at the new depth comes before any AgentX run. Step 8 has not run on TPU either.
- **PP and SP+EP differed in one more setting than the prefill kernel:** the PP runs had an event trace on that costs their decodes about 1% of their time, the SP+EP runs did not. It counts
  against PP in every comparison so far.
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
python3 repro/pp-handoff/perreq/satstage.py v-mv27.prefill.gz 09:38:42 09:53:42    # the pipeline while requests queue: stages busy, batches in it
python3 repro/pp-handoff/perreq/ringhost.py g-d80.prefill.gz 18:35:01 18:50:01 3   # what the first stage's launches wait for, at a given depth
bash repro/pp-handoff/perreq/ringloop.sh <tree> RUNS=now:1:late,now:5:sent BATCHES=<batches.json>   # launches a second of a deeper loop
python3 repro/pp-handoff/perreq/kvcauses.py v-mv27                                 # computed prompt tokens by cause
```
