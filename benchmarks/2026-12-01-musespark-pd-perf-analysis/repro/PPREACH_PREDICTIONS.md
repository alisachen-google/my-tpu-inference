# PP8 prefill + decode-DRAM offload: predictions before the live runs (written 2026-12-21 17:35 UTC)

Tree: wt-pd-ppreach (branch muse-main-pd-pp-reach, from 137f1df334). Control: wt-pd-ppoff @ 137f1df334, same hour, same cluster
(default cdk cluster, spot). Shape of both: 1P:1D, decode cap 16, 64 lanes, HC=62, stage store 50 GB a rank.
Old-tree numbers of that shape, from another cluster (h7pp16, not comparable in absolute value): found 86% to 91% a ten-minute
window, 2 to 10 admissions in 100 missing more than 50K tokens, those being 69% to 86% of what was computed; offers 1,222, of
them 1,200 (98%) for a prefix the prefill still held, 22 pulled.

| Change | What it should move | Falsified if |
|---|---|---|
| Store keeps one window a resume stride (and one for 80 pages instead of 128) | windows no longer the limit: used pages at 90% or more of the store with windows below 100%; `superseded_windows` about one a later-turn push; `miss_no_window` under 2% of offers (was 5%) | at the end windows are all used with pages under 85% |
| Push only the cold end (what leaves before a quarter of the host pool is free) | pushes started per admitted request under 0.5 (was 0.9); offers for a prefix the prefill holds under 50% of offers (was 84% to 98%) | held share of offers 75% or more; or `push_evicted_unstored_tokens` above 5% of evicted tokens (pushes come too late) |
| Decode drops first what a request took back | `handed_back` about one a matched offer; pulls per offer up (was 2% to 16%); giant misses (more than 50K missing) per 100 admissions at half the control's or less | giant misses per 100 admissions within 20% of the control |
| Step shared by cost | steps with two or more sequences 10% or more of steps (was 3.7%); wait from bootstrap to admission of turns missing 8K tokens or less: median at half the control's or less | multi-sequence steps under 6%, or that median not below the control's |
| All together | found share 94% or more (control about 90%); tok/s per chip +15% or more over the same-hour control; first-token wait below the control's | found share within 1 point of the control, or throughput within 3% (one pair gives the sign only) |

Forced-recall check first (24 prompts of 130K, 4 rounds, HC=12, store 32 GB, decode HiCache 40 GB): pass = 0 errors, pushes stored,
24 or more recalls pulled, 90% or more of recalled tokens used, right 74% or more; and new here: `handed_back` and
`superseded_windows` above 0 on the decode, `push_evicted_unstored_tokens` 0 or a few pages.

## Replay of the recorded arrivals (17:50 to 18:00 UTC, before any live run)

`reach_sim.py`: the 2,770 requests of `w3ppd8` (time, session, prompt length, decode; from both decodes' `store_offer` lines) through a
model of the prefill's host pool (10.6M tokens, one chain a session, least recently used out) and the real store class of each tree.
Timed phase only (1,842 requests). The old pair reproduces the run (85.8% found against 86.6% measured), so the model is usable.

| Push policy | Store | Found | Requests missing more than 50K | Their tokens |
|---|---|---|---|---|
| every finished turn (old) | old | 85.8% | 149 | 30.1M |
| every finished turn (old) | new (one window a stride, taken-back first) | 91.5% | 78 | 14.8M |
| cold end (new) | old | 87.9% | 117 | 23.0M |
| cold end (new) | new | 94.8% | 42 | 5.5M |
| cold end, lead 40% | new | 94.3% | 44 | 6.5M |
| new, store 60 GB a rank | new | 95.5% | 35 | 3.6M |
| new, host pool 12.3M tokens | new | 95.1% | 38 | 4.7M |
| new, one store for both decodes | new | 95.8% | 33 | 3.1M |
| no store (prefill host alone) | - | 63.1% | 511 | 87.1M |

`store_replay.py`: the recorded pushes and offers of each decode through both stores (push stream as recorded). The old store's replay
offers 126.7M and 90.6M tokens against 125.6M and 89.8M recorded (within 1%). Offers with less than half of what was pushed, more than
50K short: 150 (28.5M tokens) with the old store, 105 (16.4M) with the new one.

So the prediction for the live run is the 1P:2D figure above moved to 1P:1D: found share up by 6 to 9 points, giant misses down by
two thirds or more. First requests of a session inside the timed phase are 1.2% of its prompt tokens and no cache finds them.
