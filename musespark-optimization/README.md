# Muse Spark optimization

Opened 2026-12-03. Working documents for making Muse Spark serving faster on TPU7x. Measurements stay in the
dated write-ups under [benchmarks/](../benchmarks/); this directory holds what is decided from them.

| file | what |
|---|---|
| [PLAN.md](PLAN.md) | the current plan: where a request's time goes, every lever with a predicted gain, what is feasible now, the order of work (version 2.1, 2026-12-03) |
| [accuracy-gate.md](accuracy-gate.md) | how to check a change that alters numerics; the serving benchmark cannot see it |
| [analysis/](analysis/) | the scripts and outputs behind the plan's tables: `regime.py` (state of each run from its saved logs, also as JSON), `cycle_model.py` (the prediction model, reads that JSON), `pfstats.py`, `dstats.py` |
| [../skills/musespark-perf/](../skills/musespark-perf/SKILL.md) | the skill: rules, what was already tried and why it failed, Anvil kernel probes |

When the plan changes, write a new dated version at the top of `PLAN.md` and keep the predictions of the old one:
they are what the next result is checked against.
