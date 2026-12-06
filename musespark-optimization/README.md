# Muse Spark optimization

Opened 2026-12-03. Working documents for making Muse Spark serving faster on TPU7x. Measurements stay in the
dated write-ups under [benchmarks/](../benchmarks/); this directory holds what is decided from them.

| file | what |
|---|---|
| [PLAN.md](PLAN.md) | the current plan: the measured runs, where a request's time goes, every lever with a predicted gain or a ceiling and a probe, what changed from the versions before (version 2.3, 2026-12-04) |
| [DECODE.md](DECODE.md) | the decode pod (second version, 2026-12-06): a step measured per program from the pods' own launch log (24.0 ms of programs at 16 requests, the megakernel's program 20.7 ms), the 10% to 14% of the time at the cap that is idle or waiting around batch changes, why p90 interactivity is the mean step at the cap, what is ruled out, what can move the step, and three cheap measurements asked of whoever submits cdk jobs |
| [accuracy-gate.md](accuracy-gate.md) | how to check a change that alters numerics; the serving benchmark cannot see it |
| [analysis/](analysis/) | the scripts and outputs behind the plan's tables: `fetch_results.py` (a run's published result, from the job bucket), `reqstats.py` (the client's per-request records), `stagejoin.py` (those records joined to the prefill batch trace), `regime.py` (state of each run from its saved logs), `cycle_model.py` (the prediction model), `pfstats.py`, `dstats.py`; for the decode step: `stepfit.py` (step time by running requests from the decode logs), `xstep.py` (device time per program from a decode xprof), `dutycycle.py` (TPU metrics of a job's pods from Cloud Monitoring) For the decode from Cloud Logging: `podlog.py` (reads a pod's lines back), `podlog_decode_lines.sh` and `podlog_sample.sh` (fetch a run's `Decode batch` lines, and windows of one device's launch log), `stepmean.py` (true mean step per 40 forwards), `poolstep.py` (step at the cap against the KV pool's state, fence counts), `launchlog.py` (per-program device timeline, cost of batch changes), with outputs dated 2026-12-06 and `runs-2026-12-06.json`. |
| [../skills/musespark-perf/](../skills/musespark-perf/SKILL.md) | the skill: rules, what was already tried and why it failed, Anvil kernel probes |

When the plan changes, write a new dated version at the top of `PLAN.md` and keep the predictions of the old one:
they are what the next result is checked against. Version 2.1 is at commit `23582e2`; its forecasts and how they
came out are sections 3 and 9 of the current plan. Version 2.2 is at `4b28813`; it misread the prefill batch
trace, and section 9.1 says how.

## Where a run's data is

A cdk job leaves its files in `gs://cloud-devkit/jobs/<job>/`, also after the job is deleted:

| path under the job | what |
|---|---|
| `logs/<job>-bench-0/<pod>/bench.log.gz` | the bench log; its `Publishing c<N> to CDK (exit=...)` line is the result |
| `outputs/<job>-bench-0/<pod>/bench/conc_<N>/aiperf_artifacts/profile_export.jsonl` | one record per request: send time, first token, chunk gaps, token counts |
| `outputs/<job>-sglang-server-0/<pod>/sglang-server/pftrace/prefill-batches-<pid>.tsv` | the prefill's batch trace, one file per pipeline stage |
| `logs/<job>-sglang-server-0/<pod>/sglang-server.log.gz` | the server log, last minutes only |
| `recipe.yaml` | the configuration that ran |

A job that was restarted has several pods: take the one whose files were written last.

The pods' whole stdout and stderr are also in Cloud Logging (project `cloud-tpu-shared-capacity`, pod
`<job>-sglang-server-0-0-*` for the prefill and `-0-1-*` for the decode), for as long as it keeps them: every
`Decode batch` line, the `KV free fence` lines, and the runtime's line for each program launch and completion.
`analysis/podlog.py` reads them. Stretches of about 22 s are missing there, 60 to 290 per hour. The saved
server-log samples in `benchmarks/2026-12-01-musespark-pd-perf-analysis/logs/` keep about one `Decode batch`
line in eight.
