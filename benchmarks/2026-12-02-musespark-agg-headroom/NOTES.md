# Running notes (2026-12-02)

Side task next to the P/D work in `../2026-12-01-musespark-pd-perf-analysis/` (see its JOURNAL.md). Nothing was
submitted, deleted or changed on any cluster.

## What the two ids are

- `j-efba50e6-8112-4bd1-8628`: junyanxu, recipe `junyanxu-muse-spark-agentx-v11-repro`, 4 chips, cluster
  `cloud-tpu-inference-test`, 2026-12-01 03:00 to 05:18 UTC. Siblings by tag `junyanxu-agentx-muse-sub-dcc5fd2f60`:
  `j-82f61031-8bb7-43a5-8db6` (c22), `j-72cb29f9-b637-4a27-9160` (c16), `j-2f7cd364-c537-4cef-a91c` (c10), all on
  the older commit `9cfa4dfcd0`.
- `j-4fa4fabd-6846-4796-83b2`: junyanxu, recipe `musespark-gpu-target`, a 30 s publisher job with 0 chips that
  writes one InferenceX point (`CURVE=agentic-vr200-dynamo-trt-fp4-8gpu-mn-disagg-offload-radixark-dflash2-p1xtp1ep1-d1xtp4ep4 CONC=264`).
  The curve is the tag `musespark-vr200-nov19-curve`: six jobs (`cdkx job list -a -H -n 500 -t musespark-vr200-nov19-curve -o json`).
  Source data: `processed_curves.json` inside the `gpu-targets-musespark` pod (recipe
  `recipes/inferencex/muse-spark/gpu-targets/`); not read.
- `cdkx job desc` returns both jobs under the default and the gsc settings alike (same database).

## Data used

- `cdkx job desc <id>` for the ten jobs -> `points.json`.
- `gsutil ls -l -r gs://cloud-devkit/jobs/j-efba50e6-8112-4bd1-8628/` (846 MiB). Copied to
  `/mnt/disks/scratch/alisachen/agg-headroom/j-efba50e6-8112-4bd1-8628/`: `server.log` (25 MB),
  `profile_export.jsonl` (27 MB, one record per request), `profile_export_aiperf.json`, `server_config.json`,
  `launch_plan.json`, `launch_meta.json`, `benchmark_command.txt`, `summary.json`, `recipe.yaml`.
  Not copied: `server_metrics_export.json` (659 MB), the timeslice exports (173 MB).
- `debugging/perfetto/trace.json.gz` is 175 bytes: no trace. No `.xplane.pb`.

## How the numbers were made

- `python3 scripts/client_attribution.py <dir>`: phases, lane-time split, concurrency in decode / waiting.
- `python3 scripts/server_attribution.py <dir>`: window 04:15:48 to 05:16:16 UTC; per-n decode throughput.
  Step time = n x accept / throughput, taken at the p90 of throughput per n (lines that include a prefill batch
  read low). 165,240 steps = 4,131 lines x 40; cross-check: 3,845,537 output tokens / (7.65 x 3.06) = 164K.
- Decode share: sum over n of lines x 40 x step(n) = 2,206 s (envelope) or 2,680 s (P/D fit 6.5 + 1.27 n).
- VR200 at a TPU interactivity: linear between (120.3, 165,142), (277.8, 92,457), (400, 73,532), (568.2, 46,985).
- Server config of the TPU run: `max_running_requests` 20, chunked prefill 8,192, `speculative_num_draft_tokens` 4,
  hicache 72 GB write_through, session radix cache on, megakernel built for 1 to 20 requests (rows 8 to 80).

## Dead ends and cautions

- `google.auth` is not in `venv-ws1`; plain `gsutil` reads worked.
- The decode log's `gen throughput` covers the whole interval between lines, prefill included, so medians
  understate the kernel; hence the p90 envelope.
- `n` in a decode line is the instantaneous count, not the interval average.
- The n = 16 to 18 rows have 12 lines in total.
- `tpu_utilization_score` 0.555 is for the whole job (startup included).
- The journal's entry-12 roofline (13.3 ms at 6 requests) is slower than what this run measures (11.5 ms).
- The curve was not refreshed from the InferenceX API.

## Open for whoever continues

1. 60 s xprof of this aggregated config in steady state to measure prefill and idle directly.
2. Rederive the decode bandwidth bound for 4-token rows.
3. Microbenchmark rows 24 / 48 against padded 32 / 64.
