# Muse Spark P/D tuning: handoff and working log

The handoff document of this work: goal, status, rules, code, how to run and reproduce, what is left, and a dated
record of each idea with its test and outcome, including the ideas that turned out wrong.
Settled conclusions are in [README.md](README.md); every job with its links is in [JOBS.md](JOBS.md). Times are UTC.
Outcome is one of: held, wrong, open, dropped.

## Start here (for an agent taking over)

Read in this order:

1. This file to the end: goal, status, rules, code, how to run, how to reproduce, what is left.
2. [README.md](README.md): the measured numbers and the analysis they support.
3. [JOBS.md](JOBS.md): every job with status, stored metrics and links.
4. [../../skills/cdk-gsc/SKILL.md](../../skills/cdk-gsc/SKILL.md): running on the gsc cluster. It is installed on the
   VM as the skill `cdk-gsc`. The general cdk skill is `~/.claude/skills/cdk/CDK.md`.
5. [../2026-11-24-musespark-pd-gpu-headroom/README.md](../2026-11-24-musespark-pd-gpu-headroom/README.md): the first
   report, with the stage attribution against VR200.

The work runs from one VM (`instance-20260515-011054`). Paths below are on that VM.

## Goal

Set by the owner on 2026-11-24 and extended on 2026-12-01:

1. Lift the whole TPU P/D curve of `metrics.token_throughput_per_chip` against `metrics.p90_interactivity_tok_s`
   for Muse Spark on TPU7x (PP8 prefill on 4 chips, TP8 decode on 4 chips, AgentX trace replay).
2. Compare with the GPU curve (VR200) and with TPU aggregated serving like for like: same concurrency definition,
   dataset and metrics.
3. Say which stage holds the gap: prefill, decode or the P/D transfer.
4. Tune the pairing ourselves, keep analysing and benchmarking, and carry an idea through until a measured
   improvement has landed.
5. Write a performance analysis: what has to be done to reach VR200, or aggregated serving at the same level.
6. Use the booked capacity on the gsc cluster: `r-e0f62` (cdk, 64 chips, 08:00 to 10:30 UTC on 2026-12-01) and
   `r-2a049` (non-cdk namespace, 64 chips, 16:00 to 17:45 UTC on 2026-12-01).
7. Before any megakernel work, read the megakernel branch of the aggregated runs and reuse what is there.
8. Record every hypothesis, implementation and result in this repository.

### The target, in numbers and on the dashboards

The curve to move is `metrics.token_throughput_per_chip` (y) against `metrics.p90_interactivity_tok_s` (x): up and to
the right. One point per job; a sheet (one line) per configuration.

| Dashboard | Link | What it shows |
|---|---|---|
| `d-c48f8e92-e88b-460e-9b93` | https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-c48f8e92-e88b-460e-9b93 (`go/cdk-portal/dash/d-c48f8e92-e88b-460e-9b93`) | **The target.** TPU P/D sheets against the VR200 and GB300 sheets of 2026-11-03 and the TPU aggregated sweeps. Charts: throughput per chip and million tokens per dollar against p90 interactivity, against p90 TTFT and against p90 E2E latency |
| `d-026c5a6c-5efd-439d-86ef` | https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-026c5a6c-5efd-439d-86ef (`go/cdk-portal/dash/d-026c5a6c-5efd-439d-86ef`) | Every TPU P/D arm. Charts: throughput per chip against p90 interactivity, and throughput, p90 TTFT, mean TTFT, p90 interactivity and p90 E2E against concurrency |

`cdkx dash desc <dash-id> --no-color` lists a dash's sheets and charts. The table under the charts has every stored
metric per job.

Reference points to reach (tok/s per chip at p90 interactivity):

| Curve | Points |
|---|---|
| VR200, 4 GPUs (sheet `musespark-vr200-dynamo-trt-fp4-mn-offload-radixark-dflash2-tp4ep4-agentx-nov03-4gpus`) | 85,017 at 193.1 (concurrency 48); 137,647 at 106.8 (concurrency 96) |
| TPU aggregated, 4 chips (sheets `junyanxu-agentx-muse-q4mk-*`) | 24,494 at 190.0; 31,876 at 120.6; 33,860 at 106.4 |
| TPU P/D, 8 chips, best so far | 17,928 at 118.6 (concurrency 32, cap 8); 18,704 at 88.7 (cap 12); 18,697 at 62.6 (no cap) |

The first milestone is the TPU aggregated line; VR200 is the final one. GPU numbers should be refreshed from the
InferenceX API before a comparison is published (`~/cloud-devkit/recipes/tools/inferencex/gpu_targets/gpu_targets.py`):
the dashboard sheets are a snapshot.

## Status (2026-12-01, 10:00 UTC)

| Item | State |
|---|---|
| Curve to the right | **Landed.** Decode running cap 8: p90 interactivity 62.6 to 118.6 at concurrency 32 for 4.1% of throughput. Knee at a cap of 8 to 12 |
| Curve upwards | Not yet. Throughput is pinned near 18,000 to 18,700 tok/s per chip by the decode (about 1.0 request per s) |
| Stage holding the gap | Decode first (total output flat from 8 running requests; 52% of its bandwidth roofline at 6 requests, 25% at 23), prefill second (about 1.3 requests per s at concurrency 48). The transfer does not limit throughput |
| Gap at interactivity near 107 to 119 | P/D 17,928, TPU aggregated 33,860 (1.9x), VR200 137,647 (7.7x) tok/s per chip |
| Decode profile | Traces at 6 and 20 running requests: MoE is the larger part and saturates, attention grows linearly with the batch and is at about 20% of its bandwidth bound |
| Prefill cache at concurrency 48 | Recomputes of cached context measured (203 in an hour). Cause under test |
| Megakernel branch | Read. v2 decode usable and under test; TP8 megakernel prefill is slower than PP8 by the branch's own numbers |
| gsc cluster | Working; procedure in [the cdk-gsc skill](../../skills/cdk-gsc/SKILL.md) |
| Report | [README.md](README.md), working draft |

Running now, all on gsc:

| Job | What | Expected |
|---|---|---|
| `j-6d3e276e-21eb-403f-bd38` | submission branch as it is: PP8 prefill, v2 decode, 600 s; full server logs collected to diagnose the warm-up failure of 2026-11-24 | about 11:20 |
| `j-01fbc592-e567-4046-b51b` | xprof at 16 running requests | about 10:25 |
| `j-be59f085-239e-4acf-98f2` | concurrency 48, cap 8, per-request recompute diagnostics | about 11:45 |
| `j-136ea185-c86d-4bf9-92d3` | the same plus the sliding-window cache change | about 11:45 |

Next, in order: read those four; decide between a configuration change and a code fix for the window cache; run
one prefill with two decodes if the prefill has the headroom; use `r-2a049` at 16:00 for the short runs it can hold
(1 h 45 min, so traces and probes, not 3600 s points).

## Rules the owner has set

- Answer the owner in Chinese. Repository documents are in English.
- Tag every cdk job `agent-jobs,alisachen`. Write job and dash ids in full, everywhere.
- Delete a job as soon as its outputs are collected. Never delete or restart a job of another user; check `user`
  in `cdkx job desc` first.
- On cdk clusters use kubectl read-only (`get`, `describe`, `logs`). Never `apply`, `create`, `delete` or `patch`
  cdk objects. Direct JobSet submission is allowed only in non-cdk namespaces the owner names
  (`ubench-regression-tests` on `bodaborg-tpu7x-nap`, booked `r-xxxxx` namespaces on gsc).
- Never print, copy or modify `~/.cdk.ini`. Never regenerate a kubeconfig with gcloud.
- No nodepool pins in cdk jobs. No runs at p-state 7. Do not gate results on a 5 s TTFT SLO.
- Every table that compares an option off and on carries gain columns.
- A comparison with GPU numbers states that concurrency definition, dataset and metrics match, and lists what does not.
- Keep submissions proportionate; do not launch a large batch nobody asked for.
- Commit to this repository as `alisachen-google <280552753+alisachen-google@users.noreply.github.com>`, with no
  co-author or tool trailers. Pushing here is allowed. Push nothing to the sglang repositories (fork or upstream)
  without the owner's word; upstream PR 2202 stays a draft.
- The 120-minute limit of `ubench-regression-tests` is deliberate: do not work around it.
- Shared hosts: never kill a process you did not start. No bare `git stash`. No `pkill` on a pattern that matches
  your own command line.
- When the ADC token expires (`invalid_rapt`, or `cdkx: failed to parse ack codes`), the owner drops a new file at
  `gs://alisachen/tmp/adc.json`; `/mnt/disks/scratch/alisachen/tmp/wait_adc.sh` installs it and deletes the bucket
  copy. It expires about once a day.

## Code

| Tree on the VM | Base | Local changes | Used for |
|---|---|---|---|
| `/mnt/disks/scratch/alisachen/sglang-agentx-wb` | `be53364f9d` (detached; an ancestor of `agentx-offload-scaleout`) | uncommitted, saved as [repro/write-back-tree.local.diff](repro/write-back-tree.local.diff) | **Every full measured P/D point.** PP8 prefill, TP8 decode with the megakernel of early November, write-back prefill |
| `/mnt/disks/scratch/alisachen/sglang-agentx-offload` | branch `agentx-offload-scaleout`, `12a73c2d32` | none | The same plus the session-hash router needed for more than one engine per role, and the KV offload to decode DRAM. Not used on 2026-12-01 |
| `/mnt/disks/scratch/alisachen/sglang-musesub` | branch `musesub-pd` on `upstream/inferencex/musespark_submission` (`341a163eaf`) | four local commits, saved as [repro/submission-tree.local-commits.patch](repro/submission-tree.local-commits.patch) | The stack of the aggregated runs: megakernel v2 (`sglang_tpu/muse_megakernel_v2/`, read its README first), megakernel prefill, block-256 experts |

All three are worktrees of one clone whose remotes are `origin` (the fork `alisachen-google/sglang-torchtpu`) and
`upstream` (`sgl-project/sglang-torchtpu`). Jobs take a tree through `--map-dir`, which packages the directory at
submit time, so a later edit does not change a job already submitted.

What the local changes add (environment variables read by `benchmark/tpu/recipe/configs/muse_spark/agentic.py`
inside the server container):

| Variable | Tree | Effect |
|---|---|---|
| `MUSE_PREFILL_WRITE_POLICY=write_back` | write-back | prefill `hicache_write_policy` (the "write-back" arm) |
| `MUSE_DECODE_MAX_RUNNING=<n>` | write-back | decode `max_running_requests` (the running cap) |
| `MUSE_DECODE_HICACHE_GB=<n>` | write-back | decode host cache per rank |
| `MUSE_PD_ARGS_JSON`, `MUSE_PD_ENV_JSON` | both | JSON merged over the role's `server_args` and `runtime_env`; `null` drops a key |
| `MUSE_LIBTPU_EXTRA` | write-back | appended to `LIBTPU_INIT_ARGS` |
| `MUSE_PROFILE_SKIP_DECODE`, `MUSE_PROFILE_DEVICE_TRACER_LEVEL` | write-back | xprof capture delay and device tracer level (`sglang_tpu/profile_auto.py`, `sglang_tpu/profiler.py`) |
| `MUSE_PD_PREFILL_TP8=1`, `MUSE_PD_MK_PREFILL=1` | submission | TP8 prefill with the megakernel prefill program (measured slower than PP8; kept for reference) |
| `MUSE_PD_PROFILE`, `MUSE_PD_QBLOCK` | submission | serving profile and expert block size |

The recipe is `musespark-pd-agentx-alisachen`: `~/cloud-devkit/recipes/experimental/alisachen/musespark-pd-agentx.jsonnet`,
an untracked local file registered in `~/cloud-devkit/recipes.yml`; a copy is in
[repro/musespark-pd-agentx.jsonnet](repro/musespark-pd-agentx.jsonnet). Its parameters that matter:

| Parameter | Meaning |
|---|---|
| `OWNER_LAUNCHER=true` | **Required.** Serves through the tree's `muse_spark_agentx_launcher.sh` with the AgentX configuration (fp8 KV, decode pool 4.41M tokens). Without it the recipe serves the nightly configuration and AgentX prompts fail with HTTP 400 |
| `PREFILL_ENV`, `DECODE_ENV` | JSON objects exported as environment variables in the prefill and the decode pod. In launcher mode `PREFILL_ARGS` and `DECODE_ARGS` are ignored |
| `SERVER_IMAGE` | `...junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg` for the write-back and offload trees; `...:muse-submission-c8-4723539995` for the submission tree, together with `TPU_SYNC_VERSION=0.0.1.dev20261112081648` |
| `CLIENT_CONCURRENCIES`, `SERVER_CONCURRENCY=32`, `DURATION` | client concurrency levels, the server configuration to load (always 32 so far), measured seconds |
| `NUM_PREFILL`, `NUM_DECODE`, `ROUTER_POLICY=session_hash`, `ROUTER_SESSION_HEADER=X-Correlation-ID` | more than one engine per role; needs the offload tree's router |
| `TPU_TOPOLOGY`, `EPHEMERAL_STORAGE`, `MODEL_STORAGE_CLASS` | gsc only, see below |

A full point is 3600 s measured and takes about 125 minutes: about 45 to start (weights, compile, warm-up of the
buckets), about 13 to 20 of client warm-up, 60 measured. A 600 s run takes about 75 minutes and has not reached a
steady prefix-cache hit rate, so use it for traces and smoke tests, not for points.

## Running jobs: cdk, clusters, capacity

### The two ways to call cdk

`~/bin/cdkx` wraps `~/bin/cdk` and adds the agent ack codes. Always go through it.

```bash
# default cluster (cloud-devkit-gke)
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" KUBECONFIG="$HOME/.config/cdk/kubeconfig"

# gsc cluster (bodaborg-tpu7x-gsc): the three exports go together
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" \
       KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
```

Booking notices say `CDK_PROFILE=...`; this cdk build ignores that variable silently. Use `CDK_CLUSTER`.

Useful commands (all read-only except `create`, `delete`, `retry`):

```bash
cdkx usage -o json                      # nodes and chips of the selected cluster
cdkx job list -n 30 -o json             # my jobs; the database is shared by all clusters
cdkx job desc <id> --no-color           # state, events, stored result (YAML)
cdkx recipe render musespark-pd-agentx-alisachen <K=V ...> --no-color   # dry run; do it before a new kind of job
cdkx job create ... ; cdkx job delete <id> ; cdkx job retry <id>
```

`job_status` is the cluster view (`InQueue`, `Pending`, `Running`, `Succeeded`, `Failed`, `Deleted`); `state` is
cdk's lifecycle and reaches `Complete` a minute or two after `Succeeded`.

### Which cluster

| Cluster | Use it when | Limits |
|---|---|---|
| gsc (`bodaborg-tpu7x-gsc`) | **Default choice since 2026-12-01.** Shared queue `cdk-cluster-queue` of 768 chips admitted 8-chip jobs within a minute all day; model download takes about 4 minutes | Needs `TPU_TOPOLOGY=2x2x2 EPHEMERAL_STORAGE=none MODEL_STORAGE_CLASS=dynamic-rwo --log-mode k8s-sync-log`. Results are not recorded and server logs are archived as a tail (see "After a gsc job"). A node can evict a pod (`EvictionByEvictionAPI`); cdk then restarts the job from the beginning |
| default (`cloud-devkit-gke`) | Its non-spot pools have free chips | On 2026-12-01 only `tpu7x-singlehost-spot` was online and 200 workloads were queued. A two-hour job on spot was preempted five times on 2026-11-24 |
| `bodaborg-tpu7x-nap`, namespace `ubench-regression-tests` | Smoke tests under 120 minutes, submitted as a JobSet with kubectl (`/mnt/disks/scratch/alisachen/ubench-muse/ubench_submit.sh`) | Workloads are suspended at 120 minutes. On 2026-12-01 two jobs waited 38 minutes on the capacity check and were withdrawn |

### Finding capacity

```bash
# free chips per pool on the selected cluster
cdkx usage -o json | python3 -c '
import collections, json, sys
p = collections.defaultdict(lambda: [0, 0])
for n in json.load(sys.stdin):
    t = n.get("tpu") or {}
    if t: p[n.get("node_pool", "")][0] += int(t.get("allocatable") or 0); p[n.get("node_pool", "")][1] += int(t.get("requests") or 0)
for k, (a, r) in sorted(p.items(), key=lambda x: -(x[1][0] - x[1][1])): print(f"{k:34s} chips={a:5d} free={a - r:5d}")'

# queues: pending and admitted workloads; bookings show up as r-xxxxx while their window is open
kubectl get localqueue -n cloud-devkit-jobs
kubectl get clusterqueue cdk-cluster-queue -o jsonpath='{.status.flavorsUsage}'

# a spot node? (default cluster only)
kubectl get node <node> -L cloud.google.com/gke-nodepool,cloud.google.com/gke-spot
```

On the default cluster a job that lands on a spot pool will probably not finish a two-hour run; prefer gsc. On gsc
the pending count of `cdk-local-queue` and the used chips of `tpu7x-flavor-v2` (quota 768) tell whether a job will
start at once.

### Bookings

The owner books capacity and passes on the notice. Times in notices are PST: add 8 hours for UTC.

| Queue | Window (UTC, 2026-12-01) | Kind | Use |
|---|---|---|---|
| `r-0d722` | ended about 07:00 | cdk, 64 chips, gsc | used for the first gsc submissions |
| `r-e0f62` | 08:00 to 10:30 | cdk, 64 chips, gsc | jobs of the owner are routed there by cdk with no change to the command |
| `r-2a049` | 16:00 to 17:45 | "normal" (not cdk), 64 chips, gsc | namespace `r-2a049`, LocalQueue `multislice-queue`. Submit a JobSet with kubectl or xpk: name of 20 characters or fewer, annotation `cloud.google.com/gke-tpu-slice-topology: <shape>` on the JobSet and on its pod template. **Not exercised yet from this VM.** 1 h 45 min holds a 600 s run, not a 3600 s point |

- A cdk booking only decides which queue admits the job. With no booking the job goes to the shared queue, which
  has worked equally well so far. Jobs still pending when a window ends return to the shared queue. **A job still
  running when the window ends is stopped and restarted from zero in the shared queue**: at the end of `r-e0f62`
  (10:30) `j-be59f085-239e-4acf-98f2`, `j-136ea185-c86d-4bf9-92d3` and `j-6d3e276e-21eb-403f-bd38` were torn down at
  10:42 and running again at 10:53, losing 30 to 70 minutes each. A serving benchmark has nothing to checkpoint.
  Rule: a job submitted into a booking must finish before the window ends; otherwise submit it when no booking of
  ours is open, so that it starts in the shared queue.
- To use `r-2a049`, start from `/mnt/disks/scratch/alisachen/ubench-muse/ubench_port.py`: it turns a rendered cdk
  JobSet into one that runs outside cdk (weights from a gcsfuse mount, outputs to a bucket, a launcher ConfigMap as
  owner). It was written for `bodaborg-tpu7x-nap`; namespace, queue, buckets and the slice annotation have to be
  adapted for gsc, and the JobSet name shortened. Ask the owner for more bookings when a batch of full points is
  planned: three full points need 24 chips for a little over two hours.

### Submitting on gsc

```bash
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" \
       KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
GSC=(MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2)
cdkx job create musespark-pd-agentx-alisachen \
  -t "agent-jobs,alisachen,ws3,<experiment>,<sheet-tag>,conc-<n>" \
  --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "<tree>:sglang-server:/workspace/sglang" \
  "${GSC[@]}" OWNER_LAUNCHER=true SERVER_IMAGE=<image> \
  CLIENT_CONCURRENCIES=<n> SERVER_CONCURRENCY=32 DURATION=3600 BENCH_NAME=<name> \
  'PREFILL_ENV={...}' 'DECODE_ENV={...}'
```

Then, in the background for each job:

```bash
bash ~/my-tpu-inference/skills/cdk-gsc/gsc_logtail.sh <job-id>      # collects scheduler lines until the job ends
bash /mnt/disks/scratch/alisachen/tmp/waitany.sh <job-id> [<job-id> ...]   # returns when one is Succeeded or Failed
```

Check five minutes after a submit that the pods left `Init`, with the commands in the skill. The three ways a gsc
job stalls each look like "still pending" from the outside.

### After a gsc job

```bash
bash ~/my-tpu-inference/skills/cdk-gsc/gsc_publish.sh <job-id>   # writes the bench result into cdk (once state is Complete)
ls /dev/shm/gsclog/<job-id>/                                      # p.txt = prefill pod, d.txt = decode pod
cdkx job delete <job-id>                                          # after copying what is needed
```

`/dev/shm` is memory: copy the collected logs into `logs/` of this directory (gzip) before the VM is restarted.
`/mnt/disks/scratch` is full to within 250 MB; stream large logs from GCS instead of downloading them.

### Dashboards

A dash shows one line per sheet; a sheet is a tag. Give the jobs of one configuration the same sheet tag plus
`conc-<n>`, and add the sheet once:

```bash
cdkx dash add-sheet d-026c5a6c-5efd-439d-86ef <sheet-tag>     # TPU P/D arms
cdkx dash add-sheet d-c48f8e92-e88b-460e-9b93 <sheet-tag>     # against VR200 and GB300
```

Sheets in use: `alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-decode-run16`, `...-run12`, `...-run8` (running cap),
`alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-run8-swahost` (window cache change),
`alisachen-muse-tpu7x-pd-tp8mkprefill-agentx-writeback` (submission branch). A dash reads cdk's stored results,
so a gsc job appears only after `gsc_publish.sh`.

## Reproducing each experiment

All commands assume the gsc exports and the `GSC` array of the previous section. On the default cluster drop
`"${GSC[@]}"`, `--log-mode k8s-sync-log` and `CDK_CLUSTER`, and use `~/.config/cdk/kubeconfig`.

```bash
WB=/mnt/disks/scratch/alisachen/sglang-agentx-wb
SUB=/mnt/disks/scratch/alisachen/sglang-musesub
IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu
run() {   # run <tags> <tree> <image-tag> <bench-name> <concurrency> <duration> <PREFILL_ENV json> <DECODE_ENV json> [K=V ...]
  local tags=$1 tree=$2 img=$3 name=$4 c=$5 dur=$6 pe=$7 de=$8; shift 8
  cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,$tags,conc-$c" \
    --pending-timeout-seconds 3600 --log-mode k8s-sync-log --map-dir "$tree:sglang-server:/workspace/sglang" \
    "${GSC[@]}" OWNER_LAUNCHER=true SERVER_IMAGE=$IMG:$img CLIENT_CONCURRENCIES=$c SERVER_CONCURRENCY=32 \
    DURATION=$dur BENCH_NAME=$name "PREFILL_ENV=$pe" "DECODE_ENV=$de" "$@"
}
WBP='{"MUSE_PREFILL_WRITE_POLICY":"write_back"}'
```

A value of `MUSE_PD_ENV_JSON` or `MUSE_PD_ARGS_JSON` is JSON inside JSON: the inner quotes are escaped once, as in
the commands below.

| Experiment | Command |
|---|---|
| Write-back baseline (`j-c7068825-9edb-4f75-bcf4`, `j-b79b6fed-ab27-4012-8846`) | `run muse-wb,<sheet> $WB muse-disagg muse-wb-c32 32 3600 "$WBP" '{}'` (and 48) |
| Decode running cap N (`j-50182989-a5f1-44ed-ba63` for N=8) | `run muse-decode-cap,alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-decode-run8 $WB muse-disagg muse-wb-run8-c32 32 3600 "$WBP" '{"MUSE_DECODE_MAX_RUNNING":"8"}'` |
| Recompute diagnostics (`j-be59f085-239e-4acf-98f2`) | `run muse-prefill-cache,<sheet> $WB muse-disagg muse-wb-run8-diag-c48 48 3600 '{"MUSE_PREFILL_WRITE_POLICY":"write_back","MUSE_PD_ENV_JSON":"{\"SGLANG_RECOMPUTE_DIAG_MIN_TOKENS\":\"16384\"}"}' '{"MUSE_DECODE_MAX_RUNNING":"8"}'` |
| Window cache change (`j-136ea185-c86d-4bf9-92d3`) | as above with `MUSE_PD_ENV_JSON` = `{"SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"16384","SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST":"1","SGLANG_HICACHE_SWA_HOST_FRACTION":"0.6"}` |
| Submission branch, v2 decode (`j-369a7961-accd-4d65-bbdb`) | `run muse-mk-prefill-pd,alisachen-muse-tpu7x-pd-tp8mkprefill-agentx-writeback $SUB muse-submission-c8-4723539995 muse-sub-c32 32 3600 '{"MUSE_PD_PREFILL_TP8":"1","SGLANG_RAIDEN_MAX_MODEL_LEN":"1048576","SGLANG_RAIDEN_HOST_POOL_GB":"96","MUSE_PD_MK_PREFILL":"1","MUSE_PD_ARGS_JSON":"{\"hicache_write_policy\":\"write_back\"}"}' '{"MUSE_PD_PREFILL_TP8":"1","SGLANG_RAIDEN_MAX_MODEL_LEN":"1048576","SGLANG_RAIDEN_HOST_POOL_GB":"96"}' TPU_SYNC_VERSION=0.0.1.dev20261112081648` |
| Decode xprof at batch B (`j-9324ce54-9c1c-48e8-8dc5` for B=6) | see below |

Decode xprof. The decode's running cap fixes the batch; concurrency 48 keeps requests queued in front of it. The
capture opens once `MUSE_PROFILE_SKIP_DECODE` batches of at least `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS` requests
have run, and records `SGLANG_TPU_PROFILE_AUTO_STEPS` steps.

```bash
cap=6; minbs=6; skip=300      # for a large batch use cap=22 minbs=16 skip=40: the decode rarely holds 20 requests
E='{\"SGLANG_TPU_MK_TRACE_REGIONS\":\"1\",\"SGLANG_TPU_ENABLE_PROFILE_AUTO\":\"1\",\"SGLANG_TPU_PROFILE_AUTO_STEPS\":\"10\",\"SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS\":\"'$minbs'\",\"SGLANG_TORCH_PROFILER_DIR\":\"$CDK_OUTPUT_DIR/xprof\"}'
run muse-decode-profile $WB muse-disagg muse-wb-prof-run$cap-c48 48 600 "$WBP" \
  '{"MUSE_DECODE_MAX_RUNNING":"'$cap'","MUSE_LIBTPU_EXTRA":"--xla_enable_custom_call_region_trace=true","MUSE_PROFILE_SKIP_DECODE":"'$skip'","MUSE_PROFILE_DEVICE_TRACER_LEVEL":"2","MUSE_PD_ENV_JSON":"'"$E"'"}'
```

Traces land in `gs://cloud-devkit/jobs/<id>/outputs/<job>-sglang-server-0/<decode pod>/sglang-server/xprof/profile-auto-*-DECODE-TP-<r>/plugins/profile/<time>/*.xplane.pb`
(even ranks about 40 MB, odd ranks 0.5 MB). The trace of `j-9324ce54-9c1c-48e8-8dc5` is still there.

### Analysis tools (in this directory)

| Tool | Input | Output |
|---|---|---|
| `python3 xplane.py <trace.xplane.pb> "/device:TPU:0"` | one rank's trace | per-line totals: `XLA Modules`, `XLA Ops` (the megakernel is `muse_megakernel_r<rows>_q8`), `XLA TraceMe` (named regions: `moe`, `experts`, `attention`, `attn_core`, `ex_c1`...`ex_full`) |
| `python3 xtl.py <trace> "/device:TPU:0" "XLA Modules" 40 0.5` | the same | a timeline; the step period is the distance between megakernel starts. Ignore the first module call (about 600 ms of start-up) |
| `python3 steptime.py <file of "Decode batch" lines>` | `/dev/shm/gsclog/<id>/d.txt` | median step time and total output per running-request count |
| `python3 miss.py <file of "Prefill batch" lines> <hh:mm:ss> <hh:mm:ss>` | `/dev/shm/gsclog/<id>/p.txt` restricted to one rank's lines (`grep "PP0\]"` or `"TP0\]"`), and the measured window from the bench log | hit rate, tokens computed, recomputes of 32K tokens or more, host share |
| `python3 jobs.py > JOBS.md` | `jobs.tsv` | the job table with links; add a line to `jobs.tsv` for every new job |

The measured window of a run is between `Phase profiling (profiling) started` and `... complete` in the bench log
(`gs://cloud-devkit/jobs/<id>/logs/<id>-bench-0/<pod>/bench.log.gz`). The bench's final metrics are on the line
`Publishing c<N> to CDK (exit=0): {...}`; `exit=1` marks a run cut short, whose numbers must not be used.

Archived logs of the default-cluster runs are complete:
`gs://cloud-devkit/jobs/<id>/logs/<id>-sglang-server-0/<pod>/sglang-server.0.*.gz` (pod index 0 is the prefill, 1 the
decode). Stream them: `gsutil cat <file> | zcat | grep -a "Prefill batch"`. The extracts the analysis used are in
[logs/](logs/).

### Reading a result

- Compare a point with the baseline of the same concurrency and give the gain for throughput, interactivity and TTFT.
- One run per point so far; the first repeat is `j-be59f085-239e-4acf-98f2` against `j-5ecdc4b1-1f6b-4dd2-afc4`. Until
  its spread is known, treat differences of a few percent as unproven.
- Concurrency 32 is what this 8-chip pairing can hold. Concurrency 48 overloads the prefill cache; use it to test
  prefill changes, and 32 for the headline point.
- A cdk job that ran several concurrency levels stores only the last one.

## The analysis in one page

`tok/s per chip = requests per s x about 150,000 tokens / chips`. Requests per s cannot exceed what either stage can
do, and nothing else changes the ceiling.

| Stage (4 chips each) | Ceiling now | Evidence | What sets it |
|---|---|---|---|
| Decode | about 1.05 requests per s | total output flat near 1,000 to 1,100 tok/s from 8 running requests on | a step costs 7 ms plus 3.2 ms per request; MoE experts are 56% of it at 6 requests; the bandwidth roofline is 13 ms at 6 requests and 20 ms at 23, we measure 25.5 and 79 |
| Prefill | about 1.3 requests per s at concurrency 48 | active in 80% of the seconds at 1.02 requests per s | recomputed context (hit rate 94.6% against 97.3%) and a fixed cost per batch; full chunks run at the PP8 reference speed |

Targets on the 8 chips: 1.3 requests per s gives about 24,500 tok/s per chip, 1.8 gives the aggregated engine's
33,860, 7.3 gives VR200's 137,647.

## Not tried yet, in the order to try

1. **Read the four runs in flight** (table in "Status"). The v2 decode's step table is still missing:
   `j-369a7961-accd-4d65-bbdb` could not give it (its decode was starved by the TP8 prefill and logged no batch
   lines). It needs a run whose decode is saturated, which means the PP8 pairing on the submission branch (step 3). For the two
   concurrency 48 runs run `miss.py` and read the `Recompute diag` lines
   (`full_kv_hit`, `swa_branch`, `prefix`, `uncached`): a large `full_kv_hit` with a small `prefix` is a lost window.
2. **Window cache: configuration or code.** If the diagnostics show lost windows and
   `j-136ea185-c86d-4bf9-92d3` restores the hit rate to about 97%, make
   `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST=1` and a larger `SGLANG_HICACHE_SWA_HOST_FRACTION` the P/D prefill
   default and rerun concurrency 48 and 64. If the diagnostics confirm it and the switch does not help, the eviction
   order has to change in code: `evict_host` of the SWA component in
   `python/sglang/srt/mem_cache/unified_cache/components/swa.py` and the tree core's `swa_host_evict_passed_first`
   path, so that the last window of an idle session outlives superseded ones when sessions are on. Unit tests:
   `test/registered/unit/mem_cache/test_swa_host_evict_passed_first.py`.
3. **P/D on the submission branch with a PP8 prefill: blocked** (entry 13). Three attempts stall at the prefill's
   first warm-up program. Untried: the write-back tree's forced RPA prefill blocks and memory settings on that
   branch. Do not spend more runs on the TP8 megakernel prefill either.
4. **One prefill with two decodes** (12 chips, concurrency 64, cap 8 per decode): `NUM_DECODE=2
   ROUTER_POLICY=session_hash ROUTER_SESSION_HEADER=X-Correlation-ID` on the offload tree, to which the
   `agentic.py` switches of the write-back tree must be ported first (apply
   [repro/write-back-tree.local.diff](repro/write-back-tree.local.diff)). On gsc three 4-chip pods do not fill a
   slice: use `TPU_TOPOLOGY=2x2x4` with four pods (two prefills, two decodes is the other 16-chip option) or check
   what the webhook accepts with `cdkx recipe render` and one test submit. Worth it only if step 2 shows prefill
   headroom.
5. **Per-batch timing of the prefill.** Old logs have one-second timestamps. Either log a duration per batch or
   derive it from an xprof of the prefill (`SGLANG_TPU_ENABLE_PROFILE_AUTO=1` on the prefill role), to split the
   3.3 s of "prefill compute and send" into compute, host read-back and transfer, and to size the fixed cost of a
   small batch.
6. **Larger prefill host cache.** `hicache_size` is 60 GB per rank of 832 GiB on the host; through
   `MUSE_PD_ARGS_JSON='{"hicache_size":70}'`. Count 8 ranks plus about 100 GB of process memory against the cgroup
   limit of 804 GiB.
7. **Prefill chunk size.** The prefill inherits `max_prefill_tokens=4096`; a larger chunk needs new compile sizes.
8. **Decode kernel.** The cheap attention switches are exhausted (entries 6e to 6g): the long-context attention costs
   about 0.07 ms per request on two global layers whatever the stream count or the dot dtypes, and looks bound by
   MXU work on 128 query rows per KV token. What is left: (a) the MoE, which is 73% of the megakernel at the 6 to 8
   requests the capped decode runs at: try `MUSE_PD_QBLOCK=256` on the submission branch, and build a microbenchmark
   whose routing is not uniform (reuse a routing trace from a serving run) so that MoE changes can be measured;
   (b) an xprof inside the microbenchmark with `SGLANG_TPU_MK_TRACE_REGIONS=2` to split attention into KV wait, QK,
   softmax and PV before any structural change; (c) fewer query rows per KV token is not available (the verify
   width is fixed by the benchmark).
9. **A like-for-like run on both clusters**, to know whether gsc and default-cluster points can share a table.
10. **Run-to-run spread:** a second repeat of one concurrency 32 point.

**Abandoned, do not reopen:** the TP8 megakernel prefill in P/D (`MUSE_PD_PREFILL_TP8`, `MUSE_PD_MK_PREFILL`). It took
four probes to run and one full attempt (`j-369a7961-accd-4d65-bbdb`, deleted during a 41-minute client warm-up), it
is prefill-bound at about half the throughput of the PP8 pairing, and the megakernel README measures it 2 to 3 times
slower than PP8. The owner's rule: an idea that has failed is dropped, not retried in another form.

Ruled out, with the reason in the entries below: the verify width, the TP8 megakernel prefill, letting the prefill
decode when idle, the KV offload to decode DRAM at this scale (it cost 5% to 13% and the full KV pool is not the
limit), the transfer as a throughput lever.

## Pitfalls already paid for

- No `OWNER_LAUNCHER=true`: the job serves the nightly configuration and fails at warm-up with HTTP 400.
- `CDK_PROFILE` does nothing; without `CDK_CLUSTER` a "gsc" job goes to the default cluster.
- gsc: wrong topology (webhook rejection), `ephemeral-storage` (never admitted), `premium-rwo` (stuck in `Init`).
- gsc: no result in cdk until `gsc_publish.sh`; no server log unless `gsc_logtail.sh` ran during the job.
- A result published with `exit=1` (a run cut by a preemption) looks like a point on the dash. Check the bench log.
- A 600 s run has a cold prefix cache; its throughput is not comparable with a 3600 s point.
- An xprof threshold the decode never reaches captures nothing; check `Decode batch` lines for the batch sizes that
  occur before choosing it.
- Named megakernel regions and the extra libtpu flag invalidate the compile cache; start-up is longer.
- `/dev/shm` is mounted noexec and is lost on reboot; `/mnt/disks/scratch` is full.
- Read the branch's own documentation before building on a kernel path.

## Chain of ideas

### 2026-11-24

| # | Idea | Test | Outcome |
|---|---|---|---|
| 1 | A cap on the decode's running requests raises interactivity at constant throughput, because total decode output is flat from 8 running requests on | `MUSE_DECODE_MAX_RUNNING` in `agentic.py` (sets `max_running_requests`, keeps the compile buckets); caps 16 and 12 at concurrency 32 and 48 | **Held.** Interactivity +12% to +56%, throughput 0% to -2.4%, TTFT 12% to 38% worse |
| 2 | The megakernel prefill program in P/D speeds up the prefill | Switch `MUSE_PD_PREFILL_TP8` on the submission branch; four probes (see below) | **Wrong** as a throughput lever: it runs, at 10,000 to 11,400 new tokens per s, no faster than PP8 |
| 3 | Colleague: write_back and KVFreeFence serialize H2D reloads | Log counts | **Not supported**: no fence on the prefill; 38.7 ms of fence over 77 minutes on the decode |

Notes on 1: the first five jobs lacked `OWNER_LAUNCHER=true` and served the nightly configuration; they were deleted
and resubmitted. The pre-submit check had compared the environment and not the start script.

Probes of 2, each fixing the failure of the one before:

| Probe | Reached | Failure | Fix |
|---|---|---|---|
| `j-d4a90bbb-4bc8-43b2-91f5` | prefill program built | hidden-row draft path needs a PP prefill | ship the draft KV |
| `j-0288781c-5975-45b9-9407` | warm-up passed | image tpu-sync wheel too old for `num_staging_layers` | wheel `0.0.1.dev20261112081648` |
| `j-032a3580-61c9-402a-8cb4` | transfers reach the decode | Raiden slot sized for 8,192 tokens, every receive rejected | `SGLANG_RAIDEN_MAX_MODEL_LEN=1048576`, host pool 96 GB |
| `j-261db35b-f3ff-4bc7-bf8c` | full 600 s run | none | 9,089 tok/s per chip, prefill-bound |

### 2026-12-01

| # | Idea | Test | Outcome |
|---|---|---|---|
| 4 | Run on the gsc cluster (default cluster had spot nodes only) | See [the cdk-gsc skill](../../skills/cdk-gsc/SKILL.md) | **Held** after five fixes: `CDK_CLUSTER`, own kubeconfig, one `2x2x2` slice, no `ephemeral-storage`, `dynamic-rwo`; plus result replay and live log collection |
| 5 | The knee of the cap is below 12 | Cap 8 at concurrency 32 and 48; cap 6 for 600 s | **Held.** Cap 8: -4.1% and -6.9% throughput, +89% and +112% interactivity. Cap 6: -22% throughput. Knee at 8 to 12 |
| 6 | The 3.2 ms a running request adds to a step is its KV read | xprof with named megakernel regions at 6 running requests | **Wrong.** Attention is 5.2 ms of a 23.2 ms step; MoE experts are 13.0 ms |
| 6b | The trace at a larger batch will show which region grows with the rows | `j-01fbc592-e567-4046-b51b`: steps of 160 and 192 rows; [xregion.py](xregion.py) | **Held, and it qualifies 6.** From 48 to 160 rows the megakernel grows 2.4x: MoE 1.8x (14.9 to 26.9 ms, saturating as the weight model says), attention 3.3x (5.2 to 17.2 ms, linear in rows). At 20 requests attention takes 0.86 ms per request and step against 0.18 ms of KV read at the bandwidth bound. KV attention is not the main cost at small batch but it is the linear term at large batch |
| 6c | Junyan's megakernel v2 already fixes attention at large batch | Read-only comparison of `muse_megakernel/kernel.py` (write-back tree) with `muse_megakernel_v2/decode/tp/` (submission tree) | **Wrong.** The v2 decode attention is a line-for-line port: same per-request loop, 1,024-token chunks, per-head dots, dtypes. v2 turns the per-layer page refill hoist off by default (`SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS=0`), drops the 4-stream cap above 96 rows, and adds opt-in requantized experts (`SGLANG_TPU_MUSE_MK_QBLOCK=256`, a code comment measures 34.7 against 41.4 ms at 168 rows). Several switches the configs set are read by no code (`EXPERT_SPLIT`, `LARGE_STEP_ATTN_PIPE`, `KV_WRITE_PIPELINED`, `Y_EARLY`, `Y_BLOCK_SEND`). No stand-alone timing tool exists in either tree |
| 6d | A microbenchmark can stand in for a two-hour serving run when iterating on the kernel | `test/manual/tpu/bench_muse_megakernel_step.py` (copy in [repro/](repro/)): random weights at the real geometry, 8 layers of which 2 global, the serving decode's environment, 150K tokens of context per request; recipe `muse-mk-bench-alisachen` on one 4-chip host; about 7 minutes a run | **Held for attention, not for MoE.** Long minus short context reproduces the profiled attention core (11.2 ms scaled to 62 layers at 20 requests against 12.2 ms; 2.7 against 3.6 ms at 6). The MoE part reads about 1.8x the serving value because random weights route uniformly over all experts. Use it for relative changes only. A second torchrun in the same container reuses the compile cache and silently ignores `--cfg` overrides: one variant per job (`"traced": true` in the output confirms the override was compiled) |
| 6e | Above 96 rows the plan halves the attention streams (8 to 4); that is why attention is slow at large batch | Microbenchmark at 12 and 13 requests, and 8 streams forced at 20 | **Wrong.** Attention per request: 0.067 ms at 12 requests (8 streams), 0.069 at 13 (4 streams), 0.072 at 20; forcing 8 streams changes the step by under 1% |
| 6f | fp8 queries (`attn_opt=4 attn_q_fp8=True`) or fp8 probabilities (`attn_p_fp8=True`) make the long-context dots cheaper | One microbenchmark job each, 20 requests | **Wrong.** Step 8.91 and 8.80 ms against 8.81 ms; the long-context part 1.42 and 1.37 ms against 1.44 ms. Within run-to-run spread (about 1 to 2%) |
| 6g | Removing the zero padding of the per-head K and V halves saves half of the dots | Read `kernel.py` 4430-4470 | **Dropped.** A KV head is 64 wide and the dot contracts over 128; stacking both heads into one dot keeps the same multiply-add count. It needs a 64-wide contraction, not a loop change |
| 6h | Inside the attention, time goes to waiting for KV | xprof inside the microbenchmark with the inner regions named (`SGLANG_TPU_MK_TRACE_REGIONS=2`), 20 requests, `j-af5b9177-e09c-4d34-b921`; the markers inflate the step from 8.8 to 13.6 ms, so only the shares count | **Wrong.** Of 6.9 ms of attention: QK dots 3.3 ms, PV dots 1.6 ms, softmax 0.6 ms, KV unpack 0.1 ms, KV wait 0.05 ms. The attention is MXU work, not DMA; prefetch changes cannot help. QK costs twice PV for the same operand sizes, which is the one unexplained asymmetry |
| 7 | A narrower verify block would cut rows and expert cost | Read `agentic.py` | **Dropped.** Acceptance 4.05 is the reference for 8-token verify; changing one alone changes the benchmark |
| 8 | At concurrency 48 the prefill recomputes context it had cached | `miss.py` on the batch lines of two runs | **Held.** 203 recomputes of 32K tokens or more against at most 75 new sessions; 75% more tokens than at concurrency 32 |
| 8a | Cause: the KV cache is too small | Pool sizes in the start-up log | **Reopened** (first judged wrong). The full KV pool is large enough (3.39M tokens on device, 8.06M on host; working set about 7.2M), but see 8c |
| 8b | Cause: the host pool of sliding-window KV turns over, so a matched prefix loses its last window | `j-136ea185-c86d-4bf9-92d3` (evict-superseded-first and a 60% window share) | **Minor effect, and the test was void.** Lost windows are 8% of the large recomputes (8c). The switch was never active (8e) and the larger window share shrank the full-KV pool (8f); the run was restarted at the end of the booking and then failed |
| 8c | The runs already log one `Recompute diag` line per request that computes 16,384 tokens or more (set in `agentic.py`), so 8b can be read from the old logs | Classified those lines for the measured hour of both runs | **Held as a measurement, and it corrects 8b.** Concurrency 48: 255 such requests, 20.3M tokens. 145 of them (13.1M tokens, 65%) match **no** cached prefix at all; 34 match a prefix whose window is gone (1.7M tokens unusable, 8%); 76 use their hit in full and have a long new tail. Concurrency 32: 184 requests, 8.5M tokens; 60 with no match (3.2M). With at most 75 session starts at concurrency 48, about 70 requests lost a whole prefix. A lost window alone is the smaller effect. The likely link: the sliding-window host pool evicts a leaf atomically (`_evict_host_leaf`), which removes the node and its full KV with it, so pressure on that 2.2M-token pool shows up as whole prefixes gone. Still an inference; the pair of runs in 8b measures it |
| 8d | Run-to-run spread is small enough to read differences of a few percent | `j-be59f085-239e-4acf-98f2` repeats `j-5ecdc4b1-1f6b-4dd2-afc4` (concurrency 48, cap 8, gsc) | **Held.** 17,021 against 16,932 tok/s per chip (+0.5%), p90 interactivity 114.3 against 112.9 (+1.2%), TTFT mean 31.2 against 31.1 s. Its prefill hit rate over the hour is 95.1%, with 82 requests finding no cached prefix |
| 8e | The session cache of the P/D prefill is on but never receives a session id, and that loses the prefixes | Code study: `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST` is forced off while `enable_session_radix_cache` is on (`unified_tree_core.py:480`); the write-back tree's mini-lb forwards bodies only, and no `Radix sessions:` line appears in any earlier prefill log. Two runs: `j-82c7b424-645e-4c96-8a30` (router change of `12a73c2d32` brought into the tree, `ROUTER_SESSION_HEADER=X-Correlation-ID`; the decode then logs `Radix sessions: 1 open ids`) and `j-34b0a5ca-fd81-474f-b7df` (prefill `enable_session_radix_cache=false`, evict-superseded-first on) | **The finding holds; neither fix helps, and delivering the session id hurts.** Full hour against the control (17,021 tok/s per chip, p90 interactivity 114.3, TTFT 31.2 s, hit rate 95.1%): sessions off with evict-superseded-first 16,928 (-0.5%), 113.0 (-1.1%), 31.2 s, hit rate 95.1%, all within the 1% spread; session header forwarded 15,740 (**-7.5%**), 115.8 (+1.3%), TTFT 36.1 s (16% worse), hit rate 94.0%, with 2.5M matched tokens unusable for a lost window against 0.8M. Header sessions are released only by `/close_session`, so finished conversations stay protected, and every chunk leaves a window (8g) |
| 8f | The capacity that matters is the host pool of full KV alone | In the control the prefill's device pool is 23.5% used on average and 92% of the hits are read back from the host, so the cache lives on the host: 8.06M tokens of full KV for a working set near 7.2M at concurrency 48 (4.8M at 32, which fits). The earlier sum of device and host pools (11.4M) was the wrong capacity; the 60% window share made things worse because it cut this pool to 5.9M | **Open.** `j-d6a71b96-588d-4c8c-9cd1`: `hicache_size` 76 GB per rank (full pool about 10.2M tokens; host memory near the cgroup limit). `j-46cb0aff-1867-4899-b29a`: window share 0.30 with sessions off and evict-superseded-first, as the aggregated configuration does (full pool about 10.2M, window pool 1.47M) |
| 8g | With session ids present every 4,096-token chunk leaves a window (the insert stride is bypassed for any `session_id`) | Opt-in switch `SGLANG_SESSION_ID_DEFERS_CHUNKS=1` in `unified_radix_cache.py::defer_chunk_checkpoint` (default behaviour unchanged; unit test `test_defer_chunk_insert.py:139` not yet updated or run); `j-bafb8044-1ef2-4346-9fbf` with the session header forwarded | **Open** |
| 9 | With the hit rate restored the prefill reaches 2.6 requests per s | Batch counts per run | **Partly wrong.** Batch counts are equal at concurrency 32 and 48, so small batches carry a fixed cost; the ceiling is between 1.3 and 2.6 |
| 10 | One prefill with two decodes | Capacity arithmetic | **Open.** Up to +33% per chip if 9 lands near 2.6, nothing if it stays at 1.3 |
| 11 | Let the prefill decode when idle | Busy fractions of both engines | **Dropped.** Ideal gain 20% to 30%, still under aggregated; a PP8 prefill cannot hold a second weight layout |

### Entry 12: what the newer megakernel branch gives us, and the distance to the roofline

Read `sglang_tpu/muse_megakernel_v2/README.md` on the submission branch (the stack the aggregated runs use).

- Usable in P/D as it is: the v2 decode megakernel (the P/D decode role is the same engine). Being measured in
  `j-369a7961-accd-4d65-bbdb`.
- Already the fastest prefill for throughput: PP8. The document's own table has the TP8 megakernel prefill 2 to 3
  times slower than PP8 at every context, which settles idea 2 without the probes.
- Not wired for serving: the SP + EP prefill and the EP decode.
- Decode roofline, from the document's model (weights and KV read per step at 3.5 TB/s) applied to our load: 13.3 ms
  at 6 running requests and 20.1 ms at 23, against 25.5 ms and 79.0 ms measured on the older tree. We are at 52% of
  the roofline at 6 requests and 25% at 23. Expert weight traffic saturates near 128 rows, so the roofline is nearly
  flat in the batch while our step grows linearly.
- At the roofline the four decode chips would deliver about 2,860 tok/s at 12 requests and 4,670 at 23; VR200
  measures about 4,100 at about 32. The hardware ceiling is in the same range; the distance is in the implementation
  at large batch.
- Aggregated against its ceiling: about 0.9 of an estimated 1.0 requests per s on 4 chips. P/D: about 1.0 of an
  estimated 1.9 to 2.2 on 8 chips. Rough, and to be redone with the measured v2 step table.

Outcome: **open** until the v2 step table is in.

### Entry 13: the PP8 prefill of the submission branch stalls at warm-up (blocked)

The right pairing on the newer stack is its PP8 prefill with its v2 decode. Three attempts on gsc, 600 s each, with
the full server log collected live:

| Job | Change against the branch's P/D configuration | Outcome |
|---|---|---|
| `j-6d3e276e-21eb-403f-bd38` | none | decode ready after about 30 minutes; prefill silent after `Capture target verify TPU graph begin` / `Split graph into 1 partitions`, then `TpuDiagnosticCoordinator: Stall detected` about 8 minutes later on every host; never answers `/health` |
| `j-d29f55b8-8087-4b12-9073` | prefill `scheduler_recv_interval=1` (the write-back tree sets it with the comment that PP ranks skipping request recvs desync the stage relay) | same stall, same place |
| `j-4f8bee4c-9ecb-4ee1-9e14` | `MUSE_PD_SAL_DRAFT=1` on both roles (ship the draft KV, as the write-back tree does, instead of the hidden-row draft path) | same stall, same place |

The stall is in the first program the prefill runs during launch-time graph capture (the last compile messages name
`RPAd-p256-b4-q1-k256-sw2048` and `RPAm-p256-b1-q256-k256-sw2048-tr-spq-nm`, with a program VMEM requirement of 63.94M
against a 64 MiB limit). The log tail of the first attempt is in
`logs/j-6d3e276e-21eb-403f-bd38.prefill-stall-tail.txt.gz`. The write-back tree's prefill role differs in more ways
(forced RPA prefill blocks `256:32:768:2`, SWA blocks `128:512`, `mem_fraction_static=0.88`, no `max_total_tokens`);
those were not tried.

Outcome: **blocked, not pursued further** (three failures; the owner's rule). It needs someone who knows the PP8
prefill of that branch, or a port of the write-back tree's whole prefill role. Consequence: there is still no step
table of the v2 decode under load, and `MUSE_PD_QBLOCK=256` cannot be tested in P/D.

### Entry 14: the prefix cache is at its ceiling; the aggregated reference verifies 4 tokens, we verify 8 (2026-12-01, 14:40 UTC)

**Cache: closed.** The client prints the ceiling itself. In the bench log of the control
`j-be59f085-239e-4acf-98f2` (concurrency 48, cap 8): `Theoretical Prefix Cache Hit (%) 97.36` and
`Overall Usage Prompt Cache Read % 96.48`. The server is 0.9 points under what any cache could reach, so most
"no cached prefix" requests of entry 8c are trajectories that start cold (the replay starts each trajectory at 25% to
75% of its length), not evictions. Interim readings 26 minutes into the two capacity runs agree: a full-KV host pool
of 10.2M tokens instead of 8.06M gives a server-side hit rate of 95.6% (`j-d6a71b96-588d-4c8c-9cd1`) and 95.2%
(`j-46cb0aff-1867-4899-b29a`) against 95.1%. Entry 8f is therefore **wrong**: capacity is not the limit either.
Read `Theoretical Prefix Cache Hit` in the bench log before any further cache work.

Final hour of the three cache runs against the control (17,021 tok/s per chip, p90 interactivity 114.3, TTFT 31.2 s,
client cache read 96.48% of a theoretical 97.36%):

| Run | tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean | Client cache read |
|---|---|---|---|---|---|---|
| `j-d6a71b96-588d-4c8c-9cd1` host pool 76 GB per rank | 17,319 | +1.7% | 111.8 | -2.2% | 29.8 s | 96.55% |
| `j-46cb0aff-1867-4899-b29a` window share 0.30, sessions off | 17,178 | +0.9% | 113.0 | -1.1% | 30.3 s | 96.54% |
| `j-bafb8044-1ef2-4346-9fbf` session header and `SGLANG_SESSION_ID_DEFERS_CHUNKS=1` (8g) | 16,825 | -1.2% | 114.5 | +0.2% | 31.6 s | not read |

All within about the 1% spread. 8g: the deferral switch recovers the 7.5% that the session header alone cost, and
gains nothing over not delivering the header. Leave the prefill cache configuration as it is.

**Verify width: reopened (idea 7 was dropped on a wrong reading).** `agentx.py` of both trees serves the aggregated
points from concurrency 16 on with a **4-token verify** and the golden acceptance of that width
(`GOLDEN_AL[3] = 3.06`); concurrency 22 is `(16 running, verify 4)`, concurrency 32 is adaptive `3:4` (4 tokens once
3 requests decode). The P/D config pins 8 tokens at 4.05 (`agentic.py`, `DRAFT_TOKENS`). So the aggregated reference
we compare against already runs the narrower block, and using it in P/D with its own golden acceptance is the same
benchmark rule. A megakernel step costs by rows: 8 requests of 8 rows and 16 requests of 4 rows are both 64 rows.
With `step = 7 + 3.2 ms per 8 rows`:

| Decode setting | Rows | Step | Output tok/s | Per-request tok/s |
|---|---|---|---|---|
| 8 tokens, cap 8 (the landed point) | 64 | 32.6 ms | 994 | 124 |
| 4 tokens, cap 12 | 48 | 26.2 ms | 1,402 (+41%) | 117 |
| 4 tokens, cap 16 | 64 | 32.6 ms | 1,502 (+51%) | 94 |

Prediction: at concurrency 48 the decode stops being the bound and the prefill (about 1.3 requests per s) takes
over, so throughput rises 15% to 40% at about the same interactivity. Falsifier: step time per row is not what
sets the cost (attention per request does not halve with the rows), or the prefill saturates first.

Runs (gsc, shared queue, 3600 s, write-back tree, no code change: decode
`MUSE_PD_ARGS_JSON={"speculative_num_draft_tokens":4,"torch_compile_max_bs":16,"tpu_compile_bs":[1..12,16]}`,
`MUSE_PD_ENV_JSON={"SGLANG_SIMULATE_ACC_LEN":"3.06","SGLANG_TPU_MUSE_MK_MAX_ROWS":"64"}`, prefill
`speculative_num_draft_tokens` 4): `j-953e47df-16d6-4239-bf34` (concurrency 48, cap 12),
`j-4be21d97-acd8-4188-907d` (48, cap 16), `j-ba548fba-0f20-45cc-bf75` (32, cap 12),
`j-51d7e39b-f816-46e1-9765` (64, cap 16). Sheets `alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-q4-run12` and `-run16`.

### Entry 15: 4-token verify lands (2026-12-01, 16:50 UTC)

**Held, smaller than predicted.** Full hours on gsc against the 8-token point of the same concurrency and cap:

| Concurrency / cap | 4-token job | tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean (8-token) |
|---|---|---|---|---|---|---|
| 32 / 12 | `j-ba548fba-0f20-45cc-bf75` | 20,507 (18,704) | +9.6% | 103.8 (88.7) | +17.0% | 6.8 s (7.7 s) |
| 48 / 12 | `j-953e47df-16d6-4239-bf34` | 19,807 (17,747) | +11.6% | 94.9 (83.1) | +14.2% | 21.1 s (24.9 s) |
| 48 / 16 | `j-4be21d97-acd8-4188-907d` | 20,135 (17,876) | +12.6% | 79.6 (65.6) | +21.3% | 18.5 s |

Decode step with 4-token blocks: `6.0 ms + 2.04 ms per running request` (8-token: `7 + 3.2`); 1,277 tok/s at 12
running, 1,335 at 16. The cost per request does not halve with the rows. The microbenchmark (JobSet `mkq-rows-4` in
the booked namespace `r-2a049`, 8 layers, ms per step) shows why: at a short context 8 requests of 8 rows and 16 of 4
rows cost the same (4.43), so MoE and the rest go by rows; the long-context attention adds 0.056 per request at 8
rows and 0.035 to 0.045 at 4 rows, so about half of it is a per-request cost that the row count does not touch.

| Case (requests x rows @ context) | Rows | Step, 8 layers |
|---|---|---|
| 8x8 @ 150K / @ 2K | 64 | 4.88 / 4.43 |
| 16x4 @ 150K / @ 2K | 64 | 5.16 / 4.43 |
| 8x4 @ 150K / @ 2K | 32 | 3.47 / 3.18 |
| 12x4 @ 150K | 48 | 4.34 |
| 16x8 @ 150K | 128 | 7.48 |

Throughput at concurrency 48 (19.8K to 20.1K) is not above concurrency 32 (20.5K) and the TTFT is still 18 to 21 s:
with the decode at 1,250 to 1,335 tok/s the **prefill is now the bound**. Next: the prefill profile
(`j-edfde4b0-64d7-4f02-8c93`, capture after 1,500 batches through the new `MUSE_PROFILE_SKIP_PREFILL` switch in
`sglang_tpu/profile_auto.py`). In the control's log the first batch of a request with a cache hit takes 0.73 s on
average for about 1.7K new tokens, where a full 4,096-token chunk takes 0.17 s: about 0.5 s per request is not
compute on new tokens, and it is there for device hits (0.53 s) as for host hits (0.76 s).

Submitting 4-token points: `/mnt/disks/scratch/alisachen/tmp/subq.sh <concurrency> <cap> <duration> [width]`
(copy in [repro/](repro/)); post-run steps: `fin.sh <job-id>`.

Infrastructure: four of twelve jobs this afternoon died at server start with `START_SESSION failed` (TPU
initialisation); restarts of a job reuse the same nodes, so delete and resubmit.

### Entry 16: first prefill profile; the prefill pads every batch to 4,096 tokens (2026-12-01, 17:15 UTC)

`j-edfde4b0-64d7-4f02-8c93` (8-token control, 600 s, capture after 1,500 prefill batches, 60 batches). Analysis
scripts and extracted data: `/dev/shm/pprof/` (volatile). Read from rank PP-0, 15.9 s, 265 ms per batch:

- The capture fell in the cold phase: every batch is a 4,096-token chunk with no cached prefix. **No cache-hit
  batch was captured**, so the 0.5 s per request of entry 15 is still unexplained. A 600 s run logs about 3,800
  batches on PP-0 and the measured phase starts near batch 2,100: use `MUSE_PROFILE_SKIP_PREFILL=2700`.
- Measured: a chunk's period is `145 ms + 0.68 ms per 1K tokens of context already in KV`. At 350K of context the
  global attention (`RPAm-...q256-k768`, 2 ops on this rank) is 257 of 379 ms (68%), MoE 48 ms, sliding-window
  attention 6 ms. The device never waits for the host (0.03 ms idle per batch); no bulk host-to-device copy.
- Inferred from one batch: a chunk of about 489 new tokens at 422K context still cost 332 ms against 412 ms for full
  chunks, so the attention cost goes with the context and hardly with the new tokens. The P/D prefill inherits
  `tpu_compile_tokens=[4096]` from the "large" aggregated profile (`agentx.py` line 160; smaller profiles compile
  1024, 2048 and 4096), so every short turn runs the padded 4,096-token graph.
- The device tracer kept only the first 3 s (8 steps); ranks PP-2/4/6 stall for seconds while other ranks export
  their traces. Use PP-0 and fewer steps.

Runs (4-token decode, concurrency 48, cap 12; reference `j-953e47df-16d6-4239-bf34`: 19,807 tok/s per chip, 94.9):
`j-28b224e7-856e-47d7-bdce` prefill `tpu_compile_tokens=[1024,2048,4096]` (3600 s; the config comment warns that
each graph holds page-table-sized metadata in host RAM, so it may not fit beside the 60 GB host pool);
`j-b466f7f6-0893-4984-b4fc` warm-phase prefill profile (600 s, skip 2,700, 40 batches). Submit script:
[repro/subq2.sh](repro/subq2.sh).

Microbenchmark `mkq-rows-5` (4-token rows at 150K context, 8 layers, ms per step): 4 requests 2.42, 8: 3.47,
12: 4.34, 16: 5.16, 20: 5.97, 24: 6.65, 32: 8.28. Linear, no cliff: cap 24 gives about 16% more decode output than
cap 16 at 22% lower per-request speed. Not useful while the prefill is the bound.

### Mistakes worth keeping

- Four probes went into a TP8 megakernel prefill that the branch's own README shows to be slower than PP8.
- The KV-read explanation of the decode step was stated as likely before any trace existed.
- "The hit-rate fix doubles prefill capacity" counted tokens only.
- On gsc the decode log of `j-b2238408-1558-4fc6-9927` was lost: the tail-only archive was noticed after the run.

## Entry 17 (2026-12-01 21:50 UTC): full 4-token curve; smaller prefill graphs do nothing

All runs gsc, 3600 s, write-back prefill, 4-token verify (golden acceptance 3.06) unless noted.
8-token numbers in parentheses are the same concurrency and cap from README section 2.1.

| Conc / cap | Job (4-token) | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean |
|---|---|---|---|---|---|---|
| 32 / 8 | `j-0b4a072c-f021-4f6f-b55b` | 19,715 (17,928) | +10.0% | 137.2 (118.6) | +15.7% | 9.3 s (11.4 s) |
| 32 / 12 | `j-ba548fba-0f20-45cc-bf75` | 20,507 (18,704) | +9.6% | 103.8 (88.7) | +17.0% | 6.8 s (7.7 s) |
| 32 / 16 | `j-bab30a92-4f0c-4f8e-9f9f` | 20,648 (18,666) | +10.6% | 87.2 (70.1) | +24.3% | 6.0 s (6.3 s) |
| 48 / 8 | `j-5cf7e168-a053-45be-99c8` | 18,773 (16,932) | +10.9% | 129.6 (112.9) | +14.8% | 26.4 s (31.1 s) |
| 48 / 10 | `j-8b37a757-cba0-43fe-a2b0` | 18,460 (no 8-token run) | n/a | 103.1 | n/a | 25.3 s |
| 48 / 12 | `j-953e47df-16d6-4239-bf34` | 19,807 (17,747) | +11.6% | 94.9 (83.1) | +14.2% | 21.1 s (24.9 s) |
| 48 / 16 | `j-4be21d97-acd8-4188-907d` | 20,135 (17,876) | +12.6% | 79.6 (65.6) | +21.3% | 18.5 s (21.4 s) |
| 64 / 16 | `j-be801cbb-1d19-4f66-b69e` | 13,151 (no 8-token run) | n/a | 98.7 | n/a | 75.7 s |

- Seven paired points: throughput +9.6% to +12.6%, p90 interactivity +14.2% to +24.3%.
- 48 / 10 sits below both 48 / 8 and 48 / 12 on throughput; run-to-run spread at c48 is
  therefore at least about 2%. Not rerun.
- 64 / 16 is an overload point: 2,810 requests against about 3,900 at c48, TTFT 75.7 s,
  cache read 94.3%. The drop to 13,151 is not explained yet (prefill queue vs client
  timeouts not checked). Do not plot it as part of the curve until it is.

Width check, 600 s, c48 cap 8, cold cache (compare only with each other): width 4
`j-7dd5c1cb-bd44-4e7d-8cab` 16,807 / 134.5; width 6 `j-5fbbbdcf-5604-480e-9dc0` 15,853 / 123.7.
Width 5 `j-fa820440-85bc-41ff-b11a` was preempted and requeued repeatedly for 5.5 hours and
never produced a result; deleted. Width 4 stays.

Prefill graph sizes (hypothesis from entry 16: short turns pay for the padded 4,096 graph).
`j-28b224e7-856e-47d7-bdce`, c48 cap 12, prefill `tpu_compile_tokens=[1024,2048,4096]`:

| | Tok/s per chip | Gain | p90 interactivity | Gain | TTFT mean |
|---|---|---|---|---|---|
| [4096] `j-953e47df-16d6-4239-bf34` | 19,807 | | 94.9 | | 21.1 s |
| [1024,2048,4096] `j-28b224e7-856e-47d7-bdce` | 19,777 | -0.2% | 95.5 | +0.7% | 21.4 s |

No effect. Either the padding cost is not where the ~0.5 s per request goes, or the smaller
graphs are not selected; the prefill log (saved) has not been checked for which. Idea dropped
unless the log shows the graphs were unused.

Warm-phase prefill profile `j-b466f7f6-0893-4984-b4fc` (600 s, 16,997 / 100.6 / 14.2 s) ran and
its logs are saved; the trace has NOT been analysed. That analysis is the next step: it is
the only data that can say where the ~0.5 s per cache-hit request goes.

All jobs above are deleted. Nothing is running.

## Entry 18 (2026-12-01 22:10 UTC): which stage limits; overload cliff; four runs submitted

Findings from the saved logs of the 4-token runs (tables in README section 5.4):

- The "warm" profile `j-b466f7f6-0893-4984-b4fc` did not capture warm serving: a 600 s run is still prefilling cold
  requests when the capture opens (40 chunks, 39 with no cached prefix; 230 to 325 ms each, back to back). So the
  per-request cost of a cache hit is still unmeasured. The earlier "0.73 s for the first batch of a cache hit" came
  from the `input throughput` field, which includes idle time before the batch; do not rely on it.
- Saved server logs are a sample of roughly half the lines (kubelet log rotation against a 12 s poll). Counts per
  second from them are not usable for a busy fraction. Ratios and means are.
- `Recompute diag` requests (16,384 tokens or more to compute) are about 5% of requests and about three quarters of
  the prefill's tokens; at concurrency 48, 72% of them match no prefix at all.
- Decode occupancy: at concurrency 32 cap 16 the decode runs 6.7 requests on average, so it is not the limit there.
  At 48, 17 requests sit pre-allocated or in transfer and hold 2.3M of the decode's 4.4M KV tokens. At 64, 60
  requests do, the pool is 94% full and the decode runs 6.4: this is the cause of 13,151 tok/s per chip.
- On the prefill, device-pool hits per cache-hit batch fall from 124K tokens (concurrency 32) to 29K to 42K (48) to
  6K (64); the rest is read back from host memory. More requests in flight evict each other's device KV.

Hypothesis: limiting the prefill to 8 requests in flight (`max_running_requests=8` on the prefill; default 32)
removes the cliff at 64 and keeps device hits high at 48.
Prediction: concurrency 64 from 13,151 to about 19,000 or more; concurrency 48 within -2% to +5% of 20,135, TTFT not
worse. Falsifier: concurrency 64 stays under 15,000.

Submitted (gsc shared queue, 3600 s, 4-token, cap 16):

| Job | What |
|---|---|
| `j-7ac7914a-0c58-41b2-a823` | concurrency 64, prefill `max_running_requests=8` |
| `j-ee24c98a-4ddb-44b9-89f3` | concurrency 48, prefill `max_running_requests=8` |
| `j-5e0ad0dc-7c67-4e74-a399` | concurrency 48, prefill profile of 120 chunks opening after 6,000 batches (steady hour) |
| `j-e7d35150-585a-41a6-bdd6` | concurrency 40, curve point |

Collectors: `autofin.sh` for each pair; summaries append to `/dev/shm/gsclog/results.txt`.
Dashboards `d-026c5a6c-5efd-439d-86ef` and `d-c48f8e92-e88b-460e-9b93` now carry the sheets
`alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-q4-run8`, `-run12`, `-run16`.

## Entry 19 (2026-12-02 00:35 UTC): the submission's v2 decode megakernel (dcc5fd2f60), microbenchmark

Owner's request: look at `j-efba50e6-8112-4bd1-8628` and use its decode megakernel in our P/D; microbenchmark first.

- `j-efba50e6-8112-4bd1-8628` (junyanxu, 4 chips aggregated, concurrency 32, 20 running, 4-token verify): 43,552
  tok/s per chip, p90 interactivity 115.5, TTFT 6.1 s. Image `sglang-torchtpu:muse-submission-dcc5fd2f60`, branch
  `upstream/inferencex/musespark_submission`. Megakernel v2 for decode and prefill (`MK_PREFILL=1`), experts
  requantized in blocks of 256 (`MK_QBLOCK=256`). **This is a newer aggregated reference than the 33,860 of the
  report: the gap from our best point is 2.1x, not 1.65x.**
- The submission tree used in entries 6c and 13 was 8 commits older. Those 8 commits are the 4-token decode work
  (#2420 attention, #2519 paired expert arms and depth-5 expert ring, #2528 unpaired y blocks, fp8 QK, pipelined
  attention tail). Entry 6c's "v2 attention is a line-for-line port" does not hold for dcc5fd2f60.
- The 4-token defaults only switch on with `SGLANG_TPU_MUSE_MK_QBLOCK=256` AND 16, 32 or 64 rows, i.e. 4, 8 or 16
  requests of 4 tokens (`ops._q4_tuned`). At 12 or 20 requests the kernel runs without them.
- New tree: `/mnt/disks/scratch/alisachen/sglang-musesub2`, branch `musesub2-pd` = dcc5fd2f60 + the two local commits
  with the `MUSE_PD_*` knobs + the bench script. `MUSE_PD_PROFILE="16:4:64"` selects 16 running, 4-token verify;
  `MUSE_PD_QBLOCK=256` passes `--mk-qblock`.
- Bench port (subagent): [repro/bench_muse_megakernel_v2_step.py](repro/bench_muse_megakernel_v2_step.py), submit
  script [repro/mkbench_v2.sh](repro/mkbench_v2.sh). Same cases and harness as the v1 bench of entry 6d.

Results, 8 layers of which 2 global, random weights, 4-token verify, ms per step (median of 20). v1 is the
write-back tree's kernel (entry 15/16 runs in `r-2a049`).

| Case | v1 | v2, no QBLOCK `j-e4917068-9465-47c2-bc9c` | Speed-up | v2, QBLOCK=256 `j-37a053c5-cc33-4101-a4cb` | Speed-up | q4 defaults on |
|---|---|---|---|---|---|---|
| 4x4 @150K | 2.42 | 2.340 | 1.03x | 2.249 | 1.08x | yes |
| 8x4 @150K | 3.47 | 3.376 | 1.03x | 2.962 | 1.17x | yes |
| 12x4 @150K | 4.34 | 4.224 | 1.03x | 3.821 | 1.14x | no |
| 16x4 @150K | 5.16 | 4.824 | 1.07x | 4.110 | 1.26x | yes |
| 20x4 @150K | 5.97 | 5.456 | 1.09x | 4.749 | 1.26x | no |
| 8x4 @2K | 3.18 | 3.116 | 1.02x | 2.770 | 1.15x | yes |
| 16x4 @2K | 4.43 | 4.360 | 1.02x | 3.626 | 1.22x | yes |

- The kernel runs outside a server and is 1.08x to 1.26x faster per step than v1 with its defaults on; without
  QBLOCK it is 1.02x to 1.09x.
- Most of the gain is in the short-context part (16x4 @2K: 0.80 ms of the 1.05 ms saved at 150K), i.e. experts and
  fixed per-layer cost, not long-context attention.
- Caveats: random weights route uniformly, so the MoE part reads high (entry 6d): relative only. The v1 numbers
  ran on image `muse-disagg`, v2 on the submission image (different libtpu). Requantized experts change numerics;
  in P/D the prefill would have to use the same weights for real acceptance.
- Both jobs deleted.

P/D probe on this tree: `j-08c8e62a-8f2f-4340-8727` (no QBLOCK; preempted in init, deleted) then
`j-0f83d918-a88f-444c-bf51` (600 s, concurrency 32, 16 running, decode QBLOCK=256, prefill PP8 with the write-back
tree's prefill role settings ported by config, image's own tpu-sync kept with `TPU_SYNC_VERSION=none`). Submit
script: `/mnt/disks/scratch/alisachen/tmp/subsub.sh`. Running at the time of writing.

Curve point: `j-e7d35150-585a-41a6-bdd6` (concurrency 40, cap 16, 4-token, write-back tree): 20,285 / 77.7.

Disk: `/mnt/disks/scratch` is full (under 100 MB free; 71 GB is the root-owned docker directory). Removed
`alisachen/tmp/uvcache` (unused uv cache). Asked the owner about pruning docker images; not done.

## Entry 20 (2026-12-02 01:20 UTC): P/D probe on the submission tree fails on both roles

`j-0f83d918-a88f-444c-bf51` (tree `musesub2-pd`, image `muse-submission-dcc5fd2f60`, 16 running, 4-token, decode
QBLOCK=256, `MUSE_PD_SAL_DRAFT=1`, prefill PP8 with the write-back tree's prefill role settings). Failed after 38
minutes, before serving. Evidence: `logs/j-0f83d918-a88f-444c-bf51.failure.txt.gz`.

- **Prefill: the same stall as entry 13**, fourth time. `Capture target verify TPU graph begin` at 00:34:28, then
  `TpuDiagnosticCoordinator: Stall detected` on every host at 00:42:34. Porting the write-back prefill settings
  (RPA prefill blocks, SWA blocks, `mem_fraction_static`, no `max_total_tokens`, `scheduler_recv_interval=1`) and
  keeping the image's tpu-sync did not change it. The submission tree's PP8 prefill is **dropped** for good.
- **Decode: new error at scheduler start**, `ValueError: Raiden swa layers have differing page layouts`
  (`raiden/pipeline.py` `layout_fingerprint`, reached from `DecodePreallocQueue` -> `PipelineTransfer` ->
  `pp_swa.build`). A draft SWA pool is compared with the target SWA class and differs. Which field differs
  (page shape, dtype, tiles) is not logged. Not seen in entry 13's first attempt (older commit, no sal draft, no
  QBLOCK, 8-token), where the decode came up. Untested which of sal draft / QBLOCK / the new commits causes it.

What is left to get the v2 decode kernel into P/D: a prefill that works (the write-back tree's) with the v2
decode. Two routes, neither tried:
1. Two trees in one job: write-back prefill pod + submission decode pod. Needs a per-role tree and image in the
   recipe, the same draft mode on both sides, and matching Raiden layout fingerprints across the two code versions.
2. Port `sglang_tpu/muse_megakernel_v2` (decode/tp, common, ops, expert requant) and its hook in
   `models/muse_spark.py` into the write-back tree. Needs the pallas ops of the image to match.

## Entry 21 (2026-12-02 01:25 UTC): cause of the decode error; mixed-tree probe prepared; credentials expired

Read-only study by a subagent (no jobs):

- **Decode error of entry 20**: the submission tree's `raiden/pipeline.py` `layout_fingerprint` strips the `draft.`
  prefix and requires a draft SWA page to equal the target SWA page. Target seq-along-lane pages are head_dim 64
  (`[16,4,256]`), draft pages head_dim 128 (`[32,4,256]`). Not related to QBLOCK, q4 or fp8 QK: the same error is in
  an older 8-token run log. The write-back tree has the fix (from upstream commit fad99490dc): draft classes kept
  apart plus a `draft_kv` field from the draft config.
- Ported that part by hand to `musesub2-pd` (commit 30c3d5866d; patch in
  [repro/submission-tree.raiden-draft-fingerprint.patch](repro/submission-tree.raiden-draft-fingerprint.patch)).
  A cherry-pick of the whole commit conflicts in 7 files; most of it is already in the submission tree.
- **Route chosen: two trees in one job** (write-back prefill pod, submission decode pod). The Raiden transfer code
  (`pp_swa.py`, chunk plan, tags, bootstrap) is identical between the trees apart from the fingerprint. Porting the
  v2 kernel into the write-back tree instead is about 25K lines touching shared MoE kernels.
- Known risks of the mixed pair: the submission tree runs on image `muse-disagg` here (one image per job), whose
  torch_tpu stack the submission's `pyproject_tpu.toml` says is 6% slower for Muse decode; the hidden-row draft path
  differs between the trees, so draft KV is shipped (`MUSE_PD_SAL_DRAFT=1`); requantized experts on the decode only.
- Recipe: `DECODE_CODE=<path>` added to `musespark-pd-agentx-alisachen` (owner launcher): the decode pods copy a
  second `--map-dir` tree over the code path. Copy in [repro/musespark-pd-agentx.jsonnet](repro/musespark-pd-agentx.jsonnet).
- Submit script: [repro/submix.sh](repro/submix.sh) `<conc> <running> <duration> <suffix> [qblock]`.
- `gsc_fasttail.sh` now waits 80 minutes for pods (was 8): the collector of `j-0f83d918-a88f-444c-bf51` had exited
  while the job was queued.

**Blocked at 01:18 UTC: ADC expired** (`Reauthentication failed`). The first mixed probe was not created. The
copy in `gs://alisachen/tmp/adc.json` (dated 2026-12-01 21:41 UTC) was installed and is also rejected.
`wait_adc.sh` is running and installs a renewed file as soon as the owner uploads one. Until then no cdk or kubectl
call works: the three running jobs (`j-5e0ad0dc-7c67-4e74-a399`, `j-7ac7914a-0c58-41b2-a823`,
`j-ee24c98a-4ddb-44b9-89f3`) keep running and publish their results from inside the cluster, but their server
logs are not being collected.

Next, once credentials work: `bash submix.sh 32 16 600 a`, start `gsc_fasttail.sh <id>`. Success = both sides print
the same `layout_fingerprint=` on their `Raiden pipeline ready` lines, requests complete, and the decode step table
(`steptime.py`) is faster than `6 + 2.0 n` ms. Then a 3600 s run at concurrency 32 against
`j-bab30a92-4f0c-4f8e-9f9f` (20,648 / 87.2).

## Entry 22 (2026-12-02 02:40 UTC): credentials back; limiting prefill in-flight requests makes it worse

ADC renewed at 02:27 UTC (the waiter had raced an upload; installed by hand, bucket copy deleted).

**Prefill `max_running_requests=8` (4-token, decode cap 16, 3600 s): rejected.**

| concurrency | job | tok/s per chip | gain vs no limit | p90 interactivity | gain | mean TTFT | requests |
|---|---|---|---|---|---|---|---|
| 48 | `j-ee24c98a-4ddb-44b9-89f3` | 15,755 (20,135 in `j-4be21d97-acd8-4188-907d`) | -21.8% | 87.0 (79.6) | +9.3% | 26.7 s (18.5 s) | 3,437 |
| 64 | `j-7ac7914a-0c58-41b2-a823` | 3,660 (13,151 in `j-be801cbb-1d19-4f66-b69e`) | -72.2% | 157.3 (98.7) | +59.4% | 240.3 s (75.7 s) | 983 |

The prediction for concurrency 64 was 19,000 or more, with under 15,000 as the falsifier: falsified. The decode
ran nearly empty (interactivity up) while requests queued in front of the prefill. So the prefill needs more than
8 requests in flight to keep its batches full, and the concurrency-64 cliff has to be handled on the decode side
(pool size or admission), not by throttling the prefill. Server logs of both runs were lost to the credential
outage (the collector could not read pods), so there is no occupancy table for them.

Also: `j-e7d35150-585a-41a6-bdd6` (concurrency 40, cap 16) mean TTFT 9.8 s, cache read 96.96% of 97.48%.

Mixed-tree probe submitted: `j-9554b5de-dcaf-4b1c-8857` (concurrency 32, 16 running, 600 s, QBLOCK=256).
`j-5e0ad0dc-7c67-4e74-a399` (steady-state prefill profile) is still running.

## Entry 23 (2026-12-02 03:45 UTC): v2 decode megakernel runs in our P/D (mixed trees)

`j-9554b5de-dcaf-4b1c-8857`: write-back prefill (PP8) + submission-tree decode (TP8, megakernel v2, QBLOCK=256),
concurrency 32, 16 running, 4-token verify, 600 s. The pair starts, the Raiden handshake passes with the
fingerprint patch, requests complete.

- Result: 20,833 tok/s per chip, p90 interactivity 139.2 tok/s, mean TTFT 6.4 s, 1.62 req/s, cache read 95.08%
  of 95.86% theoretical. A 600 s run is not comparable with the 3600 s curve (shorter contexts early in the
  trace); the 3600 s reference at this point is `j-bab30a92-4f0c-4f8e-9f9f` (20,648 / 87.2).
- Decode step (half-sampled log, 234 lines):

  | running | lines | step ms (median) | v1 fit `6 + 2.0 n` | gain |
  |---|---|---|---|---|
  | 1 | 48 | 6.4 | 8.0 | 1.25x |
  | 2 | 97 | 7.1 | 10.0 | 1.41x |
  | 3 | 55 | 8.6 | 12.0 | 1.40x |
  | 4 | 34 | 10.2 | 14.0 | 1.37x |

  Fit `6.5 + 1.27 n` ms. Accept length 3.05 to 3.08 (unchanged). The decode never held more than 4 running.
- **Open defect: KV receive failures.** The decode logs `Decode transfer failed ... Raiden receive failed` on ranks
  1 to 7 (rank 0 reports "failed on another attention TP/CP rank") for some requests: 11 rooms in the first 10
  minutes, about 22 in a later 5-minute window. The client reports `records_error_dropped=38` of 1,357 requests.
  Runs on the write-back tree alone had none. The reason is not recorded (a native pipeline read that fails has no
  Python reason; the native layer logs nothing at this verbosity). The prefill only logs the abort notification.
- The collector pattern did not include these lines; `gsc_fasttail.sh` now keeps `transfer failed`,
  `layout_fingerprint` and `RaidenKVManager ... Raiden` lines.

Submitted for the curve (3600 s, 16 running): `j-54fbc7c0-2b0c-4c92-905d` (concurrency 32) and
`j-4c05d489-6ae1-4509-8618` (concurrency 48). References: `j-bab30a92-4f0c-4f8e-9f9f` (20,648 / 87.2) and
`j-4be21d97-acd8-4188-907d` (20,135 / 79.6).

## Entry 24 — v2 decode megakernel in P/D: measured gain on the 3600 s curve (2026-12-02)

Mixed-tree P/D (write-back prefill tree + submission-tree decode with megakernel v2, QBLOCK=256, 4-token verify,
16 running, PP8 prefill + TP8 decode, 8 chips, 3600 s AgentX). References are the pure write-back runs with the v1 decode.

| conc | metric | v1 decode | v2 decode | gain |
|---|---|---|---|---|
| 32 | tok/s per chip | 20,648 (`j-bab30a92-4f0c-4f8e-9f9f`) | 23,635 (`j-54fbc7c0-2b0c-4c92-905d`) | +14.5% |
| 32 | p90 interactivity tok/s | 87.2 | 158.1 | +81.3% |
| 48 | tok/s per chip | 20,135 (`j-4be21d97-acd8-4188-907d`) | 24,864 (`j-4c05d489-6ae1-4509-8618`) | +23.5% |
| 48 | p90 interactivity tok/s | 79.6 | 114.7 | +44.1% |
| 48 | mean TTFT s | 18.5 | 14.9 | -19.5% |

Other: c32 mean TTFT 6.04 s, 4,097 successful requests, cache read 97.31% of 97.82%; c48 4,838 successful, cache read
96.81% of 97.43%. Both points move up and right at once: first landed improvement on the P/D curve. Gap to the aggregated
reference `j-efba50e6-8112-4bd1-8628` (43,552 per chip at 115.5): 1.75x at matched interactivity (c48 point).

Decode step, median ms (half-sampled log), c48 run: n=1 8.1, 2 8.5, 4 10.4, 8 16.4, 12 21.7, 16 26.3; fit `8.5 + 1.18 n`
(v1 `6 + 2.0 n`: 38 ms at 16 -> 1.44x faster at 16). c32 run: n=1 6.7, 4 10.3, 8 17.0, 11 20.4. Accept length 3.05.
The decode is now ~1,850 tok/s at 16 running; prefill is the next limiter (c48 TTFT 14.9 s).

Transfer failures (`Raiden receive failed` on decode ranks 1-7): 40 rooms (c32) and 56 rooms (c48) in the kept log, all
inside the client warmup phase (04:37-04:55), none in the 3600 s timed window. Client warmup errors: 0 and 1. First failure
~123-125 s after warmup start in both. Hypothesis (unproven): the 60 s `SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S` read
deadline expires while the cold decode is busy (megakernel builds, 34/51 cold primers at once). Smoke test
`j-5757ef54-e95f-4178-9f02` (c48, 300 s, deadline 600 s on both sides, collector keeps megakernel-built/deadline lines;
submit script `repro/submix_tmo.sh`) decides it.

`j-5e0ad0dc-7c67-4e74-a399` (steady-state prefill profile) never started: `fetch-weights` init container exit 137 on one
server pod, stuck 6.5 h; deleted. To be resubmitted.

Side analysis (separate agent): aggregated headroom vs VR200 in `../2026-12-02-musespark-agg-headroom/README.md`.

### Entry 24 addendum — smoke test result (2026-12-02)

`j-5757ef54-e95f-4178-9f02` (c48, 16 running, 300 s timed, `SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600` on both pods):
0 failed rooms on decode and 0 on prefill over the whole run, warmup included. Control with the 60 s default, same
config: 56 rooms (`j-4c05d489-6ae1-4509-8618`, kept log; 64 seen live). So the warmup failures are the 60 s chunk read
deadline expiring; raising it removes them. One run per arm. The megakernel builds ran 05:46:26-06:01:46 on the decode,
i.e. the decode is still compiling megakernel variants for ~15 min after the server is up. The 300 s result itself
(13,586 per chip, p90 229.2, TTFT 3.7 s) is a short early-trace window and is not a curve point.
Action: 600 s is now the default in `repro/submix.sh` for all further mixed-tree runs.

## Entry 25 — q4 plan on 24 and 48 rows: step microbench A/B (2026-12-02)

Knob added on `musesub2-pd`: `SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS` (comma list) overrides `_Q4_TUNED_ROWS = (16, 32, 64)`.
Stand-alone v2 step bench (`repro/mkbench_v2.sh`, 8 layers, global layers 1,5, 150K cached tokens, 20 steps,
QBLOCK=256), one run per arm, median step ms:

| case | rows | default `j-8fcb1509-4626-4cb6-b3c1` | q4 on 16,24,32,48,64 `j-de33f0ad-eaf6-44fa-8b36` | gain |
|---|---|---|---|---|
| 6x4 | 24 | 2.752 | 2.673 | 1.030x |
| 12x4 | 48 | 3.926 | 3.653 | 1.075x |
| 8x4 (control, plan unchanged) | 32 | 3.043 | 3.080 | 0.988x |

Both new plans compile and run (48 rows: scoped VMEM limit 62 MiB). The control moves 1.2% between jobs, so the 24-row
gain is at the noise level and the 48-row gain is real but small. Outputs were not compared (numerics unverified).
Expected end to end: under 3% on decode step time, P/D throughput unchanged (prefill-bound); better tested on the
aggregated layout, where 9-12 requests are the common case. Not yet run end to end.

## Entry 26 (2026-12-02 09:45 UTC): v2 decode at concurrency 40; concurrency 64 evicted; prefill profile resubmitted

Concurrency 40, 16 running, 3600 s, chunk deadline 600 s on both pods (`j-50a7f18f-c144-4bde-86be`) against the
v1 decode point `j-e7d35150-585a-41a6-bdd6`:

| metric | v1 decode | v2 decode | gain |
|---|---|---|---|
| tok/s per chip | 20,285 | 25,435 | +25.4% |
| p90 interactivity (tok/s) | 77.7 | 126.0 | +62.1% |
| mean TTFT (s) | 9.8 | 7.15 | -27% |

4,731 requests. `Raiden receive failed` / `transfer failed` lines in the collected server logs: 0 (warmup included),
so the 600 s deadline holds on a second full run. This is the best P/D point so far: it is above the concurrency 48
point (24,864 at 114.7) on both axes. Gap to the aggregated reference (43,552 at 115.5): 1.71x.
Decode step medians: 1 request 6.7 ms, 4: 10.2, 8: 16.5, 12: 21.9, 16: 25.5 (the script's linear fit is broken by
outliers on this log; ignore the printed fit).

Concurrency 64 (`j-d45950f8-179b-4888-be92`) was evicted at 09:13 UTC in the timed window
(`EvictionByEvictionAPI`); the automatic retry failed in the bench container; no result. Resubmitted unchanged as
`j-041e1c17-468c-4726-91db`. `autofin.sh` exits on the first failed job and stops watching the others: run one
`autofin.sh` per job. From the evicted run's sampled decode log (08:40 to 09:12): 3.4 requests running on average,
26 pre-allocated, 23 in transfer. Inferred, not yet a result: concurrency 64 is still starved by the prefill.

Steady-state prefill profile resubmitted on the mixed-tree config: `j-2414c270-1d1f-4953-84fe` (concurrency 48,
3600 s, xprof of 120 chunks opening after 6,000 prefill batches; script `repro/submix_pfprof.sh`). It replaces
`j-5e0ad0dc-7c67-4e74-a399`, which never started. Its throughput number is not a curve point (profiling on).

## Entry 27 (2026-12-02 11:20 UTC): steady-state prefill profile: the PP8 hand-off is a lockstep wave and every rank waits about half the time

Source: `j-2414c270-1d1f-4953-84fe` (concurrency 48, v2 decode; still running when this was written). The xprof opened
at 10:40:29 UTC, 8 minutes into the timed hour (timed phase started 10:32:26), so this is the first capture of warm
serving. Traces: `gs://cloud-devkit/jobs/j-2414c270-1d1f-4953-84fe/outputs/.../sglang-server/xprof/profile-auto-*-EXTEND-TP-0-PP-<r>/`.
Only the even ranks' files hold device planes (about 295 MB each); each holds two devices (`TPU:0`, `TPU:1`) = two
pipeline ranks, so all eight ranks are covered. The device tracer kept the first 3.4 to 4.1 s (8 to 9 batches); host
events cover all 120 batches (34 s). Extracted pickles: `/mnt/disks/scratch/alisachen/pprof2/pp<r>.pkl`.
Scripts: `repro/extract.py`, `repro/rank.py`, `repro/tlk.py`, `repro/hostsum.py`, `repro/step_ops.py`.

Measured (device module line, per batch, ms):

| trace / device | forward avg [min..max] | hand-off avg [min..max] | idle in window |
|---|---|---|---|
| PP-0 / TPU:0 | 227 [137..522] | 150 [5..406] | 149 of 3,392 |
| PP-0 / TPU:1 | 223 [5..542] | 122 [0..350] | 230 of 3,208 |
| PP-2 / TPU:0 | 222 [12..541] | 213 [5..368] | 130 of 3,837 |
| PP-2 / TPU:1 | 214 [14..540] | 224 [5..415] | 122 of 3,842 |
| PP-4 / TPU:0 | 247 [151..539] | 254 [5..404] | 96 of 4,107 |
| PP-4 / TPU:1 | 217 [5..540] | 295 [5..438] | 89 of 4,107 |
| PP-6 / TPU:0 | 229 [69..541] | 204 [5..384] | 134 of 4,029 |

- "Hand-off" is the module `tt_jit_call_custom_kernel_custom_kernel` that follows each forward. Its ops are one
  `collective-permute` (5.0 ms) and a copy (0.3 ms); the rest of its 5 to 438 ms is waiting. The device reads as 93 to
  96% busy on the module line, but 35 to 58% of that is this wait.
- The hand-offs of different ranks end at the same instants (PP-0 trace, both devices: 426, 687, 922, 1508, 2083,
  2642, 3199 ms; PP-4 trace, both devices: 695, 1270, 1829, 2386, 2942, 3500, 4059 ms).
- One batch with a 522 to 543 ms forward is seen moving down the pipeline one rank per tick; while it is in the
  pipeline every rank's tick is about 560 ms although the other batches' forwards are 137 to 210 ms.
- Within a forward only the global attention changes with the batch: `RPAm-...-q256-k768` (2 ops per rank) is 36 ms
  in a 137 ms forward, 54 ms in a 154 ms one and 421 ms in the 522 ms one. MoE (`gmm_v2`) 48 ms, sliding-window
  attention 6 ms and the remaining ops (about 45 ms) do not move.
- Host side: 120 batches in 33.5 s, mean interval 284 ms, median 240 ms. Host intervals are launch times, not device
  ticks; they do not give a per-batch forward time.

Cause, from the code: `sglang_tpu/pp_wave.py` implements the stage hand-off "as a lockstep wave": torch_tpu has no
device send/recv, so one collective-permute is launched by every device of the slice in the same order. A tick ends
when the slowest stage's forward ends. Tick time = max over the 8 batches in the pipeline, not their mean.

Inferred (not measured over the hour):

- In the traced window the mean forward is 214 to 247 ms and the mean tick 424 to 560 ms: the prefill delivers 45 to
  55% of what the same forwards would give with buffered (non-lockstep) hand-offs. Over the 120 host batches the mean
  interval is 284 ms against a forward floor of about 137 ms, so the hour-long loss is somewhere between 1.25x (if
  the mean forward is about 227 ms) and 1.9x. The device tracer's 3.4 s limit is what keeps this from being measured.
- This also explains the null result of entry 17 (`tpu_compile_tokens=[1024,2048,4096]`, no effect): a cheaper short
  batch does not shorten a tick that is set by another batch.
- A slow batch is a high-context one (entry 16: 0.68 ms per 1K tokens of context; 420 ms of global attention is
  about 580K of context on this rank), and it costs 8 ticks of the whole pipeline.

Levers this opens, cheapest first; none run yet:

1. Order batches by cost in the prefill scheduler so that the 8 batches in flight have similar context (the tick
   then approaches the mean). Software only, no kernel change.
2. Pad the wave less: with ordering in place the smaller compile sizes of entry 17 would have an effect.
3. Buffered hand-off between stages (host relay or a per-pair permute) so a stage never waits for a stage that is
   not its neighbour. Needs a transport torch_tpu does not have today.

Addendum to entry 27 (12:05 UTC): `j-2414c270-1d1f-4953-84fe` finished: 24,026 tok/s per chip, p90 interactivity
123.8, mean TTFT 16.4 s, 4,607 requests, 0 transfer failures. Against the unprofiled run of the same config
(`j-4c05d489-6ae1-4509-8618`: 24,864 / 114.7 / 14.9 s) that is -3.4% throughput and +8.0% interactivity; with one
run each this is the size of run-to-run variation plus the capture, not a separate result. Job deleted.
Next: `j-15372f61-825e-4c6b-9035` (same config, `MUSE_PREFILL_BATCH_TRACE`, patch `repro/prefill-tree.batch-trace.patch`)
to get every batch's time and context for the hour.

## Entry 28 (2026-12-02 12:00 UTC): v2 decode at concurrency 64; the overload cliff is still there

`j-041e1c17-468c-4726-91db` (concurrency 64, 16 running, 3600 s) against v1 `j-be801cbb-1d19-4f66-b69e`:

| metric | v1 decode | v2 decode | gain |
|---|---|---|---|
| tok/s per chip | 13,151 | 14,366 | +9.2% |
| p90 interactivity (tok/s) | 98.7 | 146.9 | +48.8% |
| mean TTFT (s) | 75.7 | 70.6 | -6.7% |

2,997 requests, 0 transfer failures. The faster decode does not remove the cliff: throughput at 64 is 56% of the
concurrency 40 point. This agrees with the prefill being the limit and with entry 18's finding that requests in
flight evict each other's device KV on the prefill.

v2-decode P/D curve (cap 16, QBLOCK=256, 3600 s each):

| concurrency | job | tok/s per chip | p90 interactivity | mean TTFT (s) | gain in tok/s vs v1 | gain in interactivity vs v1 |
|---|---|---|---|---|---|---|
| 32 | `j-54fbc7c0-2b0c-4c92-905d` | 23,635 | 158.1 | 6.0 | +14.5% | +81.3% |
| 40 | `j-50a7f18f-c144-4bde-86be` | 25,435 | 126.0 | 7.1 | +25.4% | +62.1% |
| 48 | `j-4c05d489-6ae1-4509-8618` | 24,864 | 114.7 | 14.9 | +23.5% | +44.1% |
| 64 | `j-041e1c17-468c-4726-91db` | 14,366 | 146.9 | 70.6 | +9.2% | +48.8% |

The best operating point is concurrency 40. All four jobs are deleted.

## Entry 29 (2026-12-02 12:25 UTC): first batch trace (warmup only): the lockstep loss is small while batches are homogeneous

`j-15372f61-825e-4c6b-9035` was evicted at 12:00 UTC (`EvictionByEvictionAPI`, the second eviction today), before
its timed phase. Its trace covers 11:44 to 12:02 UTC, 3,316 usable batches, all warmup (cold prompts).
Copy: `/mnt/disks/scratch/alisachen/pprof2/pftrace-15372f61/`. Script: `repro/lockstep.py`.
The trace line is `wall ms, iteration, total_len:extend_len:prefix_len per request` (`extend_len` prints -1 in this
tree; `total_len` is the context after the chunk and is what the fit uses). Three ranks write a file each.

Measured:

- Interval between batches = `143 ms + 0.60 ms per 1K tokens of context` of the batch itself (R2 0.73). Using the
  largest context of the last 8 batches fits worse (R2 0.53). Entry 16 had 145 + 0.68 from a device trace.
- Per 5 minutes: the largest context of the last 8 batches is only 9% to 21% above the batch's own (123K vs 107K,
  278K vs 256K, 294K vs 247K, 394K vs 327K); mean interval 191, 293, 297, 375 ms. In the last bucket the interval
  (375 ms) matches the largest-of-8 prediction (379 ms) and not the own-context one (339 ms).

So in warmup, where consecutive batches are chunks of the same long prompt, the lockstep costs at most about 1.1x.
Entry 27's 1.25x to 1.9x came from a 3.4 s window with one 540 ms batch among 140 to 210 ms ones; whether the timed
hour looks like that window or like warmup is not known. Entry 27's range stands as "not yet measured", and its
upper end should not be quoted. Resubmitted as `j-3723e1fc-cd13-4444-b74c` to get the timed hour.

Mistake to keep: a kill loop built from `pgrep -f <pattern>` matched the shell running it and killed the command
half-way (job deleted, resubmission not done; redone by hand). Kill collectors by pid from `ps`.

Addendum to entry 29 (13:05 UTC): `j-3723e1fc-cd13-4444-b74c` failed at 12:58 UTC before warmup: the bench client
got `429 Too Many Requests` from Hugging Face loading `semianalysisai/cc-traces-weka-062126` (aiperf
`DatasetLoaderError`). External rate limit, not the server. Deleted; third submission `j-c649ee1a-8f33-4fcc-b91a`.
The recipe downloads the dataset on every run; a cached copy would remove this failure mode.

## Entry 30 (2026-12-02 15:13 UTC): third trace run finished but the trace was lost; a replicate of concurrency 48

`j-c649ee1a-8f33-4fcc-b91a` (concurrency 48, 16 running, 3600 s, batch trace on) succeeded:

| run | tok/s per chip | p90 interactivity | mean TTFT | requests |
|---|---|---|---|---|
| `j-4c05d489-6ae1-4509-8618` (no trace) | 24,864 | 114.7 | 14.9 s | |
| `j-c649ee1a-8f33-4fcc-b91a` (trace on) | 24,645 | 113.0 | 15.1 s | 4,778 |
| difference | -0.9% | -1.5% | +1.2% | |

So the trace hook costs nothing measurable and concurrency 48 repeats to about 1%.

The trace itself is missing: the bucket has an empty `pftrace/` directory and no files. The output directory is a
gcsfuse mount, which uploads on fsync or close only; the hook flushed each line but never fsynced, and the server
pod is killed without a close when the bench finishes. The evicted run `j-15372f61-825e-4c6b-9035` kept its files
only because eviction sends SIGTERM and the interpreter closed them. My earlier note that the trace "can be pulled
live" was never checked and was wrong.

Fix: the hook now fsyncs every 60 s (`repro/prefill-tree.batch-trace.patch` updated). Fourth submission
`j-c39b2866-54ff-44fd-8516`. Check during warmup that files appear in the bucket instead of waiting for the end.

## Entry 31 (2026-12-02 15:17 UTC): lockstep loss estimated from the timed hour's requests; context-sweep ordering implemented and submitted

**Estimate without the batch trace.** `profile_export.jsonl` of `j-c649ee1a-8f33-4fcc-b91a` has every timed
request's prompt length and start time (4,780 requests; context mean 149K, p10 27K, p50 99K, p90 289K, max 792K;
uncached tokens mean 3.2K, about 1.4 chunks per request). Taking one batch per request in arrival order and entry
29's cost fit (143 ms + 0.60 ms per 1K context), `repro/reqsim.py` gives:

| order | mean tick | loss vs own cost (232 ms) |
|---|---|---|
| arrival order | 384 ms | 1.65x |
| sorted within 8 | 352 ms | 1.52x |
| sorted within 16 | 308 ms | 1.33x |
| sorted within 32 | 274 ms | 1.18x |
| sorted within 48 | 262 ms | 1.13x |

This is an estimate, not a measurement: it assumes prefill order equals arrival order and ignores multi-chunk
requests. Unlike warmup (entry 29), the timed hour interleaves 48 conversations with very different contexts, so
the max of 8 consecutive contexts is far above the mean. The 384 ms tick also matches the profile window of
entry 27 better than the own-cost model does.

**Lever 1 implemented** (prefill tree, `repro/prefill-tree.ctx-sweep.patch`): with `MUSE_PREFILL_CTX_SWEEP=1` the
waiting queue is reordered after the configured policy (fcfs here) as an elevator sweep over total context
length: continue from the last head in the current direction, turn round at the end; requests waiting more than
`MUSE_PREFILL_CTX_SWEEP_MAX_WAIT_S` (60) go first. A queueing simulation on the same request stream
(`repro/sweeptest.py`, one server, lockstep window 8) says the sweep matters only under load: at 1.0x arrival
rate mean wait 0.8 s vs 0.7 s, at 1.43x 3.3 s vs 1.3 s, at 1.67x 9.6 s vs 2.0 s (p90 32.7 s vs 4.7 s).

Caveat written before the result: the simulated wait at 1.0x (under 1 s) is far below the measured mean TTFT
(15 s), so either prefill is more loaded than the one-batch-per-request model says, or much of the TTFT at
concurrency 48 is not prefill queueing (decode admission at 16 running, KV transfer). If it is the latter, the
sweep will show little at 48 and should show at 64, where TTFT is 70 s.

Hypothesis: mean TTFT drops and tok/s per chip rises at 64 (prefill-bound); smaller or no change at 48.
Falsifier: batch trace under the sweep shows mean tick no lower than fcfs, or TTFT unchanged at 64.

Submitted: `j-f6e132a7-43ce-4bf8-965d` (concurrency 48) and `j-beb835de-ae93-4474-a958` (concurrency 64), both
with the batch trace on; the fcfs trace run `j-c39b2866-54ff-44fd-8516` is running alongside.

Addendum to entry 31 (15:36 UTC): `j-beb835de-ae93-4474-a958` failed at startup, before the model loaded: the
prefill ranks got `tPU initialization failed: GRPC_ERROR ... START_SESSION failed ... Max # of tries(=3)` from
PjRt. Node-side, unrelated to the change. Deleted; resubmitted as `j-67dd68ca-5b91-442c-aa71`.

## Entry 32 (2026-12-02 16:13 UTC): the first sweep crashed the prefill: scheduler order must be identical on every PP rank

`j-f6e132a7-43ce-4bf8-965d` (concurrency 48, sweep on) died in warmup at 16:11:32 UTC:

```
[PP0] context sweep: queue=23 aged=1 dir=up head_ctx=18649
[PP5] Scheduler hit an exception ... unified_radix_cache.py _sync_hicache_ready_counts
AssertionError: write_back duplicate-reclaim victims diverged across PP/TP ranks
```

Cause, mine: each PP rank runs its own scheduler on its own copy of the waiting queue, and the ranks have to form
the same batches. The sweep's starvation guard compared `time.perf_counter()` with each request's queue entry time
(60 s threshold) and broke ties by entry time; both are per-process values, so a request near the threshold was
"aged" on one rank and not on another, the ranks picked different requests, and the write-back cache noticed.
Requests were waiting about 50 s in warmup, right at the threshold.

Rule to keep: anything that reorders the prefill queue under PP may depend only on queue contents and queue
position. No clocks, no per-process timestamps. (The existing `shortest-prefill-first` policy ages by
`perf_counter` too, so it is presumably unsafe under PP for the same reason; not tested.)

Fix: the aging guard is removed (the sweep itself bounds the wait to two passes) and ties break by queue index
(`repro/prefill-tree.ctx-sweep.patch` updated). `j-67dd68ca-5b91-442c-aa71` (concurrency 64, same bug, still
starting) was deleted. Resubmitted: `j-a5c87b79-7fbe-44c4-b48b` (concurrency 48) and `j-57546263-a6ef-4ec7-8232`
(concurrency 64). First thing to check in each: warmup completes with no rank-divergence assertion.

Addendum to entries 30 and 32 (16:17 UTC): the 60 s fsync did not work either. `j-c39b2866-54ff-44fd-8516` had
been in warmup for 17 minutes and the bucket still held only the empty `pftrace/` directory, while the bench
container's files (written open-write-close) were updating normally on the same gcsfuse mount. The hook now
writes to `/dev/shm` and copies the whole file into the output directory every 60 s
(`repro/prefill-tree.batch-trace.patch`). All three running jobs carried the old hook, so they were deleted
(`j-c39b2866-54ff-44fd-8516`, `j-a5c87b79-7fbe-44c4-b48b`, `j-57546263-a6ef-4ec7-8232`) and resubmitted:
`j-69503ee3-6cb6-4268-b1c1` (concurrency 48, fcfs, trace), `j-72a72abb-8795-4352-b853` (concurrency 48, sweep),
`j-c44f9a88-5195-449d-b274` (concurrency 64, sweep). Check for trace files in the bucket a few minutes into warmup.

## Entry 33 (2026-12-02 19:06 UTC): context sweep A/B: no gain; lockstep loss measured at 1.31x; lever 1 dropped

All three runs finished (the session restarted meanwhile, so they were finalized by hand at 19:04 UTC).

| concurrency | run | order | tok/s per chip | p90 interactivity | mean TTFT | tput gain | interactivity gain | TTFT gain |
|---|---|---|---|---|---|---|---|---|
| 48 | `j-4c05d489-6ae1-4509-8618` | fcfs | 24,864 | 114.7 | 14.9 s | | | |
| 48 | `j-c649ee1a-8f33-4fcc-b91a` | fcfs | 24,645 | 113.0 | 15.1 s | | | |
| 48 | `j-69503ee3-6cb6-4268-b1c1` | fcfs | 23,945 | 119.0 | 16.7 s | | | |
| 48 | `j-72a72abb-8795-4352-b853` | sweep | 24,485 | 118.3 | 15.6 s | 0.0% vs fcfs mean 24,485 | +2.3% vs mean 115.6 | 0.0% vs mean 15.6 s |
| 64 | `j-041e1c17-468c-4726-91db` | fcfs | 14,366 | 146.9 | 70.6 s | | | |
| 64 | `j-c44f9a88-5195-449d-b274` | sweep | 13,666 | 130.0 | 74.0 s | -4.9% | -11.5% | -4.8% (worse) |

Three fcfs runs at 48 span 23,945 to 24,864 (3.8%), so run-to-run noise at this point is about 4%; the sweep
sits exactly on their mean. At 64 the sweep is worse on every metric, by about the noise or a little more.

Batch traces, timed hour only (first minute skipped; cost model 143 ms + 0.60 ms per 1K context, window 8):

| run | batches | mean context | mean step between consecutive batches | max-of-8 / own cost | median interval | idle (gaps over 1.5 s) |
|---|---|---|---|---|---|---|
| `j-69503ee3-6cb6-4268-b1c1` (48, fcfs) | 11,823 | 172K | 47K | 1.31 | 246 ms | 234 s |
| `j-72a72abb-8795-4352-b853` (48, sweep) | 11,847 | 168K | 46K | 1.31 | 238 ms | 266 s |
| `j-c44f9a88-5195-449d-b274` (64, sweep) | 12,947 | 179K | 24K | 1.17 | 233 ms | 109 s |

What this says:

1. The lockstep loss in the timed hour is 1.31x by the model, not the 1.65x of entry 31. The request-level
   estimate was too high because a request's chunks run back to back with similar contexts (about 2.5 batches
   per request here, not 1).
2. At 48 the sweep did not change the order at all (same step, same loss): the scheduler's waiting queue almost
   never holds two requests, although mean TTFT is 15 s. So the 15 s is not spent in that queue. Prefill is
   still busy 93% of the hour (234 s idle of 3,540).
3. At 64 the sweep did reorder (step 47K to 24K, model loss 1.17) and prefill ran 9.5% more batches than the
   48 runs, yet throughput and TTFT did not improve. So the collapse at 64 is not set by prefill tick cost.

Hypothesis of entry 31 is falsified at both points. Lever 1 (cost-homogeneous ordering) is dropped, and with it
lever 2 (smaller compile sizes after ordering). `MUSE_PREFILL_CTX_SWEEP` stays in the tree off by default; do not
retry it in another form.

Open question this raises, and the next thing to look at: where do requests wait if not in the prefill
scheduler's waiting queue? Candidates: the prefill bootstrap/handshake queue ahead of the scheduler, the KV
transfer, decode admission at 16 running. The earlier "prefill-bound at 64" reading (entry 28) rested on TTFT
alone and needs a per-stage breakdown before any further prefill work.

## Entry 34 (2026-12-02 19:12 UTC): why concurrency 64 collapses: the prefill recomputes twice the tokens per request

Owner's question. Sources: batch traces of `j-69503ee3-6cb6-4268-b1c1` (48, fcfs) and `j-c44f9a88-5195-449d-b274`
(64, sweep), their `Recompute diag` lines, aiperf cache figures. Scripts `repro/pfwork.py`, `repro/recomp.py`.

| | concurrency 48 | concurrency 64 |
|---|---|---|
| requests in the hour | 4,603 | 2,841 |
| tokens the prefill computed | 28.2M (7,952 tok/s) | 40.8M (11,516 tok/s) |
| computed per request | 6,116 | 14,349 (2.35x) |
| batches per request | 2.57 | 4.56 |
| prompt cache read (aiperf) / theoretical | 96.84% / 97.49% | 94.26% / 97.02% |
| computed vs theoretical minimum | 1.26x | 1.93x |
| requests with no cached prefix at all (isl over 8K) | 204, 21.5M tokens | 260, 38.2M tokens (94% of all prefill work) |
| wait of those requests, mean / p90 | 24 s / 75 s | 64.5 s / 138 s |
| scheduler queue at those requests, mean | 8 | 21 |

The prefill is not slower at 64; it computes more tokens per second than at 48. It finishes fewer requests
because nearly all its work is whole contexts computed from zero (147K tokens each on average), and about half
of that (19.6M tokens) is cache that existed and was lost. Hits come from the host pool only (`#hbm-hit-token`
is 0), which holds 8.06M tokens of full KV. Entry 8f put the working set at 7.2M at concurrency 48; scaled to 64
that is about 9.6M, over the pool. Entry 14 showed a larger pool does nothing at 48 (the set fits); 64 is the
first point where it should not fit, so this is a different regime, not a retry.

Correction to entry 33, point 2: the queue at 48 is not empty (mean 8 at the logged requests). The sweep changed
nothing there because the batch stream is dominated by long runs of 4,096-token chunks of single cold requests
(76% of prefill tokens), which no reordering between requests can interleave.

Test: `j-5ef152e5-0aa6-4ab3-8465`, concurrency 64 with prefill `hicache_size` 90 GB per rank (full pool about
12M tokens). Hypothesis: cache read returns to about 96.5%, computed tokens per request to about 7K, throughput
toward the 48 level. Falsifier: cache read stays near 94%. Risk: host memory, 8 x 90 GB plus about 100 GB of
process memory against the 900 GiB request; 76 GB was already called near the limit in entry 8f.

Dashboard: sheet `alisachen-muse-tpu7x-pd-pp8tp8-agentx-wbpf-mkv2dec-q4-run16-b` (the v2 decode curve) added to
`d-4aaa44ce-fde5-4e63-a01b` at the owner's request (the dash belongs to junyanxu, so `--force`) and to
`d-026c5a6c-5efd-439d-86ef`.

## Entry 35 (2026-12-02 19:20 UTC): how much is there in filling the decode? About +36%, and only the prefill can deliver it

Owner's request: run the decode full, and first analyse whether it would help.

Correction first. Entry 34's hand-off note and my message to the owner said the decode at concurrency 48 was
about half used and could take about twice the requests. That came from the mean number of running requests
(7.4 to 7.9 of 16). In output tokens it is 73% used:

| quantity (concurrency 48, `j-c649ee1a-8f33-4fcc-b91a`) | value |
|---|---|
| output tokens in the hour | 4.91M, 1,364 tok/s (4,778 requests, mean 1,028, p50 418, p90 2,471) |
| decode time per request | 5.9 s mean; 7.9 requests decoding on average |
| decode rate at 16 running (megakernel v2 step table) | 26.4 ms per step, 1,857 tok/s |
| headroom | 1,857 / 1,364 = +36% |

The step gets cheaper per request as the batch fills (2.04 ms per request at 8, 1.65 at 16), so occupancy
overstates the spare capacity.

What a full decode would give, on 8 chips: 1.33 requests per s today; 1.81 at +36%; 24.9K to about 33.8K tok/s
per chip. p90 interactivity should stay near 113 to 116: it is already set by the periods at 16 running
(1,857 / 16 = 116 tok/s per request). Gap to the aggregated reference (43,552 at 115.5) would go from 1.71x to
about 1.29x. A full decode does not close it.

Where the extra requests can come from:

- A second prefill engine (2P1D, 12 chips): 1.81 x 152K / 12 = 22.9K per chip, below today's 24.9K. Not worth a run.
- More from the same prefill. It runs about 3.6 ticks per s and needs 2.57 batches per request at 48, so about
  1.40 requests per s is its ceiling as it batches today (1.30 to 1.33 measured, 93% busy). A tick costs about
  the same with one request or two (242 against 272 ms), and only 41% of batches reach the 4,096-token budget,
  so the ceiling moves only if more requests share a tick or a cold context takes fewer ticks: 204 cold
  requests of about 26 chunks each are roughly 45% of all batches.
- Higher concurrency fills ticks better (deeper queue), which is what concurrency 64 would do if it did not
  lose its cache. So the run that tests "decode full" on the same chips is the cache fix at 64.

Prediction for that run, written before the result: if the cache holds (read rate about 96.5%), between 1.4
(batching unchanged) and 1.8 (decode full) requests per s, 26.6K to 33.8K tok/s per chip, p90 interactivity
105 to 116, TTFT well under 70 s. If throughput stays near 14K with the cache restored, the prefill tick is the
limit and the next lever is requests per tick.

Run: `j-5ef152e5-0aa6-4ab3-8465` (90 GB per rank) was deleted 4 minutes in: entry 11's note puts the cgroup limit
at 804 GiB, and 8 x 90 plus about 100 GB of process memory is over it. Replaced by `j-c0c11280-f7ff-46e6-97bc`
with 80 GB per rank (full pool about 10.7M tokens against an estimated working set of 9.6M; thin margin).

## Entry 36 (2026-12-02 19:35 UTC): prefill roofline: PP8 runs at 3x to 6x above the MXU floor; attention is the first target, not a megakernel

Owner's request: roofline of the prefill, how to raise its per-chip token rate by the 1.75x that parity with
aggregated needs, a megakernel if it helps, iterate on a microbenchmark.

**Geometry** (`test_muse_megakernel_numerics.py`): 62 layers, hidden 8192, 128 query heads and 16 KV heads of 64,
256 experts, top-k 8, expert width 4096 in and 4096 intermediate, window 2048. Multiply-adds counted as 2 FLOPs.

| per token, per layer | FLOPs |
|---|---|
| qkvg projection (8192 x 18,432) | 302M |
| o projection | 134M |
| pooler + unpooler | 134M |
| experts, 8 slots x (4096 x 8192 + 4096 x 4096) | 805M |
| dense total | 1.38G (85.5G over 62 layers) |
| sliding-window attention (QK + PV over 2048) | 67M |
| global attention, per token of context | 32.8K |

**Hardware figures used.** MXU peak per device about 2.36 PFLOP/s at fp8 and half that at bf16. This is derived,
not read from a spec: the megakernel README says the dense matmuls of one 4096-row chunk over 62 layers take about
12 ms on 8 devices at about 64% of the fp8 peak. HBM 3.5 TB/s per device (same README).

**Measured**, one PP rank of `j-2414c270-1d1f-4953-84fe` (7 layers, 2 of them global, 4096-token chunk;
`pp0.pkl`, forwards of 153.9 and 522.3 ms):

| op group | measured | floor at bf16 rate | floor at fp8 rate | measured / floor |
|---|---|---|---|---|
| experts (`gmm_v2`, 14 calls) | 48.5 ms | 19.6 ms | 12.9 ms (HBM: 6.4 GB of fp4 weights per layer) | 2.5x to 3.8x |
| dense matmuls (`fusion`, 69) | 19.4 ms | 13.9 ms | 6.9 ms | 1.4x to 2.8x |
| sliding-window attention (5) | 5.5 ms | 1.2 ms | 0.6 ms | 5x to 9x |
| about 1,250 small ops (gathers, casts, norms, copies) | 26 ms | 0 if fused | 0 | n/a |
| fixed part | about 100 ms | about 35 ms | about 21 ms | 2.9x to 4.8x |
| global attention, per 1K context (2 layers) | 0.60 to 0.68 ms | 0.23 ms | 0.11 ms | 2.6x to 6x |
| global attention at 580K | 421 ms | 132 ms | 66 ms | 3.2x to 6.4x |

KV traffic is not the attention bound: 580K x 2 KB per layer, re-read for each of 16 query tiles, is about 19 GB
or 5 ms per layer.

At the timed hour's mean context of 172K a tick's own cost is about 246 ms: global attention about 135 ms (55%),
experts 48 (20%), dense 19 (8%), small ops 26 (10%), window attention 6. Floor about 74 ms at bf16 rates and about
41 ms at fp8. On top of the own cost the lockstep hand-off adds 1.31x (entry 33): about 300 ms per tick on the wall.

The same numbers as throughput at zero context: 8 devices x 2.36 PFLOP/s / 85.5 GFLOP per token = 220K tok/s at
fp8 (110K at bf16) against the README's 38.3K for a full PP8 pipeline: 17% (35%) of the floor.

**What this says about levers.**

1. Global attention is more than half of the tick and 2.6x to 6x from its floor. The target 1.75x on the whole
   tick needs the attention alone to get about 2.3x faster with nothing else changed, or attention 1.6x together
   with experts 1.5x. Within the physics; all of it kernel work.
2. A megakernel is not the first lever for the PP8 prefill. The decode megakernel won by removing per-step
   overhead and hiding communication for 62 layers of tiny steps. A PP stage has no cross-device traffic to hide,
   and its ops are large (4096 rows); the fusable overhead is the 26 ms of small ops, 10% of the tick. The two
   megakernel prefills that exist (README table: TP8 357 ms and SP+EP 143 ms per chunk at zero context, 0.75 to
   0.81 ms per 1K) are slower than PP8 at every context, because they pay communication PP does not have.
3. Experts: `gmm_v2` at tm 192 is 2.5x to 3.8x off. The README lists a 24% gain from requantizing fp4 weights to
   e4m3 in VMEM, which changes numerics and needs an accuracy check.
4. The lockstep 1.31x stays until stages can hand off without a slice-wide collective.

**Plan.** Kernel microbenchmark for the global attention op alone (one device, 4096 query rows, context swept),
then tile and dtype variants, one job each on the 4-chip microbench recipe. Being built in a forked session;
results in entry 37.

## Entry 37 (2026-12-02 19:33 UTC): microbenchmark of the prefill's global-attention kernel; four tile variants, none faster

`test/manual/tpu/bench_muse_prefill_rpa.py` in the prefill tree (copy in `repro/`): one layer of the batched RPA
op as a PP stage runs it (128 query heads, 16 KV heads, head_dim 64, fp8 SEQ_ALONG_LANE pool, page 256, one
request, 4,096 query rows over a cached context), random data, the prefill role's runtime env read from
`agentic.py`; all 8 devices of one host run the same call at once. Submit with `repro/rpabench.sh <tag> "<env
exports or true>" "<args>"`, collect with `repro/rpawait.sh <job>` (recipe `muse-mk-bench-alisachen`, gsc, about
5 minutes a job, one variant per job). Wall time per call, median over the 8 ranks (spread under 1%):

| job | change | kernel | 30K ctx | 172K ctx | 580K ctx | gain at 580K |
|---|---|---|---|---|---|---|
| `j-c0f7bd7f-0dcb-4765-91f3` | none (`256:32:768:2`) | `RPAm-p256-b1-q256-k768-tr-spq-nm` | 12.8 ms | 60.5 ms | 197.3 ms | baseline |
| `j-b1a13730-7e27-4879-98dc` | q block 128 (`128:32:768:2`) | `...-q128-k768-...` | 13.1 | 63.3 | 207.1 | -4.7% |
| `j-653c3424-a956-48db-bc18` | k block 1536 (`256:32:1536:2`) | `...-q256-k1536-...` | 19.9 | 96.7 | 318.4 | -38.0% |
| `j-f79335da-d09c-4813-9ab4` | q compute chunk 64 (`256:64:768:2`) | same name as baseline | 35.6 | 181.0 | 600.7 | -67.2% |
| `j-cd6e710c-f7c3-45de-8624` | `SGLANG_TPU_RPA_VALU_EXP2_EVERY=2` | same name as baseline | 12.6 | 60.3 | 197.1 | +0.1% |

- The baseline reproduces serving: 197 ms per layer at 580K against 210 ms in the profile of entry 27 (421 ms for
  2 layers, context estimated), same kernel name. The bench includes the layout ops around the kernel and one
  host dispatch; it does not include the q/k/v projections.
- The baseline runs at 336 to 396 TFLOP/s (QK + PV), 17% of the 2.36 PFLOP/s fp8 peak. The slope is 0.335 ms per
  1K of context per layer.
- The serving block config is already the best of the tile shapes tried. The larger k block and the wider q
  compute chunk are much slower (the config comment in `agentic.py` describes the same code-size cliff).
- `VALU_EXP2_EVERY=2` changes nothing; whether the switch is active in this tile was not checked with a trace.
- `transposed.py` states that this tile already quantizes q to fp8 and that the single EUP (the exp unit) binds
  the unshifted streaming tile, so the distance to the MXU floor is not a dtype or tile-size question. A faster
  kernel needs new kernel code; the env switches are exhausted.

All five jobs deleted.

## Entry 39 (cost-equalized chunking) (2026-12-02): simulated only; every chunk-shrinking policy is slower; not run

Idea: size prefill chunks by context so that all batches cost about the same and the lockstep max over 8 approaches
the mean. Forked session, private tree copy `/mnt/disks/scratch/alisachen/sglang-pf-chunk` (left unmodified).

**The mechanism already exists and its authors turned it off.** `sglang_tpu/pp_chunks.py::StepCostModel` profiles
every stage at start-up, and `pp_chunk_scheduler.py::TpuPipelinePrefillAdder` caps each chunk so a step stays within
`target_ms = full_step x (1 + SGLANG_TPU_PP_CHUNK_SLACK)`. All ranks fit one model from all ranks' samples, so it is
rank-deterministic. The P/D prefill role sets `SGLANG_TPU_PP_CHUNK_SLACK=10` with the comment "The PP chunk cost
model shrank long-prefix chunks to 1024 tokens, paying the ~70 ms per-step fixed cost on a quarter of the work;
keep 4096-token chunks" (`agentic.py`). So the only untested variant was an intermediate slack.

**Simulation** (`repro/eqchunk_sim.py`, pure Python): timed hour of `j-69503ee3-6cb6-4268-b1c1` (concurrency 48,
fcfs, 10,895 batches with new tokens). Cost per batch = a0 + a1 x tokens + b x sum(tokens x (context + tokens/2));
tick = max over the last 8 batches; policies only split chunks, keeping the order and co-batching of the trace.
Three cost models, because the split of the fixed part between "per step" and "per token" is the unknown that
decides the answer:

| policy | fitted to the trace (a0 156 ms, 7 ms per 4096 tokens, 0.61 ms per 1K context) | profile split of entry 36 (26 / 74 / 0.60) | config note (70 / 73 / 0.60) |
|---|---|---|---|
| today, 4096 | 2,680 s | 1,824 s | 2,294 s |
| fixed 2048 | +35.0% | +3.3% | +15.0% |
| cost cap, slack 0.5 | +25.5% | +13.0% | +15.8% |
| cost cap, slack 1.0 | +9.2% | +10.3% | +8.2% |
| cost cap, slack 2.0 | +3.5% | +6.9% | +5.3% |
| 2048 above 200K context | +8.8% | +0.4% | +3.6% |
| 2048 above 400K context | +3.3% | +0.1% | +1.3% |
| bound: no lockstep at all | -9.4% | -20.0% | -15.8% |

No policy is faster under any of the three models; the best is a tie with today. Threshold for going on was 8%
less prefill time, so nothing was implemented and no job was submitted.

Why it cannot work here: splitting a chunk adds a tick, every tick pays the per-step part, and the pieces are still
subject to the max. The high-context batches are not isolated spikes among cheap ones; they come in runs (a cold
request is about 26 consecutive chunks of slowly rising context), so the max over 8 is already close to the mean
inside a run and there is little to equalize.

Two side results:

- The trace fit puts almost all of the non-attention cost in the per-step term (156 ms) and almost none in the
  per-token term (7 ms per 4096 tokens). I cannot tell from this trace whether that is real. The role compiles
  buckets of 1024, 2048 and 4096 tokens (`agentic.py`, `tpu_compile_tokens`), so a 1,300-token batch should pad
  to 2048, not 4096, and the profile of entry 36 says experts and dense work (74 ms) scale with rows. The fit is
  loose (mean absolute error 86 ms on a 254 ms median interval; host launch intervals are not device ticks), and
  under lockstep a small batch's tick is usually set by a larger neighbour, which hides its own cost. The
  "merge to 8192" row the script prints (-14% under the fitted model) rests on that doubtful split and on
  extrapolating to a bucket that is not compiled; do not read it as a lever without a per-stage timing by bucket.
- The lockstep loss by this fitted model is 1.10x (2,680 s against 2,429 s without it), lower than the 1.31x of
  entry 33, which used the own-context model 143 + 0.60. The truth depends on the same unknown split.

Assumptions: launch intervals under 1.2 s stand for ticks; cost is additive over the requests of a batch; splitting
does not change which requests share a batch. Falsifiers: a per-stage timing of batches of different token counts at
the same context showing a small per-step term (then the middle column applies and the answer is still "no gain");
or a trace where high-context batches are isolated among low-context ones (then equalizing would pay).

Verdict: **dropped without a run.** Do not retry with another slack value.

Entry 37 addendum (2026-12-02 20:05 UTC): where the time goes inside the global-attention tile, and whether anything can overlap

Owner's request: look for "break the walls" and overlap opportunities in the prefill kernel. Same bench, same
baseline (`j-c0f7bd7f-0dcb-4765-91f3`: 60.5 ms at 172K, 197.3 ms at 580K per layer). New dev switch in the prefill
tree, timing only, wrong numerics by design: `SGLANG_TPU_RPA_ABLATE=qk|exp|pv|pv8` (`repro/prefill-tree.rpa-ablate.patch`;
inert when unset). The kernel name now carries a suffix for each tile switch that is set (`-kc<n>`, `-ve<n>`,
`-sbf`, `-cvt`, `-ab<x>`), so a run shows that the switch reached the program.

| job | probe | 172K | 580K | change at 580K |
|---|---|---|---|---|
| `j-0542dda2-81d5-4beb-91f4` | no QK matmul (scores from a broadcast) | 37.8 | 121.3 | -38.5% |
| `j-301a7b12-2199-4cd0-80d2` | no exponential | 55.8 | 181.1 | -8.2% |
| `j-60f1e6b9-47f5-4659-b68b` | PV with 8 output rows instead of 80 | 55.6 | 180.8 | -8.4% |
| `j-80ae8340-874b-4d3c-8ade` | PV replaced by a column sum | 129.8 | 429.6 | void: the substitute costs more than the matmul |
| `j-e1073407-29a8-43c4-9c4a` | key chunk 128 | 176.1 | 584.5 | +196% (slower) |
| `j-67a670c8-ce00-4e51-8e87` | key chunk 256 | 60.8 | 198.3 | +0.5% |
| `j-7c639686-1908-46c6-9423` | key chunk 384 | 169.3 | 562.1 | +185% (slower) |
| `j-db868a61-9b85-4e32-9a43` | V^T per key chunk (suffix `-cvt` present) | 60.4 | 197.2 | 0.0% |
| `j-98b66da6-4edb-432f-84dc` | `VALU_EXP2_EVERY=2` | 60.4 | 197.1 | void, see below |
| `j-e62189ba-2d06-4290-bf4e`, `j-dff6e9c6-c837-4620-9443` | bf16 score pops, alone and with key chunk 256 | - | - | does not compile |
| `j-7f0abc1c-64c8-4923-92f5` | attention call plus a bf16 matmul loop from a second thread, same device | 60 and 59 alone, 120 together | | no overlap |

- Of 197 ms at 580K: the QK step (matmul, f32 pop of every score, cast to bf16) is 76 ms (38%); the exponential
  16 ms (8%); the 72 PV output rows that `pv8` removes 17 ms (8%). About 88 ms (45%) is left with all three
  reduced: feeding the [768 keys x 256 lanes] probability block into the PV matmul, KV DMA, the loop. Not split
  further.
- The exponential is not the bound, against the comment in `transposed.py`. With the main session's
  `VALU_EXP2_EVERY=1` run (`j-b858bc12-6191-47c0-b75d`, 5.3x slower) the picture is: the vector unit is the
  tight one, and the kernel's cost is moving 3.0e11 scores per layer out of the matmul unit and back in, twice
  per score, not the multiply (QK alone runs at about 22% of the fp8 peak).
- `VALU_EXP2_EVERY=2` is void, not a null (main session's catch): at a 768-key block the tile has one key chunk,
  so `(c0 // kc) % 2 == 1` never fires. The suffix shows the setting, not that any chunk took the path.
- Key chunks: 256 equals the default, 128 and 384 are about 3x slower. No gain from chunking.
- bf16 pops (`SGLANG_TPU_RPA_S_BF16=1`) fail in Mosaic: `'tpu.matmul' op Expected matmul acc to be 32-bit`
  (`transposed.py` q_chunk, the QK `dot_general`). With this toolchain the score pop has to be 32-bit, so the one
  switch that would halve the pop volume is not available.
- Two programs on one device run one after the other (wall 118.7 to 122.1 ms on the 8 ranks against 60 + 59).
  Overlapping the attention of one chunk with the MoE of another cannot be done by launching two ops; it needs
  one fused kernel, and its gain depends on the attention leaving the matmul unit idle, which the QK ablation
  suggests (QK is 38% of the time at 22% of peak) but does not prove.

Conclusion for the attention kernel: the existing switches are exhausted and none helps. What is left needs new
kernel code: (1) a 16-bit pop path if the compiler allows one (up to the cast and half the pop of the 38%);
(2) splitting the remaining 45%, which is the largest unexplained share; (3) a fused attention + MoE kernel
across two chunks. None was built. All jobs deleted.

## Entry 40 (small ops and window attention) (2026-12-02 20:00 UTC): nothing large outside the two big kernels

Forked session; scope: everything in a PP8 prefill tick that is not global attention or the expert gmm. Tree copy
`/mnt/disks/scratch/alisachen/sglang-pf-ops` (only the bench script changed there). Source for the attribution:
`pp0.pkl`, `/device:TPU:0`, the 153.9 ms forward at 231.0 to 384.9 ms (7 layers: 2 global, 5 window; first layer is
the stage's boundary layer). Scripts `repro/pf_ops_attr.py`, `repro/pf_ops_seg.py`.

**Attribution** (ms per tick; the sync op line has no gaps, sum = union = 153.7 ms). Kernels: global attention
54.0, expert gmm 48.5, window attention 5.5. The other 44.1 ms:

| op family | n | ms | what it is (source) | avoidable? |
|---|---|---|---|---|
| `fusion`, the 34 ops over 0.1 ms | 34 | 18.8 | the dense matmuls: qkv 0.84, gate 0.71, o 0.69, pooler 0.35 per layer (`muse_spark.py` `MuseSparkAttention.forward`, `MuseSparkMoE.forward`) | no: bf16 x bf16 at about 74% of the bf16 MXU peak (2.34 TFLOP per layer in about 2.7 ms). Only fp8 activations would help (up to about 9 ms), which is new kernel work and a numerics change; the fp8 linear in the tree is for 64 rows or fewer |
| `sc_ragged_gather_v2` | 14 | 4.6 | 2 per layer: rows into expert order before the gmm (0.35) and back to [token, slot] after it (0.30) (`fused_moe_op.py` 737, 1009) | partly: see below |
| `multiply_reduce_fusion` | 27 | 4.5 | unpooler matmul (about 0.37) and the weighted sum over the 8 slots (`_combine_slots`) | partly |
| `convert_reduce_fusion` | 14 | 2.5 | f32 sum of squares over [4096, 8, 4096] for the per-slot post-expert norm | partly |
| `copy` | 107 | 2.9 | 13 copies of 0.17 ms once per forward in the stage's first layer (2.2 ms), the rest tiny | not examined further; one stage only |
| sparse-core data-format calls | 45 | 2.1 | 3 x 0.095 ms per layer just before the attention kernel: q, k, v into the kernel's layout | would need the kernel to take the model's layout |
| `subtract_convert`, `reshape`, `pad_maximum`, `pad` | 46 | 3.3 | window layers only (5 of 7): rotary embedding and input padding for the window kernel | no (global layers are NoPE and do not pay it) |
| `multiply_convert`, `convert_multiply`, `rsqrt`, `bitcast_reduce`, `select_reduce`, `broadcast_add` | 80 | 3.4 | the five RMS norms, the two gated residuals, the sigmoid gate | only by fusing (megakernel) |
| `topk`, `sort`, router | 28 | 0.7 | routing | no |
| `gather_fusion`, `cat`, `add`, schedule | 9 | 1.2 | stage entry and exit | no |

About 1,100 of the 1,335 ops are under 0.03 ms and sum to about 2.3 ms; the count is not the cost.

The 92 ms of async `sparse-core-data-format-call` is not extra work: the spans are 2 x 27.3 ms, 7 x 2.4 ms and
5 x 1.5 ms, each coinciding with a global attention call, an expert call and a window attention call. They are the
async wrapper spans of those kernels. The 48 ms of `async-copy` (277 spans) overlaps the sync ops; `copy-done`
waits sum to 0.05 ms. Nothing on the sync line waits for either.

**Avoidable, estimated, none implemented.**

1. Per-slot norm and combine (about 1.2 ms per layer, 8.3 ms per tick): in PP the experts run through plain
   `fused_moe_call(no_combine=True)` (the fused-RS path with the in-kernel norm needs a TP world over 1), so the
   output is unsorted to [4096, 8, 4096], normed in f32 and summed in PyTorch. Folding the norm scale into the
   slot weight (`w' = w * rsqrt(mean((x * gain)^2) + eps)`, then one `dense_gather_reduce` and one multiply by the
   gain) would save roughly 0.5 ms per layer, about 3.8 ms per tick (1.5%). Touches the jax op, its torch bridge
   and the model; rounding differs slightly.
2. The dispatch gather (2.5 ms per tick) would go with a gmm that gathers in-kernel; that is the MoE fork's topic.
3. The q/k/v format calls (2.0 ms per tick).

Upper bound for all of it about 8 to 10 ms of a 246 ms tick (3% to 4%), in three separate code changes, each
below the 4% run-to-run noise of a serving run. A one-stage bench (7 real layers with KV pools, ForwardBatch and
the PP runner, no server) would be needed to measure them; that is more than a few hours of work and was not
started. The megakernel bench does not cover this path.

**Window attention** (`repro/prefill-ops.bench-window.patch` adds `--window` and several `--rows` to
`bench_muse_prefill_rpa.py`; helpers `repro/opsbench.sh`, `repro/opswait.sh`). One layer, window 2048, 8 ranks at
once. Wall time of a call has about 3 ms of fixed dispatch, so the figure is the slope between 4,096 and 32,768
query rows, in ms per 4,096 rows (kernel plus its q/k/v layout ops):

| job | `SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS` | 4,096 rows | 32,768 rows | ms per 4,096 rows | gain |
|---|---|---|---|---|---|
| `j-6cbbb499-d05f-4d3e-ac0a` | `128:512` (serving) | 4.70 | 16.61 | 1.70 | baseline |
| `j-48880079-57aa-451c-a641` | `128:256` | 4.71 | 17.07 | 1.77 | -3.7% |
| `j-5e59cb92-0190-4a91-b11c` | `128:1024` | 4.81 | 17.55 | 1.82 | -6.5% |
| `j-420fce7a-c5f0-412a-81f4` | `256:512` | 5.21 | 20.94 | 2.25 | -24.3% |
| `j-504cfabe-daf5-4819-8a5a` | `512:512` (the aggregated profile's value) | does not compile: 95.9M of 63.9M VMEM | | | |

The baseline compiles the serving kernel (`RPAm-p256-b1-q128-k512-sw2048-tr-spq-nm`); 1.70 ms against 1.11 ms of
kernel plus about 0.4 ms of layout ops in the serving profile. The serving shape is the best of those tried. The
window kernel is 5x to 9x from its MXU floor but is 5.5 ms of the tick; no block shape recovers any of it.
All five jobs deleted.

**Conclusion.** Outside global attention and the expert gmm there is no lever worth a serving run: dense matmuls
are at their bf16 floor, window attention is at its best block shape, and the avoidable small ops add up to 3% to
4% of the tick. The 26 ms "small ops" figure of entry 36 is mostly work that has to happen (norms, rotary
embedding, routing, gathers); a fused stage kernel would remove the format calls and the separate passes, not the
work.

## Entry 38 (MoE kernel) (2026-12-02 20:10 UTC): microbenchmark of the prefill's expert `gmm_v2`; no kernel variant is faster; cost is per expert tile, not per row

Forked session, private tree copy `/mnt/disks/scratch/alisachen/sglang-pf-moe` (the serving tree is untouched).

**What the stage runs** (read from `fused_moe_op.py`, `fp4_moe.py`, `tuned_block_sizes.py`): stock Pallas
`gmm_v2`, ep 1, all 256 NVFP4 experts on the device, group-16 block scales stored as int32 bf16 pairs, bf16
activations (W4A16: the fp4 weights are cast to bf16 and multiplied by their scales in VMEM for every gm tile,
then one bf16 matmul). 4096 tokens x top-8 = 32,768 expert-sorted rows; gmm1 = [32768, 4096] x w13 with the
gated SiLU fused, gmm2 = [32768, 4096] x w2. Tiles pinned by `GMM_V2_TUNED_BLOCK_SIZES` to (192, 4096, 2048).

**Bench**: `test/manual/tpu/bench_muse_prefill_gmm.py` (copy in `repro/`), one gmm_v2 call per op, random
weights at real shapes, tiles from the serving lookup, all 8 devices of one host at once, about 5 minutes a job.
Rows per expert: `uniform` (128 each) or top-8 of a lognormal expert popularity (`skew0.5`, `skew1.0`).
Submit and collect (both in `repro/`):
`bash gmmbench.sh <tag> "<env exports or true>" "--tokens 4096 --routing uniform skew0.5 skew1.0 --steps 12"`,
then `bash gmmwait.sh <job-id>` (prints the table, deletes the job).

**Baseline reproduces serving.** `j-93db358c-973c-4a3b-9539`: same kernel names
(`gmm_v2-g_256-m_32768-k_4096-act_silu-n_4096-tm_192-tk_4096-tn_2048` and `...-act_None-...`); gmm1 3.78 / 4.38 /
4.89 ms and gmm2 2.03 / 2.34 / 2.62 ms at uniform / skew0.5 / skew1.0, against 4.7 and 2.5 ms in the serving
profile. Serving sits between skew0.5 and skew1.0. Spread over the 8 ranks 1% to 3%.

**Variants** (ms, median of 8 ranks, skew0.5; gain = baseline / variant - 1, negative is slower):

| job | change | gmm1 | gain | gmm2 | gain | numerics |
|---|---|---|---|---|---|---|
| `j-93db358c-973c-4a3b-9539` | none (192, 4096, 2048) | 4.379 | | 2.343 | | |
| `j-d56e33b5-bf31-409a-a4ff` | tile_m 256 | 5.178 | -15.4% | 2.736 | -14.4% | same |
| `j-c7ccfda2-058f-4301-9513` | tile_m 128 | 6.803 | -35.6% | 3.447 | -32.0% | same |
| `j-6fca526b-f92d-407c-940b` | tile_n 1024 | 4.756 | -7.9% | 2.678 | -12.5% | same |
| `j-18990aed-b99a-472b-9647` | fp4 widened through e4m3 before bf16 (`SGLANG_TPU_GMM_FP4_VIA_FP8=1`) | 4.781 | -8.4% | 2.441 | -4.0% | same (bit-identical cast) |
| `j-bd989ae8-c9fe-4974-9eb4` | f32 rank-4 block scales instead of bf16 pairs | 4.294 | +2.0% | 2.319 | +1.0% | scales no longer rounded to bf16; needs a check; +1.6 GB HBM per layer |
| `j-41d56918-caa9-4d3c-aee4` | matmul on 96 or 144 rows when the tile holds no more (`SGLANG_TPU_GMM_ROW_ADAPT=96,144`) | 4.749 | -7.8% | 2.502 | -6.4% | same |

`j-f3de1f19-e4cd-4e82-92aa` was the first attempt at the last row: it did not compile (116.8M of 63.9M VMEM,
because the dequantized weight tile crossed a `cond` and was spilled); fixed by dequantizing inside each branch.
The uniform and skew1.0 columns move the same way in every job. The serving tile choice is the best of all tried;
the only positive number (f32 scales, 1% to 2%) is inside the rank spread and costs memory.

**Chunk-size scan** (`j-10c1ad50-0185-4c14-82d6`, serving tiles, ms gmm1 / gmm2):

| tokens | uniform | skew0.5 |
|---|---|---|
| 2048 | 3.770 / 2.023 | 3.801 / 2.029 |
| 4096 | 3.777 / 2.031 | 4.379 / 2.343 |
| 8192 | 7.482 / 3.987 | 6.976 / 3.721 |

**Reading.**

1. The cost is per gm tile (one expert's rows, at most tile_m), not per row: 2048 tokens cost the same as 4096
   (64 against 128 rows per expert, one tile each), and uniform 8192 costs exactly twice because 256 rows per
   expert split into two tiles of 192. About 14.8 us per gmm1 tile and 7.9 us per gmm2 tile. What a tile pays for
   is the weight side: 33.5M (gmm1) or 16.8M (gmm2) fp4 elements cast, scaled and streamed, whatever the rows.
2. It is not bound by MXU rows: giving the MXU fewer rows (tile_m 128, or the row-adaptive switch) is slower,
   not faster. At tile_m 192 the matmul runs at 0.87 PFLOP/s on the padded tile, 0.58 on the valid rows.
   Weight traffic is 1.4 TB/s against 3.5. That leaves the vector unit's dequant, as the tile table's own
   comment says ("W4A16 is VPU-bound on the per-gm-tile dequant"); not confirmed with a trace here.
3. So no switch in this kernel helps, and the two kernel changes written for this entry are both slower.
   Entry 36's ratio stands: 6.7 ms per layer at skew0.5 against 1.84 ms (HBM) to 2.8 ms (bf16 MXU).
4. The one measured way to pay less per token is fewer tiles per token: at 8192 tokens per chunk the same kernel
   costs 10.70 ms for 8192 tokens against 13.44 ms for two 4096 chunks (skew0.5), 20% less per token, with no
   code change. Whether a tick can carry 8192 tokens is a scheduling question (chunk size, compile sizes,
   lockstep), not a kernel one; tile_m 256 or 384 at 8192 tokens was not run.

**Effect on the tick.** MoE is 48.5 ms of a 246 ms tick. Kernel knobs: nothing (best case +0.7 ms from f32
scales). An 8192-token chunk would cut the MoE share by about 20% per token, about 10 ms per 4096 tokens, 4% of
the tick, before counting what a double chunk does to the attention and to the lockstep.

**Tree changes** (private copy only): `repro/prefill-tree.gmm-bench.patch` adds the bench file and touches
nothing else. `repro/prefill-tree.gmm-experiments.patch` holds the two dev switches in `gmm_v2.py`; both are
slower, and the patch also moves the weight load into a helper on the default path, which was not re-run with
the switches off. Do not apply it to the serving tree. All nine jobs are deleted.

## Entry 41 (2026-12-02 20:25 UTC): four parallel lines on the PP prefill: nothing from configuration; one follow-up run on chunk size

Summary of entries 37 to 40 (forked sessions, one private tree copy each; the copies are deleted, patches and
scripts are in `repro/`):

| line | share of a 246 ms tick | outcome |
|---|---|---|
| global attention kernel (37) | 135 ms | serving tiles are the best tried; exp is 8% and QK 38%; the vector unit is saturated; 16-bit score pops do not compile; no op-level overlap on the device. New kernel code only |
| expert gmm (38) | 48.5 ms | serving tiles are the best tried; cost is per expert tile, not per row |
| cost-equalized chunking (39) | lockstep, 9% to 20% bound | simulated, slower under every cost split; dropped without a run |
| small ops and window attention (40) | 51 ms | 8 to 10 ms avoidable (3 to 4%); dense matmuls already at 74% of bf16 peak |

Corrections to entry 36: the global attention already runs fp8 q against fp8 K, so its floor is the fp8 one (it
is at about 17% of it); the dense matmuls are at 74% of the bf16 peak, not 1.4x to 2.8x away in any way a
switch can recover; the lockstep bound is 9% to 20% of prefill time by simulation, not 24%.

One measurement points at a configuration change. Entry 38: one 8192-token gmm chunk costs 10.70 ms against
13.44 ms for two of 4096, 20% less per token, because the cost is per expert tile. The per-call small ops
(about 26 ms per stage) would also be paid once instead of twice. Entry 39's simulation of 8192 chunks was
inconclusive (-14% to +5%) because it extrapolated to a size nobody had measured. Cold requests are 76% of prefill
tokens and run as about 26 consecutive 4096 chunks, so they are where a larger chunk would act.

Run: `j-dfacb535-0e51-4248-bbc6`, concurrency 48, prefill `chunked_prefill_size` 8192, `max_prefill_tokens` 8192,
`tpu_compile_tokens` [2048, 4096, 8192]. Hypothesis: fewer, larger ticks for cold requests; prefill tokens per s up
by 10% or more; throughput up if the decode can take it (entry 35: +36% headroom). Falsifiers: the batch trace
shows the same tokens per s; or small cached batches now wait behind 8192-token ticks and TTFT rises. Risks: an
8192-row chunk has never been compiled for this prefill (VMEM, the attention q blocks, the KV transfer chunk);
a start-up failure is a result too.

## Entry 42 (2026-12-03 01:20 UTC): 8192-token prefill chunks at concurrency 48: slower, dropped

Collected late: the VM's credentials expired at about 22:30 UTC and were restored at 01:00 UTC.

`j-dfacb535-0e51-4248-bbc6` (entry 41's run) against the three fcfs runs at concurrency 48
(`j-4c05d489-6ae1-4509-8618`, `j-c649ee1a-8f33-4fcc-b91a`, `j-69503ee3-6cb6-4268-b1c1`). Prefill figures are
sums over the `Prefill batch` lines of rank 0 in the timed hour, the same method for every run.

| metric | 4096 chunks (mean of 3, range) | 8192 chunks | gain |
|---|---|---|---|
| tok/s per chip | 24,485 (23,945 to 24,864) | 22,406 | -8.5% |
| p90 interactivity (tok/s) | 115.6 (113.0 to 119.0) | 151.3 | +31% |
| requests completed | 4,740 (4,603 to 4,838) | 4,311 | -9.0% |
| TTFT mean | 15.6 s | 21.0 s | +35% (worse) |
| TTFT p50 | 10.3 s | 16.5 s | +60% (worse) |
| TTFT p90 | 31.5 s | 34.1 s | +8% (worse) |
| prefill batches in the hour | 10,585 | 6,627 | -37% |
| tokens the prefill computed | 35.8M (33.0M to 37.3M) | 38.2M | +7%, inside the run-to-run range |
| prompt cache read (aiperf) | 96.8% | 96.76% | 0 |

Verdict: refuted by both falsifiers of entry 41. Prefill tokens per second did not rise by 10% (+7%, within the
spread of the three baselines), and TTFT rose at every percentile, most at the median: requests with a small
uncached tail now wait behind ticks twice as long. The point (22,406 at 151.3) is under the existing curve
(concurrency 32 gives 23,635 at 158.1). The higher interactivity is the decode running emptier, not a gain.
The 20% per-token saving of the expert kernel at 8192 rows (entry 38) is real in the microbench but is at most
4% of a tick and does not survive the queueing cost. 8192-token chunks are dropped, and with them the planned
microbench of expert tile_m 256 / 384 at 8192 rows.

Correction: the "p90 TTFT" column in `PREFILL_PD_OPTIMIZATION.md` section 2.1 and the TTFT figures quoted in
`HANDOFF.md` were mean TTFT (the collect script prints the mean). Both files are fixed.

## Entry 43 (2026-12-03 01:25 UTC): concurrency 64 with an 80 GB host pool: +38%, still under the concurrency-48 point

`j-c0c11280-f7ff-46e6-97bc` (prefill `hicache_size` 80 GB per rank, full pool 10.74M tokens) against
`j-041e1c17-468c-4726-91db` (60 GB, 8.06M tokens), both concurrency 64.

| metric | 60 GB | 80 GB | gain |
|---|---|---|---|
| tok/s per chip | 14,366 | 19,839 | +38% |
| p90 interactivity (tok/s) | 146.9 | 105.6 | -28% |
| requests completed | 2,997 | 4,196 | +40% |
| TTFT mean / p50 / p90 | 70.6 / 53.9 / 146.9 s | 43.2 / 31.3 / 95.5 s | -39% / -42% / -35% (better) |
| tokens the prefill computed | 45.1M | 36.9M | -18% |
| tokens served from the host pool | 276M | 424M | +54% |
| computed share of prefill input (server log) | 12.7% | 7.3% | |
| prompt cache read (aiperf) | 94.09% | 93.01% | -1.1 points |
| requests computed from zero, over 8K tokens | 260, 38.2M tokens (entry 34, sweep run) | 236, 25.6M tokens | |

- Entry 34's hypothesis holds in part: the pool was overflowing, and a larger one returns 148M tokens of hits and
  40% more requests.
- My prediction (26.6K to 33.8K tok/s per chip) is refuted. It assumed that with the cache back the prefill
  would have spare capacity. It has none: the prefill computes 33M to 38M tokens in the hour in every run at
  48 and 64 (about 10K tok/s), whatever the configuration. At 64 each request still costs it 8.8K computed tokens
  against 7.5K at 48 (computed share 7.3% against 6.0%), so fewer requests finish.
- The 80 GB point (19,839 at 105.6) is below the concurrency-48 points (24,485 at 115.6) on both axes, so it adds
  nothing to the curve. 80 GB is the right pool for any run above 48, but it is not a lever.
- Not explained: the aiperf cache read falls by 1.1 points while the server log shows more hits. The two count
  different sets of requests (aiperf only completed ones); I did not reconcile them.

What both runs say together: the prefill delivers a fixed 10K computed tokens per second. The curve moves only
if a tick gets shorter. Nothing in configuration is left; the next step is the attribution of the global
attention time (`PREFILL_PD_OPTIMIZATION.md` 4.2).

## Entry 44 (2026-12-03 02:32 UTC): global attention, where the unattributed 45% is: a quarter of the kernel is its empty loop

Three new timing-only switches in `transposed.py` (`SGLANG_TPU_RPA_ABLATE` now takes a list; `empty` skips the
whole compute block, `acc` writes the block result without reading the accumulator). Same bench and blocks as
entry 37 (`256:32:768:2`), median of 8 ranks, ms per call. gsc had 1,680 free chips at submission.

| job | variant | 30K ctx | 172K ctx | 580K ctx | share of baseline at 172K |
|---|---|---|---|---|---|
| `j-918e1d7f-2f01-4543-84ab` | baseline | 12.66 | 60.42 | 197.12 | 100% |
| `j-9071fbbc-d9b2-480b-a8bb` | `empty`: no compute at all (K/V pipeline, grid loop, store only) | 3.63 | 15.38 | 48.81 | 25% |
| `j-c82695e1-8ded-49ad-ad0d` | `qk,exp,pv` all dropped (mask, sum and accumulator stay) | 4.79 | 20.27 | 63.82 | 34% |
| `j-6c5cb71c-43f5-4aa1-b3dc` | `acc`: accumulator written, not read | 12.77 | 60.32 | 196.71 | 100% (gain 0.2%) |

- The baseline reproduces entry 37 to 0.2% (60.42 against 60.5 ms).
- 25% of the kernel is spent with no arithmetic in it. At 172K context the call makes 224 key tiles x 16 query
  blocks = 3,584 grid steps, so an empty step costs 4.3 us. K and V of the whole context are re-streamed once per
  query block: 16 x 352 MB = 5.6 GB, 1.6 ms at 3.5 TB/s, so this is per-step overhead, not HBM bandwidth.
- The three matmul/exp stages together are 66% (40.2 ms); one at a time they were 38% + 8% + 8% = 54% (entry 37),
  so they overlap by 12 points when run together. The mask, the column sum and the accumulator are the other 8%.
- The accumulator read is free. The hypothesis "the accumulator spills on every key chunk" is refuted: with one
  key chunk per tile (kc = bkv = 768) it is read once per query chunk, and removing the read changes nothing.
- Revised split of the 60.4 ms: grid-step overhead 15.4 ms (25%), QK about 23 ms (38%), exp + PV + overlap about
  17 ms (28%), mask and bookkeeping 5 ms (8%).

What this changes in the plan (`PREFILL_PD_OPTIMIZATION.md` 4.2): the 80% attribution gate is met. Two targets:
(a) fewer grid steps: a query block of 512 or 1024 halves or quarters the 15.4 ms, but entry 37 showed that
larger blocks fall off a code-size cliff when unrolled, so it needs the rolled q-chunk loop
(`SGLANG_TPU_RPA_QCHUNK_LOOP`) at the larger block, which was not tried; bound 7.7 to 11.5 ms of 60.4 (13% to
19% of the attention, 7% to 10% of a tick). (b) the QK stage, the largest single part. The accumulator rewrite is
dropped.

All four jobs deleted.

## Entry 45 (2026-12-03 02:33 UTC): multi-host aggregated serving: no serving point exists; first TP16 kernel timings are slower per chip

Owner's questions. Sources: every sheet of dash `d-4aaa44ce-fde5-4e63-a01b` (one job per recipe read for its
chip count), `cdk job list -a` for the last 12 h, the Anvil results bucket (last 1,500 sweeps).

- Every TPU aggregated AgentX point on the dash is 4 chips, one host (`2x2x1`): the junyanxu sheets, the wjess
  EP sheets, `devjain-tp-best`. The best one, `j-efba50e6-8112-4bd1-8628` (43,552 tok/s per chip at 115.5), has
  `gke-tpu-topology: 2x2x1` in its recipe.
- TPU points on more than one host are all P/D: `wjess-agentx-muse-pd-pp16*` (12 and 16 chips, PP16 prefill over
  two hosts), the `t21-publish-level` sheets (8 and 12 chips), ours (8 chips).
- GPU has multi-node aggregated points on the dash (`...-mn-nooffload-...-tp8ep8-...-8gpus` on GB300, the
  8-GPU VR200 curve).
- Anvil, sweeps of another user, megakernel on two hosts (`tpu7x:2x2x2`), device time:

| case | TP8, one host | TP16, two hosts | speed-up with 2x the chips | per chip |
|---|---|---|---|---|
| megakernel prefill, 8192 tokens, context 8K (`t21_muse_mk_prefill_tp8ctl_sgl_s1` / `..._tp16_sgl_s1`) | 317.9 ms | 300.5 ms | 1.06x | 0.53x |
| same, context 131K | 469.8 ms | 377.7 ms | 1.24x | 0.62x |
| decode megakernel, 1 request x 4 tokens, context 16K (`t21_decode_par_AX_tp8` / `..._tp16`) | 4.20 ms | 6.02 ms | 0.70x | 0.35x |
| same, context 131K | 4.41 ms | 6.21 ms | 0.71x | 0.36x |

  I did not read these recipes' sources, so what model slice a case covers is not verified; the ratios compare
  like with like by name and bucket. Until 2026-12-02 18:01 UTC the two-host cases failed with "no runner serves
  2x2x2 ... the runner serves one host today"; they first ran on 2026-12-03 01:50 UTC. The EP16 variants still
  fail at compile (`o proj tiles 512 / 64 do not fit H 8192 Ts 512`, a `TypeError`).
- Reading: a two-host TP16 engine gives 0.35x to 0.62x the per-chip speed of a one-host TP8 engine. Throughput
  per chip is the metric, so two independent one-host engines beat one two-host engine unless one host's HBM
  cannot hold the weights plus the KV of the running requests.

## Entry 46 (2026-12-03 02:43 UTC): a larger attention query block does not compile: VMEM

Prediction of entry 44 (a): query block 512 halves the 15.4 ms of empty grid steps, total about 52.7 ms at 172K;
refuted if not below 58 ms. Five jobs, `SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS` 512:32:768:2 and 1024:32:768:2,
with and without `SGLANG_TPU_RPA_QCHUNK_LOOP=4`, and 512 with the `empty` switch.

| job | blocks | result |
|---|---|---|
| `j-05873ba4-fb88-4e35-959e` | 512:32:768:2 | compile error: VMEM 98.42M of 63.94M |
| `j-5efb35cb-da00-4bf7-a330` | 512:32:768:2, rolled loop 4 | same, 98.42M |
| `j-b94f0b0a-0afb-4ee2-9a25` | 512:32:768:2, `empty` | same, 92.92M |
| `j-3bdab680-f683-451e-94ff` | 1024:32:768:2 | same, 186.42M |
| `j-a39e8a29-2d96-4f39-870e` | 1024:32:768:2, rolled loop 4 | same, 186.42M |

No timing: none compiled. VMEM grows by 88M per 512 query rows (about 10M fixed), so the serving block of 256
uses about 54M of the 64M and nothing larger fits. The `empty` variant needs almost as much (92.9M), so the
memory is the kernel's buffers (q, accumulator, output for the whole query block across 16 KV heads), not the
compute. The rolled loop does not change it. Fewer grid steps by a larger query block is closed unless the
per-query-row VMEM is cut by about half first (for example an accumulator per KV head instead of all 16 at
once); that is new kernel structure, not a switch. All five jobs deleted.

## Entry 47 (2026-12-03 02:52 UTC): megakernel prefill in P/D reopened with the SP + TP program; one serving run submitted

Reopened with the owner's approval (asked, because it was on the dropped list).

Why the earlier verdict does not cover this. The dropped test (entries of 2026-12-01, `j-261db35b-f3ff-4bc7-bf8c`,
10,000 to 11,400 new tokens/s) ran the submission tree at `341a163eaf`, whose megakernel prefill is the TP
program (357 ms per 4096-token chunk at zero context). The SP + TP program (`prefill/sptp`, #2464, "served by
default with TP experts") came later; `341a163eaf` has no `prefill/sptp` directory. It is what the aggregated
best point `j-efba50e6-8112-4bd1-8628` serves.

| prefill engine | 4 chips, computed tokens/s | source |
|---|---|---|
| PP8 as served in our P/D | about 10,000 (33M to 38M per hour) | measured [42, 43] |
| megakernel TP program in P/D, old tree | 10,000 to 11,400 | measured 2026-12-01 |
| megakernel SP + TP program, 8192 tokens at 131K context | 17,400 (469.8 ms) | Anvil `t21_muse_mk_prefill_tp8ctl_sgl_s1`, another user's sweep; the case is a whole-model sglang prefill step with dummy weights |
| same at 8K context | 25,800 (317.9 ms) | same |

In device time the SP + TP program and PP8 are level at long context (235 ms against about 214 ms per 4096 tokens
at 131K). The difference is that a TP engine has no pipeline: no lockstep (1.31x) and no partly filled stages.

Change: the `MUSE_PD_PREFILL_TP8` switch ported to the tree at `dcc5fd2f60` (`musesub2-pd`, one commit); submit
script `repro/submktp.sh`. Both pods now run the submission tree: prefill TP8 with megakernel, `SP=1`, 8192-token
chunks, block-256 experts; decode unchanged (TP8 megakernel v2, 16 running, 4-token verify). Plain Raiden transfer,
draft KV shipped (`sal_draft`), `SGLANG_RAIDEN_MAX_MODEL_LEN=1048576`, host pool 96 GB (the fixes of the four
probes of 2026-12-01).

Run: `j-d87041c6-999f-4f63-be1c`, concurrency 48, 3600 s, gsc. Compare with the three PP8 runs at 48 (24,485
tok/s per chip at 115.6, 4,740 requests, 35.8M computed tokens).

Prediction: prefill computes at least 14K tokens/s (1.4x); requests rise until the decode is full (16 running),
which caps throughput near 33.8K tok/s per chip [35]; interactivity falls toward 105 as the decode fills.
Refuted if the prefill computes 11.4K tokens/s or less, or the run does not start. Risks: HBM on the prefill host
(weights of a TP8 megakernel engine plus KV for prompts near 1M tokens); the prefill is cold-cache each chunk at
8192 tokens (entry 42 showed 8192 chunks hurt TTFT under PP; here it is the program's tuned size).

## Entry 48 (2026-12-03 02:54 UTC): concurrency 64 with the 80 GB pool, decode capped at 12 and 8 running

Owner's question: can the point of `j-c0c11280-f7ff-46e6-97bc` (19,839 at 105.6) be moved to a better
interactivity. In that run the decode puts out 1,209 tok/s, 65% of what 16 running can give (about 1,850), so
throughput is set by the prefill, and the cap on running requests trades TTFT for interactivity (the cap result
of 2026-12-01: +12% to +56% interactivity for 0% to -2.4% throughput).

Runs, same configuration as `j-c0c11280-f7ff-46e6-97bc` except the cap: `j-67ead641-22b6-422c-ac17` (12 running)
and `j-71bc1d60-8c49-4677-b2d2` (8 running; 32 rows, so the 4-token kernel defaults stay on; at 12 they are off).

Prediction: throughput within 4% of 19,839 at 12 and 18K to 19.8K at 8 (output needed 1,209 tok/s against about
1,500 at 8 running); p90 interactivity 120 to 130 at 12 and above 150 at 8; TTFT higher in both. Neither can
beat the concurrency 40 point (25,435 at 126.0) on throughput; the 8-running point extends the curve only if its
interactivity passes 158.1 (the concurrency 32 point, 23,635). Refuted if interactivity does not rise or
throughput falls by more than 10%.

Update to entry 47 (2026-12-03 02:55 UTC): the owner asked not to run the SP + TP prefill for now.
`j-d87041c6-999f-4f63-be1c` was deleted while still starting (no result). The switch stays in the tree
(`MUSE_PD_PREFILL_TP8`, off by default) and `repro/submktp.sh` stays; do not submit it without the owner's word.

Update to entry 48: `j-67ead641-22b6-422c-ac17` and `j-71bc1d60-8c49-4677-b2d2` both failed 3 minutes into the
prefill start-up, on rank 7: `ValueError: Not enough host memory available. Requesting 30.01 GB but only have
28.51 GB free` (the sliding-window draft pool, allocated after the 80 GB full pool). `j-c0c11280-f7ff-46e6-97bc`
started with the same settings, so 80 GB per rank is at the edge of the host and depends on the node's free
memory at start. Deleted and resubmitted unchanged: `j-85c5fde1-6f64-44c3-ab57` (12 running),
`j-b5dcd58f-1c6b-4793-be81` (8 running). If they fail the same way, the next attempt uses 76 GB and is no
longer a like-for-like comparison with `j-c0c11280-f7ff-46e6-97bc`.

## Entry 49 (2026-12-03 03:22 UTC): probe with the prefill pod on upstream main

Owner's request: rerun the runs that failed at start-up for host memory with P/D on the main branch, which has
recent fixes. The owner did not name the fix; main was taken at `2cae993ed2`.

What main is, relative to our prefill tree (`musespark-pd-prefill-wb`, merge-base `eb503fb387`):
- `server.py`, `server_pp8.py` and `configs/base.py` are identical, so our P/D config files (`agentic.py`,
  `agentx*.py`, `windowed_draft.py`) overlay cleanly. Worktree `/mnt/disks/scratch/alisachen/sglang-mainpd`,
  local branch `musespark-pd-prefill-main`, one commit on main.
- Main's own `agentic.py` prefill role is a different engine (TP4 x DP4 attention, PP2); ours is PP8.
- About 35 of the env flags our prefill config sets are not read anywhere on main, among them
  `SGLANG_TPU_RPA_NO_MAX`, `SGLANG_TPU_RPA_SKIP_PAD_Q`, `SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS`,
  `SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC`, `SGLANG_HICACHE_SWA_HOST_FRACTION`,
  `SGLANG_PREFILL_DECODE_INTERVAL_SKIP_IDLE`. Some became defaults on main (#2248, #2390), some belong to the
  AgentX stack that main does not carry. I did not sort them one by one. So this is not the same prefill on a
  newer base: kernels and cache policy may differ.
- The per-batch trace and the `Recompute diag` line are not on main, so the prefill-side analysis of this run
  is limited to the `Prefill batch` lines.

Run: `j-14edb17d-8812-49dd-9563`, concurrency 64, decode cap 12, prefill pool 80 GB, prefill pod on the main
worktree, decode pod unchanged (submission tree). Control: `j-85c5fde1-6f64-44c3-ab57` (same, prefill on our
tree). Submit script `repro/submix_hc_tree.sh` (`PFTREE=<tree>`).

Prediction: no better than the control; most likely outcome is a start-up or pairing failure (config flags or
the Raiden layout fingerprint between a main prefill and a submission-tree decode), which is a result. If it
runs: refuted if throughput exceeds the control by more than the 4% noise.

## Entry 50 (2026-12-03 03:50 UTC): prefill KV offload to decode DRAM at concurrency 64; one branch for megakernel v2 + write-back + offload + fixes

The owner clarified the request of entry 49: turn on the prefill KV offload to decode DRAM (spill-over) and rerun
the point that failed for host memory; the recent fixes are #2234, #2235, #2423, #2461, #2481 on main.

Where the offload exists:

| tree | offload code | pipeline-prefill support (stage store) | megakernel v2 decode | the five fixes |
|---|---|---|---|---|
| write-back tree (`musespark-pd-prefill-wb`) | yes | yes | no (v1) | only #2234 (`3b811a0e70`) |
| submission tree (`musesub2-pd`, our decode pod) | none | none | yes | none |
| upstream main `2cae993ed2` | yes | no (`stage_prefill_ops.py` absent) | no | all |

So the offload cannot be switched on in the mixed-tree P/D we run today: the decode pod's tree has no receiver.
#2235 and #2423 do not cherry-pick cleanly onto the write-back tree (6 files conflict; both sides add fields to
the same messages).

1. Run now, offload as the write-back tree has it (without #2235, #2423, #2461, #2481), both pods on the
   write-back tree: `j-7c28e375-61e9-4aa2-9cf8`, concurrency 64, cap 16, 4-token verify, prefill pool 60 GB (no
   memory edge), decode stage store 36 GB per rank with the decode's own cache cut to 32 GB (the setting that
   fitted the 900 GiB host in the 2026-11-19 campaign). Script `repro/suboff.sh`.
   Baseline, same trees and settings with the offload off: `j-be801cbb-1d19-4f66-b69e`, 13,151 tok/s per chip,
   p90 interactivity 98.7, mean TTFT 75.7 s.
   Prediction: at 64 the prefill's host pool overflows (entry 34), so spilled branches recalled from the decode
   should cut recompute; throughput up toward the +38% that a larger local pool gave (entry 43), about 17K to 18K.
   Refuted if throughput is within 4% of 13,151 or lower (at concurrency 32 and 48 the offload cost 5% to 13% in
   November, when the pool was not the limit).
2. One branch (owner's request): worktree `/mnt/disks/scratch/alisachen/sglang-unified`, branch
   `musespark-pd-unified`, base the submission tree (megakernel v2); the ten offload commits of the write-back
   tree and the four missing fixes are being ported onto it by a forked session. A trial `git merge` of the whole
   write-back branch conflicts in 44 files, most of them kernels and MoE where the two trees carry different
   generations of the same AgentX stack, so the port is by cherry-pick of the offload series only.
   Known risk: the submission tree's own PP8 prefill stalled at warm-up four times (entry 13); a single branch
   has to serve the prefill pod too.

The main-prefill probe of entry 49 (`j-14edb17d-8812-49dd-9563`) stays running as submitted; it does not have
the offload on.

Update to entry 49 (2026-12-03 03:58 UTC): `j-14edb17d-8812-49dd-9563` failed at the prefill's start, before any
model code: main at `2cae993ed2` does not run on the image `sglang-torchtpu:muse-disagg`
(`ModuleNotFoundError` on `import blake3` from `sglang/srt/multimodal/cache/digest.py`, and `Failed to load
plugin tpu_hooks`). Main needs a newer image; none was tried. Not retried: the owner's request turned out to be
the offload (entry 50), which main cannot run behind a PP8 prefill anyway. Job deleted.

## Entry 51 (2026-12-03 04:35 UTC): the unified branch exists and passes on CPU; two TPU runs submitted

Branch `musespark-pd-unified`, worktree `/mnt/disks/scratch/alisachen/sglang-unified`, head `a6a5db1960`: the
megakernel v2 submission tree (`bae77fb4ff`) plus 16 commits: the ten offload commits of the write-back tree
(#1992, #2086, the pipeline-prefill support, #2234), the fixes #2235, #2423, #2461, #2481 from main, the three
config knobs, and one fix-up commit. Ported by a forked session; not pushed yet.

- 7 of the 10 offload commits and #2481 applied without conflict; no kernel, MoE, model or megakernel file
  conflicted. Conflicts were in the Raiden messages and hooks, where both sides add fields: both kept.
- Two defects found by the unit tests and fixed: start-up validation read an env flag this tree does not have
  (`SGLANG_TPU_PD_PREFIX_PULL`; every engine with the offload on would have died), and an undefined name in the
  merged host-read path.
- CPU verification: 45 files compile; all offload unit-test modules pass (push 46, recall 40, validate 28, stage
  branches/channel/layout/pair/prefill 20/7/22/29/13, Raiden host transfer 10, Raiden offload 35, DMA hicache 4);
  `test_pd_decode_swa_hicache` has 2 errors that the base commit has too. The 45 offload call sites outside the
  offload package are the same set as in the write-back tree.
- Not verified: anything that needs a device. #2235's metadata path is inert in this tree (no codec registered;
  the pipeline-stage push carries no metadata).

Runs, concurrency 64, cap 16, 4-token verify, offload on, decode stage store 36 GB and decode cache 32 GB per
rank, script `repro/subuni.sh`:

| job | prefill pod | decode pod |
|---|---|---|
| `j-f90b3388-98b2-49da-9c8c` | write-back tree (as in every measured point), offload on | unified branch |
| `j-b01464c6-219b-4292-8c94` | unified branch (the submission tree's PP8 prefill) with `hicache_size` 60, `scheduler_recv_interval` 1, `mem_fraction_static` 0.88 | unified branch |

Baselines: megakernel v2 decode without offload at 64: `j-041e1c17-468c-4726-91db` (14,366 at 146.9, 60 GB pool)
and `j-c0c11280-f7ff-46e6-97bc` (19,839 at 105.6, 80 GB pool). Offload with the v1 decode:
`j-7c28e375-61e9-4aa2-9cf8` (running).

Predictions. First run: starts; throughput above 14,366 by more than 4% if recalled branches cut recompute;
risks are decode host memory and the layout agreement between the write-back prefill and this decode with the
offload's messages (the #2235 fields are optional, expected to interoperate, untested). Second run: most likely
stalls at the prefill warm-up as in entry 13 (the port does not touch that path; `SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS`
is not read by this tree, so the difference the fork flagged cannot be set by env); if it starts, the single
branch is runnable in both roles.

Update to entry 48 (2026-12-03 04:00 UTC): of the two resubmissions, `j-85c5fde1-6f64-44c3-ab57` (12 running)
started and is running; `j-b5dcd58f-1c6b-4793-be81` (8 running) failed again at the prefill's start in the same
place (host KV pool allocation). Two failures in three starts at 80 GB per rank: 80 GB is not a usable setting.
Deleted and resubmitted with 76 GB (10.2M tokens): `j-5b07bb55-c777-40ad-9ba2`. It is no longer like for like
with `j-c0c11280-f7ff-46e6-97bc` (80 GB); the pool is 5% smaller.

Update to entry 51 (2026-12-03 04:27 UTC): `j-f90b3388-98b2-49da-9c8c` failed 10 minutes in on the decode pod,
before any model or offload code: `tPU initialization failed: GRPC_ERROR ... START_SESSION failed` in
`torch.distributed.init_process_group` on several ranks (infrastructure; the same error as
`j-beb835de-ae93-4474-a958` on 2026-12-02). Deleted and resubmitted unchanged: `j-ba1db57f-4956-462d-a3a9`.

Update to entry 51 (2026-12-03 04:55 UTC): the resubmission `j-ba1db57f-4956-462d-a3a9` failed the same way
(decode pod, `START_SESSION failed` in `init_process_group`, 7 minutes after the decode's start; the prefill pod
was healthy and compiling). What I checked:
- different nodes each time (`gke-tpu-a6c34738-*`, `gke-tpu-d2b5cf68-*`), so not one bad node;
- the decode's tree and env are identical to those of `j-b01464c6-219b-4292-8c94`, whose decode got past TPU
  initialization and allocated its host pools; so the failure is not in the decode's code or config;
- the only difference between the two jobs is the prefill pod's tree and the `DECODE_CODE` copy step, which
  every mixed-tree run since 2026-12-01 has used.
Reading: infrastructure, twice in a row (not proven; two of two for this job shape is unusual). Third attempt
unchanged: `j-26051d61-9d94-4f52-8e48`. If it fails the same way a third time, stop resubmitting and look at
what the prefill pod is doing on the slice at the moment the decode opens its session.

### Entry 52: decode cap 12 at concurrency 64, offload on (v1 decode), single-branch stall (2026-12-03, 06:25 UTC)

**Decode cap 12, 80 GB pool, concurrency 64** (`j-85c5fde1-6f64-44c3-ab57` against cap 16 `j-c0c11280-f7ff-46e6-97bc`):

| | cap 16 | cap 12 | gain |
|---|---|---|---|
| tok/s per chip | 19,839 | 19,393 | -2.2% |
| p90 interactivity | 105.6 | 121.9 | +15.5% |
| mean TTFT | n/a here | 43.5 s | |
| prefill computed tokens (PP0 log) | 56.5M | 56.3M | -0.4% |

Prediction (about 19.8K within 4%, 120 to 130) held. The cap trades nothing on throughput because the prefill is
the limit; it moves the concurrency-64 point to 121.9. It is still under the concurrency-48 curve (24,485 at 115.6),
so it is a better point for concurrency 64, not a new frontier.

**Offload on, both pods write-back tree, v1 decode, concurrency 64** (`j-7c28e375-61e9-4aa2-9cf8` against
`j-be801cbb-1d19-4f66-b69e`):

| | offload off | offload on (store 36 GB, decode host pool 32 GB) | gain |
|---|---|---|---|
| tok/s per chip | 13,151 | 12,922 | -1.7% |
| p90 interactivity | 98.7 | 70.1 | -29.0% |
| mean TTFT | 75.7 s | 71.0 s | -6.2% |
| prefill computed tokens (PP0 log) | 71.8M | 75.5M | +5.2% |
| prefill cached tokens | 296.9M | 345.3M | +16.3% |

Prediction (17K to 18K) **refuted**: within 4% on throughput, worse on interactivity. The feature ran: prefill
`push_stored=1606` of 1611, `recall_pulls=348` (260,855 pages), `recall_held=1345`; decode `landed_pages=688,647`,
`evicted_pages=657,247` (95%), store 31,744 pages, 99% full. Reading: the 36 GB stage store holds about 80
windows for 64 live trajectories and evicts nearly everything it lands before it is recalled; the recalls that do
happen replace host-pool hits, not recompute (computed tokens did not fall). The interactivity loss is on the
decode pod (step fit 16.7 ms + 1.79 ms per running request), which gave 36 GB of host memory to the store.
Not a gain at this store size; a larger store does not fit beside the decode's host pool on this host.

**Single branch in both roles** (`j-b01464c6-219b-4292-8c94`): decode ready at 04:43; the prefill stalled at
warm-up exactly as in entry 13 (`Capture target verify TPU graph begin` at 04:10:04, last scheduler line 04:10:16,
`Harvesting hardware telemetry for stalled chips` on all hosts at 04:18, `/health` 503 for two hours). Evidence:
`logs/j-b01464c6-219b-4292-8c94.p.stall.txt.gz`. Deleted. Fourth failure of that tree's PP8 prefill; the port did
not touch it. The unified branch is therefore runnable as the decode role only; the prefill pod stays on the
write-back branch. The two trees are 69 and 20,863 commits from their merge base, so moving the write-back
prefill role into the unified branch is a port, not a merge.

**Third attempt of unified decode + write-back prefill** (`j-26051d61-9d94-4f52-8e48`): decode passed TPU
initialization and is serving with the offload active (at 06:14 UTC: `landed=430` of 432 pushes); the two
`START_SESSION` failures were infrastructure. Branch `musespark-pd-unified` (`a6a5db1960`) pushed to the fork.

Update to entry 52 (2026-12-03 06:25 UTC): **decode cap 8, 76 GB pool, concurrency 64** (`j-5b07bb55-c777-40ad-9ba2`;
not like for like with the 80 GB runs, pool 5% smaller):

| | cap 16 (80 GB) `j-c0c11280-f7ff-46e6-97bc` | cap 12 (80 GB) `j-85c5fde1-6f64-44c3-ab57` | cap 8 (76 GB) | gain of cap 8 over cap 16 |
|---|---|---|---|---|
| tok/s per chip | 19,839 | 19,393 | 16,984 | -14.4% |
| p90 interactivity | 105.6 | 121.9 | 167.5 | +58.6% |
| mean TTFT | n/a | 43.5 s | 52.8 s | |
| prefill computed tokens (PP0 log) | 56.5M | 56.3M | 58.3M | +3.2% |

Prediction (18K to 19.8K, above 150) half held: interactivity yes, throughput under the range. At 8 running the
decode, not the prefill, limits completions (584 of the sampled steps at the cap, 16.3 ms). 167.5 is the highest
p90 interactivity of any P/D point so far; 12 running is the better trade at concurrency 64.

### Entry 53: why the stage store churned in `j-7c28e375-61e9-4aa2-9cf8` (2026-12-03, 06:50 UTC)

Question from the owner: could the evicted pages have stayed, and were pages stored that should not have been?
Read from the code (`stage_layout_store.py`, `stage_prefill_ops.py`, `stage_prefill_workers.py`) and the final
counters (the archive keeps only the last minutes of the server log, so there is no time series).

Derived from the counters:
- Store: 31,744 pages of 256 tokens = 8.13M tokens; 124 windows of 8 pages. A pushed branch averaged 667 pages
  (171K tokens: 429 new + 238 already held). 64 live sessions need about 10.9M tokens, so the store holds about
  three quarters of one copy of the live set. LRU over a set larger than the cache evicts every branch before
  its session returns: each landing evicted one branch (657,247 pages / 1,527 windows = 430 pages).
- 1,607 landings for 64 sessions is about 25 per session: the same session's branch was sent again and again
  with 110K new tokens each time, because its earlier copy had been evicted. 176M tokens of KV were pushed,
  66.8M pulled back.
- **Stored but not needed:** `recall_held=1345` of 1,693 offers (79%). The decode offered a stored prefix and the
  prefill still held all of it. Cause: I set `SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS=2097152`; the prefill host pool
  is 8.06M tokens, so "under pressure" is true whenever the pool is more than 74% full, i.e. always, and the
  prefill pushes its coldest leaf continuously, long before it would evict it. In this (pipeline) path the
  prefill keeps its own copy after a stored push (`finish` only unlocks; the tensor-parallel pusher's
  `mark_next_victim` is not used). So most of the store duplicated the prefill's pool instead of extending it.
- **Evicted but could have stayed:** the store was page-bound (99% of pages) with 44 of 124 windows unused.
  `SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE=32` sizes a branch at 65K tokens; measured 392 pages per used
  window, i.e. 49. The unused windows' memory could have been pages (size not known without the store-ready
  line; modest).
- Not decidable from counters: how many pushed branches belonged to trajectories that had ended.

Test, one run, same trees and settings as `j-7c28e375-61e9-4aa2-9cf8` except push threshold 524,288 tokens
(about three sessions of headroom) and 48 pages per window page: `j-5be5e57b-583b-4bbc-9834`
(`PUSHFREE=524288 PPWP=48 SFX=-pf512k bash repro/suboff.sh 64 16 3600 on`).
Prediction: held share of offers falls well under 79% and new pages per landing fall; throughput rises more
than 4% over 12,922 only if duplication was the waste. If throughput stays within 4%, the store is simply
smaller than what the prefill pool lacks and the offload cannot help on this host at concurrency 64.

### Entry 54: fix, a stored branch becomes the stage's next eviction victim (2026-12-03, 07:25 UTC)

Owner asked to fix the duplication found in entry 53. The pipeline push path (`stage_prefill_ops.py`) listed it
as a known simplification ("a stored branch is not made the next eviction victim"). Change, write-back branch
`musespark-pd-prefill-wb` commit `0faac4cbfa`: `StagePushOps.finish` stamps a stored branch with
`mark_next_victim` (as the tensor-parallel pusher does), from a per-stage counter that every stage advances in
the same order (every stage finishes the same pushes in the same slot), and only if the leaf is still a leaf of
the pushed length (a session that grew during the push is in use and the decode lacks its new tokens).

CPU: two new tests in `test_decode_dram_offload_stage_pair.py` (stored: stamps negative, unique, equal on both
stages, live again after a matching request; declined: stamps unchanged). The first fails without the fix.
Suites: stage_pair 31, stage_prefill 13, push 42, recall 34, stage_branches 20, stage_layout_store 22,
validate 28, stage_channel 7, all pass.

TPU: `j-c5057fcb-a90d-432b-8e04`, same settings as `j-7c28e375-61e9-4aa2-9cf8` (push threshold 2,097,152,
32 pages per window page) plus the fix (`SFX=-victim bash repro/suboff.sh 64 16 3600 on`).
Correct behaviour means: starts and serves; no rank divergence (no stall, no transfer failures); the held share
of offers falls from 79% and pulls rise. Throughput prediction: unknown direction. Each recall replaces a
recompute but pulls about 170K tokens of KV; if the store still evicts before sessions return (entry 53,
point 3), the earlier eviction on the prefill adds recompute. Not a gain unless above 13,151 by more than 4%.

Where it goes upstream: `main` has no pipeline push path (`stage_prefill_ops.py` is not in `upstream/main`); it
lives in draft PR 2202 (`pd-dram-offload-pp`). The fix can only be submitted there.

Update to entry 54 (2026-12-03 08:05 UTC): at the owner's word the fix is on the branch of draft PR 2202,
`pd-dram-offload-pp`, commit `d378beba11` (pushed before the TPU run `j-c5057fcb-a90d-432b-8e04` reported).
Two adaptations to that older branch: `len(path_tokens(...))` in place of `path_len` (not there), and the test
imports `MatchPrefixParams` itself. Offload suites on that branch: push 40, recall 34, stage_branches 20,
stage_channel 7, stage_layout_store 21, stage_pair 15, stage_prefill 13, validate 12, all pass. The PR stays a
draft. If the TPU run shows wrong behaviour the commit has to be reverted there.

### Entry 55: unified-branch decode with the offload on, concurrency 64 (2026-12-03, 07:25 UTC)

`j-26051d61-9d94-4f52-8e48`: decode on `musespark-pd-unified` (megakernel v2 + offload + fixes), prefill on the
write-back tree, offload on (store 36 GB, decode host pool 32 GB, push threshold 2,097,152; without the fix of
entry 54). Ran its full hour, no transfer failures seen: the unified branch is confirmed on TPU in the decode role.

| | offload off `j-041e1c17-468c-4726-91db` (60 GB prefill pool) | offload on | gain |
|---|---|---|---|
| tok/s per chip | 14,366 | 15,024 | +4.6% |
| p90 interactivity | 146.9 | 94.0 | -36.0% |
| mean TTFT | n/a | 62.7 s | |

Counters: `push_stored=1385`, `recall_offers=1687`, `recall_pulls=311`, `recall_held=1376` (82% of offers),
`landed_pages=499,890`, `evicted_pages=468,240` (94%), store 99.7% full. Same picture as entry 53. Decode step
fit 18.8 ms + 1.01 ms per running request (30.2 ms at 16 running). The small throughput gain is at the edge of
the 4% threshold and costs a third of the interactivity; the 80 GB prefill pool without offload
(`j-c0c11280-f7ff-46e6-97bc`, 19,839 at 105.6) is better on both axes. Not a gain.

### Entry 56: concurrency sweep at the 76 GB prefill pool, caps 16 and 12 (2026-12-03, 07:55 UTC)

Owner: use the free chips in parallel. gsc cdk queue had about 350 chips of quota free. Ten runs, 80 chips,
write-back prefill + megakernel v2 decode, 4-token verify, 3600 s, prefill `hicache_size` 76 GB (80 GB fails
two starts in three), `bash repro/submix_hc.sh <conc> <cap> 3600 hc76 76`:

| concurrency | cap 16 | cap 12 |
|---|---|---|
| 32 | `j-678ab24b-0c38-4654-a820` | |
| 40 | `j-ac1ad226-ea02-41ad-808a` | `j-781538d4-0e58-4376-96e8` |
| 48 | `j-39b8b5fc-9b80-4346-875c` | `j-ab30f38f-a8e9-4724-a40e` |
| 56 | `j-285b8d6e-d404-47d8-8b7d` | `j-4967494a-3222-4f62-be98` |
| 64 | `j-57d664bc-9a7b-4808-b10d` | `j-24e00b01-c1c0-4996-9523` |
| 80 | `j-ddf5b054-6999-4ef6-b578` | |

Question: the 80 GB pool gave +38% at concurrency 64 (entry 43); the concurrency 32 to 48 curve was measured at
60 GB. Does the larger pool move those points, and where is the knee between 48 and 64?
Predictions: concurrency 32 and 40 within 4% of the 60 GB points (their live set fits 60 GB); concurrency 48
up 0% to 10% from 24,485 at 115.6; concurrency 56 the best throughput of the sweep if 48 is not; concurrency 80
no higher than 64 (prefill-bound, longer queue); cap 12 costs under 4% throughput and adds 10% to 20%
interactivity wherever the prefill is the limit. A new frontier point is one above 24,485 at 115.6 on both
axes or above the line through the 60 GB points.

Update to entry 56 (2026-12-03 08:30 UTC): `j-781538d4-0e58-4376-96e8` (concurrency 40, cap 12) failed at
08:12 on the prefill pod with `START_SESSION failed` (TPU session, infrastructure; the same error as entry 51,
this time on the prefill). Deleted, resubmitted unchanged: `j-fd4de811-0a8e-480f-8592`. Third occurrence in
about fifteen starts today.

### Entry 57: the victim fix on TPU (2026-12-03, 09:20 UTC)

`j-c5057fcb-a90d-432b-8e04` (fix `0faac4cbfa`, same settings as `j-7c28e375-61e9-4aa2-9cf8`):

| | without the fix | with the fix | gain |
|---|---|---|---|
| tok/s per chip | 12,922 | 12,682 | -1.9% |
| p90 interactivity | 70.1 | 69.2 | -1.2% |
| mean TTFT | 71.0 s | 71.0 s | 0% |
| offers the prefill still held | 1,345 of 1,693 (79%) | 1,143 of 1,512 (76%) | -3 points |
| recall pulls / pages | 348 / 260,855 | 369 / 292,110 | +6% / +12% |
| store pages evicted of landed | 95% | 95% | |

Behaviour: correct. Full hour, 2,790 requests, no transfer failure, no traceback, no stall in either pod's
archived log; every stage logged the same counters. Effect: none within noise. Prediction "held share falls
well under 79%" **refuted**. Reading: the push takes the coldest leaf, and in a closed loop of 64 sessions the
coldest leaf belongs to the session whose next request is already queued; that request matches the branch and
stamps it live again before the pool needs to evict it, so the victim stamp rarely decides an eviction. The fix
removes a real asymmetry with the tensor-parallel path but is not a performance lever on this workload. It
stays on the PR 2202 branch (correct, tested); no revert needed.

### Entry 58: the reported cache-read share with the offload on, and the partial recall (2026-12-03, 10:40 UTC)

Owner: why is the cache hit rate lower with the offload on (87.2% against 94.3%), it should rise.

Client-side `Overall Usage Prompt Cache Read %`: off `j-be801cbb-1d19-4f66-b69e` 94.31; on
`j-7c28e375-61e9-4aa2-9cf8` 87.18; on with the victim fix `j-c5057fcb-a90d-432b-8e04` 87.13 (fix against no fix:
no difference). What the figure is: the prefill reports its prefix hit and the decode adds its own reuse beyond
it (`decode_schedule_batch_mixin.py`: `delta = max(0, pre_len - already_computed)`; `decode.py` seeds
`already_computed` with the prefill's figure). So it is prefill hit plus decode-side reuse, not what the prefill
computed.

What the prefill computed, from its own `Recompute diag` lines (PP0, last 60 minutes of the log, requests that
compute a large share of their prompt):

| | offload off | offload on | gain |
|---|---|---|---|
| requests | 265 | 275 | +3.8% |
| tokens computed by them | 33.8M | 33.5M | -0.9% |
| of which no full-KV match at all | 198 / 28.6M | 213 / 29.1M | |

The prefill recomputed the same amount. The two runs differ on the decode: its own host pool was 56 GB
(13.7M tokens) with the offload off and 32 GB (7.8M tokens) with it on, to make room for the 36 GB stage store.
Reading: the 7 points are decode-side reuse lost with the smaller decode pool, not a lower prefill hit rate.
Not shown directly (no per-request split of the two parts in the client output). My statement in the previous
turn that each recall evicts 2.4% of the prefill pool and that this explains the 7 points was not supported by
this: the prefill's recompute did not rise.

The offload still does not reduce the prefill's recompute (33.5M against 33.8M), which is the result that matters.

Partial recall (owner asked for it): write-back branch commit pushed after this entry. Each stage votes the
length of its own contiguous host-backed prefix of the offer (`recall@room:pages` in the any-of list); all stages
keep the minimum, host-lock it at the start of the pull, make room only for the rest and ask the decode for
pages [first, end). A stage that no longer holds the kept prefix at the start fails the pull for all
(`held_lost`). Window-only-missing keeps the old whole read. New counters `recall_kept_pages`,
`recall_held_lost`. CPU only, at the owner's instruction: 4 worker tests and 2 end-to-end tests with real radix
caches; suites push 42, recall 34, stage_branches 20, stage_channel 7, stage_layout_store 22, stage_pair 33,
stage_prefill 17, validate 28, all pass. No TPU run submitted.

### Entry 59: why the recalls did not lower the prefill's recompute (2026-12-03, 11:00 UTC)

Owner's question. Numbers already collected, `j-7c28e375-61e9-4aa2-9cf8` (on) against `j-be801cbb-1d19-4f66-b69e` (off):

| per hour | offload off | offload on |
|---|---|---|
| requests completed | 2,810 | 2,822 |
| whole-prompt recomputes (no full-KV match, PP0 diag) | 198 | 213 |
| recalls pulled from the decode | 0 | about 165 (348 over the 2 h 08 min of the log, average) |
| requests that missed in the prefill pool (sum of the two) | 198 | about 378 |
| tokens recomputed by large recomputes | 33.8M | 33.5M |
| tokens pulled | 0 | about 31M (66.8M over the log) |

The recalls are real and large (about as many tokens pulled per hour as recomputed), but the number of requests
that miss in the prefill pool nearly doubled, so the recomputes did not fall. One recall, one extra miss.

Reading (consistent with the counts, not isolated by an experiment): the prefill host pool is fixed (8.06M
tokens, about 47 sessions of 171K) and always full at concurrency 64 (live set about 10.9M). A recall lands a
whole session (about 192K tokens per pull) in that pool and must evict the same amount, which is another live
session. That session misses on its next turn; it is recalled if the decode's store still has it, else
recomputed. The store cannot cover it: it holds 8.13M tokens but 79% of what it offered was still in the
prefill pool (pushed long before the prefill evicted it, threshold 2,097,152), and it evicts 95% of what lands.
So prefill pool plus store behave like one pool of little more than 8M distinct tokens, not 16M, and the miss
rate is set by live set minus distinct capacity, with or without recalls.

What follows: the partial recall (entry 58) only removes the part of a pull the prefill already held; when a
whole session is missing the pull still displaces a whole session. The lever is making the two pools hold
different sessions: push at the point of eviction, not far ahead of it. `j-5be5e57b-583b-4bbc-9834` (threshold
524,288, restarted by the cluster, still running) is the test of that; its held share of offers and pulls per
hour are the numbers to read.

Update to entry 58 (2026-12-03 11:05 UTC): owner asked to test the partial recall on TPU and to put it on the
PR branch only if it has an effect. `j-1219b6b8-57f1-455a-845b`: write-back head `c4bc2118e1` (victim fix +
partial recall), same settings as `j-c5057fcb-a90d-432b-8e04` (victim fix only, 12,682 at 69.2, the baseline)
(`SFX=-partial bash repro/suboff.sh 64 16 3600 on`).
Effective means: tok/s per chip above 12,682 by more than 4%, or interactivity above 69.2 by more than 4%
without a throughput loss. Also read: `recall_kept_pages` against `recall_pulled_pages` (how much of each pull
was already held), `recall_held_lost`, transfer failures. Expectation from entry 59: kept pages are a small
share (a missing session is missing whole), throughput within noise. If so it does not go to the PR branch.

### Entry 60: first results of the 76 GB sweep; a gain at concurrency 48 (2026-12-03, 10:35 UTC)

Cap 16, write-back prefill + megakernel v2 decode, 3600 s. 60 GB points are the sheet `...-run16-b`.

| concurrency | 60 GB pool: tok/s per chip at p90 interactivity | 76 GB pool | throughput gain | interactivity gain | mean TTFT (76 GB) |
|---|---|---|---|---|---|
| 32 | 23,635 at 158.1 (`j-54fbc7c0-2b0c-4c92-905d`) | 23,549 at 160.8 (`j-678ab24b-0c38-4654-a820`) | -0.4% | +1.7% | 6.1 s |
| 40 | 25,435 at 126.0 (`j-50a7f18f-c144-4bde-86be`) | 25,401 at 127.4 (`j-ac1ad226-ea02-41ad-808a`) | -0.1% | +1.1% | 7.2 s |
| 48 | 24,864 at 114.7 (`j-4c05d489-6ae1-4509-8618`; mean of three 60 GB runs 24,485 at 115.6) | 27,219 at 115.2 (`j-39b8b5fc-9b80-4346-875c`) | +9.5% (+11.2% on the mean) | +0.4% | 10.4 s |
| 56 | none | 24,123 at 103.7 (`j-285b8d6e-d404-47d8-8b7d`) | | | 23.1 s |
| 64 | 14,366 at 146.9 (`j-041e1c17-468c-4726-91db`) | 19,839 at 105.6 at 80 GB (`j-c0c11280-f7ff-46e6-97bc`); 76 GB run pending | | | |

Predictions: 32 and 40 within 4% held. 48 up 0% to 10%: at the top of the range. 56 best of the sweep: wrong,
48 is the peak and 56 is already past the knee (TTFT doubles).

**27,219 tok/s per chip at 115.2 is the best P/D point so far**, above the previous best (24,485 to 24,864 at
about 115) at the same interactivity. Change: prefill `hicache_size` 60 to 76 GB, nothing else. One run; the
earlier three 60 GB runs spread from about 24.1K to 24.9K, so the difference is outside that spread, but a
repeat is running (`j-8f160f96-a4e0-4de6-933a`), with concurrency 44 and 52 to place the peak
(`j-9eb44374-88b3-46aa-b712`, `j-66dbfd95-3be7-4203-89ce`). Against the references: aggregated 43,552 at 115.5
is 1.60x above (was 1.78x); VR200 165,142 at 120.3.

`j-57d664bc-9a7b-4808-b10d` (concurrency 64, cap 16) failed: it was serving until 09:45, then the job went back
to InQueue and Pending (pods recreated by the cluster), the new server pods stayed in PodInitializing and the
surviving bench container failed. Infrastructure (preemption), the same event as the restart of
`j-5be5e57b-583b-4bbc-9834`. Resubmitted: `j-d8759f2f-6015-4ebb-b469`.

## 61. 2026-12-03 11:45 UTC: more 76 GB points; late push threshold gives nothing

Measured (one run each, 76 GB prefill pool unless noted):

| job | concurrency | decode cap | tok/s per chip | p90 interactivity | cache read % |
|---|---|---|---|---|---|
| `j-ab30f38f-a8e9-4724-a40e` | 48 | 12 | 26,276 | 131.0 | 96.7 |
| `j-39b8b5fc-9b80-4346-875c` (entry 60) | 48 | 16 | 27,219 | 115.2 | |
| `j-ddf5b054-6999-4ef6-b578` | 80 | 16 | 9,230 | 156.4 | 83.7 |
| `j-5be5e57b-583b-4bbc-9834` (offload on, write-back tree both pods, push threshold 524,288, 48 store pages per window page, no fixes) | 64 | 16 | 12,615 | 67.1 | 87.2 |

- Cap 12 at concurrency 48 trades 3.5% throughput for 13.7% interactivity against cap 16. It is the best point
  measured near interactivity 130.
- Concurrency 80 collapses (mean TTFT 152 s): the live set is far beyond the pool. The peak stays at 48.
- Late push threshold: 12,615 at 67.1 against 12,922 at 70.1 with the 2,097,152 threshold
  (`j-7c28e375-61e9-4aa2-9cf8`). No gain; dropped. The job was restarted by the cluster mid-run, so its prefill
  log is partial and the recompute breakdown from it is not used.

## 62. 2026-12-06: 76 GB gain confirmed by the repeat; partial recall +8.8% on one run

Read from the archived bench logs (cdk was unreachable: the user credential on the VM had expired, so these five
jobs were neither published to a dash nor deleted by me; their state on the cluster is unverified).

Prefill pool 76 GB, decode cap 16 unless noted:

| job | concurrency | tok/s per chip | p90 interactivity | cache read % |
|---|---|---|---|---|
| `j-9eb44374-88b3-46aa-b712` | 44 | 25,842 | 125.4 | 96 |
| `j-39b8b5fc-9b80-4346-875c` (entry 60) | 48 | 27,219 | 115.2 | |
| `j-8f160f96-a4e0-4de6-933a` (repeat) | 48 | 27,031 | 117.1 | 96 |
| `j-66dbfd95-3be7-4203-89ce` | 52 | 26,860 | 111.0 | 96 |
| `j-d8759f2f-6015-4ebb-b469` | 64 | 18,476 | 111.5 | 92 |
| cap 12: `j-fd4de811-0a8e-480f-8592` | 40 | 25,334 | 141.7 | 97 |
| cap 12: `j-4967494a-3222-4f62-be98` | 56 | 23,134 | 119.8 | 95 |
| cap 12: `j-24e00b01-c1c0-4996-9523` | 64 | 18,268 | 125.0 | 92 |

- **Landed gain.** Concurrency 48 at 76 GB: mean of two 27,125 at 116.2, against 60 GB mean of three 24,485 at
  115.6: +10.8% throughput at equal interactivity. Aggregated (43,552 at 115.5) is 1.61x above, was 1.78x.
- Concurrency 64 does not improve at 76 GB (18,476 against 19,839 at 80 GB, `j-c0c11280-f7ff-46e6-97bc`).

Offload, partial recall + victim fix (`j-1219b6b8-57f1-455a-845b`, concurrency 64, write-back tree both pods):
13,796 at 70.1 against 12,682 at 69.2 (`j-c5057fcb-a90d-432b-8e04`): +8.8% throughput, +1.3% interactivity. The
three earlier offload runs of this setup span 12,615 to 12,922, so the step is outside their spread. One run; the
job was restarted by the cluster once; the `kept_pages` and `held_lost` counters were not read (not in the tailed
log). Prefill uncached tokens in the sampled diag lines of the last hour: 14.3M against 15.6M. It met the
criterion set before the run (>4% throughput), so the commit went to the PR branch as `d077d6537b`. Offload on is
still below offload off for this tree (13,151 at 98.7, `j-be801cbb-1d19-4f66-b69e`) on interactivity.

## 63. 2026-12-06 12:30 UTC: why the store duplicates the prefill pool; bounded pushes

Dash: `j-39b8b5fc-9b80-4346-875c`, `j-ab30f38f-a8e9-4724-a40e` and `j-fd4de811-0a8e-480f-8592` were tagged onto
the sheet `...-run16-b` of the shared dash at the user's request.

Read from the code (`stage_prefill_ops.StagePushOps.pick`) and from the live counters of
`j-f1b7cb6f-e736-4688-b3c6`:

- `pick` proposes the coldest branch not yet pushed at its length whenever the host pool has less free room than
  the threshold. At concurrency 64 the pool is always full, so this is always. Once the cold branches are pushed,
  the coldest unpushed one is the session served last: every session is pushed after every turn (about 25 pushes
  per session, entry 53).
- The store is a least-recently-used set of about 44 sessions. Fed every session in the order the prefill used
  them, it keeps the sessions the prefill used last, which the prefill (47 sessions) still holds, and evicts the
  ones used longest ago, which the prefill has also evicted. Both tiers hold the same sessions: 16.2M tokens of
  room cover about 8M distinct instead of the 10.9M live. That is the 79% of offers for held prefixes and the 95%
  of landed pages evicted unread.
- Live, 2 minutes into the measured window: 72 pushes of 725 pages each, 2,410 reused pages out of 50,793 landed,
  15 offers of which 13 held.

This also explains why the push threshold did nothing (entry 61): the pool never has that much room free.

Change (`musespark-pd-prefill-wb` `0c7470c8be`, unit test first): `SGLANG_PD_OFFLOAD_PUSH_AHEAD_TOKENS` bounds
pushes to the coldest branches adding up to that many tokens. Stored branches are the next eviction victims and
count against the bound, so the store receives what the prefill is about to lose and nothing else.

Prediction, written before the runs: with the bound the store holds the 17 or so sessions the prefill lacks plus
the few waiting, stays under capacity, reuse on re-push goes up, held offers go down, and prefill recompute falls.
Throughput at concurrency 64 above 13,151 (offload off, `j-be801cbb-1d19-4f66-b69e`) is the test; if recompute
does not fall the diagnosis is wrong.

Runs (write-back tree both pods, cap 16, partial recall + victim fix): `j-20b1c9e6-b782-44ed-a9ba` (64, ahead
1,048,576), `j-925d410d-5492-4842-8918` (64, ahead 524,288), `j-6794d1f5-83dd-40b8-b5b9` (56, ahead 1,048,576).
Baselines running: `j-f1b7cb6f-e736-4688-b3c6` (64, unbounded), `j-c00857e3-1954-4a2c-982d` (48, unbounded),
`j-0a39f4be-c623-484b-91bc` (48, offload off; restarted once by the cluster).

## 64. 2026-12-06 13:10 UTC: prefill bubbles are under-filled batches; two runs on why

Owner's request: cut the pipeline bubbles of the PP8 prefill, iterate without supervision.

What "bubble" is here, from the numbers already in hand: a tick costs about the same whatever the batch holds
(242 ms with one request, 272 with two, entry 35), so every token of chunk budget a batch leaves unused is lost
prefill capacity. Served cost 402 chip-us per token against 315 with a full batch is this loss.

Measured from the prefill log of `j-8f160f96-a4e0-4de6-933a` (concurrency 48, 76 GB, 27,031 tok/s per chip).
The log is a sample (5,951 of about 12,000 batch lines survive the kubelet's rotation), so shares are estimates:

| batches | share | mean new tokens of 4,096 |
|---|---|---|
| all | 100% | 2,529 (62%) |
| waiting queue empty | 38% | 1,862 (45%) |
| waiting queue not empty | 62% | 3,550 (87%) |
| of those, under 3,072 tokens | 18% of them, 11% of all | |

- Upper bound if every batch were full at the same tick cost: 1 / 0.62 = 1.62x prefill capacity. Not reachable:
  38% of batches have nothing else to take.
- The part that looks avoidable: batches of 249 to 1,280 tokens with 17 to 20 requests waiting. They occur at
  every level of device KV usage (25 to 122 per usage decile), so device memory is not the only cause.
- From the code (`schedule_policy.py`, `scheduler.py`): a batch holds one partially prefilled request; a waiting
  request that does not fit whole beside it ends the scan (`AddReqResult.OTHER`), requests still loading their
  prefix from host memory are skipped, and `SGLANG_PREFILL_CHUNK_SHARE_MIN_TOKENS` (off) lets short waiting
  requests share a long request's chunks and skips long ones instead of ending the scan.

Runs (concurrency 48, 76 GB, cap 16, baseline 27,125 at 116.2):

- `j-d46d71ad-aba5-43a0-854a`: unchanged scheduling + `SGLANG_PREFILL_FILL_DIAG` (new debug line: for each batch
  at least 1,024 tokens short with requests waiting, why the scan stopped). Answers which gate causes the 11%.
- `j-99a80b70-f515-466f-be1a`: the same + `SGLANG_PREFILL_CHUNK_SHARE_MIN_TOKENS=1024`.

Prediction: chunk sharing raises the fill of the queue-not-empty batches; if the 18% all became full the mean
fill would go from 2,529 to about 2,750 (+9% prefill capacity). Expect at most that in throughput, likely less,
since at 76 GB the decode is close to full. TTFT should fall for short requests.

Not addressed by these runs: the 38% of batches with an empty queue. Their cost can only fall if a short batch
costs less, which needs smaller compiled row counts and a hand-off that is not a lockstep over all 8 stages
(a short batch's tick is set by the longest of the 8 in flight). A blocking pairwise hand-off does not help: a
slow batch still delays the batches behind it once per stage; only a buffered hand-off does.

## 65. 2026-12-06 14:00 UTC: the full batch trace: 36% fill, one request per batch; prefill request slots

Owner's request: try every way to make the under-filled batches run full.

The complete batch trace of `j-8f160f96-a4e0-4de6-933a` (`MUSE_PREFILL_BATCH_TRACE`, timed hour) replaces the
sampled-log numbers of entry 64, which were biased to large batches:

| quantity | value |
|---|---|
| batches | 11,028 in 3,599 s, mean interval 326 ms, back to back (622 s in gaps over 1.5 s) |
| new tokens | 16.3M, mean 1,477 per batch (36% of 4,096) |
| batches under 512 tokens | 4,554 (41%); with zero new tokens 1,901 |
| requests per batch | 1: 75%, 2: 22%, 3: 3%, 4: 0.2%, never more |
| batches that continue a multi-chunk request | 2,395 (1,754 of them full) |
| other batches | 8,633, mean 898 tokens |
| batches if neighbours within 0.3 / 0.6 / 1.2 s were merged | 7,437 / 6,184 / 5,469 (33% / 44% / 50% fewer) |

Per request (aiperf export of the same run, 5,234 requests): mean TTFT 10.9 s, mean latency 17.3 s. Requests
with under 1,024 uncached tokens, one batch of work: TTFT mean 9.0 s, median 8.4 s. Eight ticks through the
pipeline are 2.6 s, so about 6 s of a small request's TTFT is waiting. TTFT is 63% of the time a request is in
flight; in-flight time is 52% of the 48 users' time.

Reading: the pipeline issues one batch per tick without pause, most of them tiny, while the sampled log shows
17 to 20 requests in the waiting queue next to batches of 249 to 1,280 tokens. A queue that long with batches
that small is a cap on requests, not on tokens.

From the code: `get_num_allocatable_reqs` = min(`pp_max_micro_batch_size` - running, free slots of
`req_to_token_pool`). The prefill runs with `max_running_requests` 32 (`_PD_RUNNING`), so the micro-batch cap is
32 // 8 = 4 requests (matches "never more than 4") and the pool has 32 slots, held by requests in the 8 stages
and by those whose KV is still being sent to the decode (up to 19 in flight in the log). Hypothesis: slots, not
tokens, limit the batch. Also `tpu_compile_tokens` is [4096] alone from concurrency 16 up, so a 249-token batch
runs the 4,096-row program.

Runs (76 GB; `SGLANG_PREFILL_FILL_DIAG` on in all):

| job | concurrency, cap | change | baseline |
|---|---|---|---|
| `j-d46d71ad-aba5-43a0-854a` | 48, 16 | none (diagnostic) | 27,125 at 116.2 |
| `j-99a80b70-f515-466f-be1a` | 48, 16 | chunk sharing 1,024 | same |
| `j-716c2628-d912-4270-b6c6` | 48, 16 | per-request stage durations on both pods | same |
| `j-b614a18c-2ead-4b52-b885` | 48, 16 | prefill `max_running_requests` 96 (micro-batch cap 12) | same |
| `j-ad18270e-72ad-419d-81ab` | 40, 12 | the same | 25,334 at 141.7 (`j-fd4de811-0a8e-480f-8592`) |

Prediction for 96 slots: requests per batch above 4 appear, mean fill rises well above 1,477, the small-request
TTFT falls from 9 s toward 3 to 4 s, throughput at 48 and 40 up by more than the 4% noise. If the diagnostic
shows another stop reason than `batch_is_full`, or fill does not move, the hypothesis is wrong.
Risk: more requests in a batch may need programs the prefill has not compiled, or more device memory for the
request table; a start-up failure would show that.

`j-0099080b-dcc0-484c-a623` and `j-bee6c34f-01ac-44a2-af12` were the same two runs with a quoting error in the
argument; deleted before start.

## 66. 2026-12-06 14:40 UTC: the batches are short because the queue is empty; latency is counted in ticks; every turn ships the whole context

Corrections first. Entry 65's request-slot hypothesis is wrong, and so is my first reading of the diagnostic
(I told the user 85% of the stops were "no device KV space"; `NO_TOKEN` here is the chunk budget, the prefill
device pool is at 0.19 to 0.32 full-token usage when batches are built).

**Slots.** Prefill `max_running_requests` 96 and 192 fail at compile: the RPA kernel
`RPAd-p256-b4-q1-k256-sw2048` prefetches a 16,384-byte page table per request slot into 1 MiB of SMEM
("allocation (size=1573888) would exceed memory (size=1048576) ... space=smem"), so the limit is 63 slots.
`j-b614a18c-2ead-4b52-b885` and `j-ad18270e-72ad-419d-81ab` failed; they and five same-config runs were
deleted and resubmitted with 56 slots (`j-f195922b-0fb6-441c-b1ab`, `j-42a38df3-47ef-4bbb-b80b`,
`j-ebe833ed-e160-4e69-816f`, `j-6d979b9e-a397-426c-816a`, `j-2e87887a-2410-4de9-9986`,
`j-079abe71-ad57-48f2-87ab`), still running.

**Results in (76 GB pool, concurrency 48, cap 16).**

| Job | Change | tok/s/chip | p90 interactivity | vs baseline mean |
|---|---|---|---|---|
| `j-39b8b5fc-9b80-4346-875c` | baseline | 27,219 | 115.2 | |
| `j-8f160f96-a4e0-4de6-933a` | baseline | 27,031 | 117.1 | |
| `j-d46d71ad-aba5-43a0-854a` | fill diagnostic only | 27,487 | 116.5 | |
| `j-716c2628-d912-4270-b6c6` | time stats only | 27,440 | 114.4 | |
| mean of the four | | 27,294 | 115.8 | spread 1.7% |
| `j-99a80b70-f515-466f-be1a` | chunk share from 1,024 tokens | 27,374 | 113.8 | +0.3%, -1.7%: no gain |

**Fill diagnostic, whole hour of `j-d46d71ad-aba5-43a0-854a`.** Of about 11,000 batches only 430 (4%) were
1,024 or more tokens short with a request left waiting, and most of those had exactly one request left. The
other short batches had nothing else to take. So the prefill is not short of batch capacity at concurrency 48;
the closed loop is: throughput = concurrency / turn latency, and the pipeline runs whatever has arrived.
Stop reasons among the 430: the one-chunked-request-per-batch rule about 330, chunk budget (`NO_TOKEN`) 45,
end of queue 19. Chunk sharing and more slots cannot move the curve; entries 64 and 65 are closed on that.

**Stage durations, `j-716c2628-d912-4270-b6c6`, 1,815 requests, medians.**

| Uncached tokens | n | bootstrap s | queue s | forward s | transfer per stage MB | slowest stage transfer s |
|---|---|---|---|---|---|---|
| under 1,024 | 492 | 1.81 | 0.26 | 4.92 | 387 | 2.19 |
| 1,024 to 4,096 | 853 | 1.90 | 0.34 | 5.52 | 456 | 2.71 |
| 4,096 to 16,384 | 220 | 2.03 | 0.60 | 6.65 | 396 | 4.32 |
| 16,384 to 65,536 | 63 | 2.04 | 0.54 | 7.23 | 188 | 2.52 |
| over 65,536 | 42 | 2.67 | 32.19 | 13.21 | 679 | 7.28 |

Decode: transfer_duration median 7.3 s (p90 28 s; it starts at pre-allocation, so it contains the prefill
forward), alloc wait 20 ms, queue under 1 ms. The decode runs 16 and holds 21 to 25 more in transfer.

Readings:
1. A request with under 1,024 new tokens is one batch, yet its forward takes 4.9 s = 15 ticks of 326 ms, and its
   bootstrap 1.8 s = 5 to 6 ticks (the bootstrap poll is an all-reduce over the pipeline ranks, once per
   scheduler iteration). Latency is counted in ticks, and every tick runs the 4,096-row program even for a
   217-token batch. Shorter ticks (smaller compiled shapes) attack bootstrap, queue and forward together:
   `j-9bb64e84-77e2-4b12-a5bb` and `j-6d979b9e-a397-426c-816a` test [1024, 2048, 4096].
2. Transfer bytes per stage are 4.14 MB per 1,000 input tokens with correlation 1.00 to input length and 0.17
   to uncached length: every turn ships the whole context, a mean of 155K tokens, about 5 GB over the eight
   stages, 8.2 TB in the hour (2.3 GB/s average), although 97% of it was shipped for the previous turn. The
   prefill's own counter agrees: `PD prefix gap (cumulative): reqs=5838, decode_miss=5838, decode_prefix_tokens=0`.
   The suffix-only protocol exists (`decode_prefix_len`, `tpu/base.py` `_handle_transfer`) and the decode has
   `disaggregation_decode_enable_radix_cache` on, so why the decode reports no prefix is the next question
   (code read in progress).

**Offload (write-back tree on both pods, cap 16).**

| Job | Concurrency | Pushes | tok/s/chip | p90 interactivity |
|---|---|---|---|---|
| `j-be801cbb-1d19-4f66-b69e` | 64 | off | 13,151 | 98.7 |
| `j-1219b6b8-57f1-455a-845b` | 64 | unbounded | 13,796 (+4.9%) | 70.1 (-29%) |
| `j-f1b7cb6f-e736-4688-b3c6` | 64 | unbounded, repeat | 13,341 (+1.4%) | 69.6 (-29%) |
| `j-c00857e3-1954-4a2c-982d` | 48 | unbounded | 18,869 | 74.5 |
| `j-6794d1f5-83dd-40b8-b5b9` | 56 | ahead 1,048,576 | 16,821 | 67.9 |

Unbounded pushes at 64: +1.4% to +4.9% throughput for 29% less interactivity; not a gain. The bounded runs at
64 (`j-20b1c9e6-b782-44ed-a9ba`, `j-925d410d-5492-4842-8918`) and the concurrency-48 baseline
(`j-0a39f4be-c623-484b-91bc`) are still running. Counters so far: the bound cuts pushes as intended (461
with 524,288 ahead against 1,443 unbounded at a comparable point).

**Local incident.** The VM (15 GB RAM, `/dev/shm` RAM-backed) ran low on memory and the harness stopped one
collector; moving logs to scratch then filled that disk. Old log directories are now a 71 MB archive under
`/mnt/disks/scratch/alisachen/gsclog-archive/`; nothing was lost.

## 67. 2026-12-06 16:00 UTC: smaller shapes and suffix-only transfer are not the levers; where the ticks go; 56 slots moves the point right

**Compile shapes [1024, 2048, 4096], concurrency 48, 76 GB:** `j-9bb64e84-77e2-4b12-a5bb` 27,439 at 114.4, TTFT
9.9 s, against the baseline mean 27,294 at 115.8 (+0.5%, -1.2%; spread 1.7%). The argument was applied. The tick
does not get shorter with fewer rows in the batch. Closed (second time, entry 17 was the first).
`j-6d979b9e-a397-426c-816a` (the same with 56 slots) failed at start and was deleted.

**Suffix-only transfer: not worth building.** Code read: the decode matches its cached prefix and allocates
only the suffix pages, but in the PP8 path the prefill still sends every page and the decode skips the prefix
bytes (`part_destination_blocks`, `dst_skip_bytes`); the prefill's `decode_miss` counter is 100% only because
the decode tree does not send the prefix report. Measured: for requests with under 4,096 new tokens the
slowest stage's transfer takes 2.5 to 2.9 s whether the stage ships 128 MB or 1,392 MB (1.4 s under 36 MB). The
transfer is not byte-limited, so sending fewer bytes would not shorten the latency.

**Where a one-batch request's ticks go (code read, tree `musespark-pd-prefill-wb`).**
- TPU forces `pp_async_batch_depth=1`; cross-rank votes (bootstrap, transfer release) return from the last
  rank through a FIFO applied 7 iterations later on every rank (`scheduler_pp_mixin.py`). Bootstrap: about
  7 ticks. Release after transfer: another 7.
- Forward: stage 7 finishes at about tick i+7 and every rank handles the result at i+8; that part is
  structural. `forward_duration` runs to the release of the transfer, so the 4.9 s contains the transfer wait.
- Transfer: the decode starts pulling when all eight stages have announced their share; each stage announces
  at its own result point, and the last rank's host runs 5 to 6 ticks behind rank 0 (it blocks on the token
  copy of the previous slot each iteration).
- Switches never tried here, both default off and absent from the recipe:
  `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE` (stages 0 to 6 register their share at launch, the last at its token
  copy: about 6 ticks of TTFT) and `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF` (point-to-point isend/irecv hand-off
  in place of the lockstep wave, port of vllm-torchtpu 2527; needs libtpu 0.0.50 and torch_tpu 0.2.0).

Runs, concurrency 48, cap 16, 76 GB, with time stats: `j-36374c3f-5861-4fb2-8fb8` (early close),
`j-a832f7c1-6894-4491-b229` (buffered hand-off), `j-c10f4625-692a-4bf8-9321` (both). All three started and
serve. Prediction: early close takes TTFT from about 10 s to about 8 s and throughput up about 8%; buffered
hand-off shortens the mean interval between batches below 326 ms. Wrong if TTFT and throughput stay inside
the 1.7% spread.

**Prefill `max_running_requests` 56 (was 32), 76 GB.**

| Job | Concurrency, cap | tok/s/chip | p90 interactivity | 32-slot point | throughput | interactivity |
|---|---|---|---|---|---|---|
| `j-2e87887a-2410-4de9-9986` | 32, 16 | 19,055 | 200.4 | 23,549 at 160.8 | -19.1% | +24.6% |
| `j-42a38df3-47ef-4bbb-b80b` | 40, 12 | 20,472 | 148.5 | 25,334 at 141.7 | -19.2% | +4.8% |
| `j-f195922b-0fb6-441c-b1ab` | 48, 16 | 19,992 | 214.8 | 27,294 at 115.8 | -26.8% | +85.5% |
| `j-ebe833ed-e160-4e69-816f` | 48, 16, share 1,024 | 20,226 | 180.4 | 27,294 at 115.8 | -25.9% | +55.8% |
| `j-079abe71-ad57-48f2-87ab` | 56, 16 | 17,622 | 159.7 | 24,123 at 103.7 | -27.0% | +54.0% |

Not what entry 65 predicted. With more slots the prefill gets slower (TTFT 29 s against 10 s at 48), fewer
requests sit in the decode, and the decode's speed per request rises. The two points at 48 lie right of the
shared curve's last point (23,635 at 158.1) and nothing dominates them, so `j-f195922b-0fb6-441c-b1ab` and
`j-ebe833ed-e160-4e69-816f` are tagged onto sheet `alisachen-muse-tpu7x-pd-pp8tp8-agentx-wbpf-mkv2dec-q4-run16-b`.
Why the prefill slows with 56 slots is not understood (micro-batch cap goes from 4 to 7 requests; cause unread).

**Offload, write-back tree, cap 16.**

| Job | Concurrency | Pushes | tok/s/chip | p90 interactivity | throughput | interactivity |
|---|---|---|---|---|---|---|
| `j-0a39f4be-c623-484b-91bc` | 48 | off | 20,525 | 78.9 | | |
| `j-c00857e3-1954-4a2c-982d` | 48 | unbounded | 18,869 | 74.5 | -8.1% | -5.6% |
| `j-be801cbb-1d19-4f66-b69e` | 64 | off | 13,151 | 98.7 | | |
| `j-20b1c9e6-b782-44ed-a9ba` | 64 | ahead 1,048,576 | 13,943 | 63.6 | +6.0% | -36% |
| `j-925d410d-5492-4842-8918` | 64 | ahead 524,288 | 13,904 | 72.0 | +5.7% | -27% |

The bound does what it was written for (856 pushes against 1,443) and throughput at 64 is above the criterion
of entry 63, but interactivity falls by a quarter to a third, so the point moves along the curve, not above it.
Not counted as a gain. Open: why the decode slows when it receives offloaded pages.

## 68. 2026-12-06 17:15 UTC: early close of the pipeline transfer: +4.8% at concurrency 48

Concurrency 48, cap 16, 76 GB, one hour each. Baseline = mean of four runs (entry 66), spread 1.7%.

| Job | Switch | tok/s/chip | p90 interactivity | mean TTFT | throughput | interactivity |
|---|---|---|---|---|---|---|
| mean of four | none | 27,294 | 115.8 | 10.0 s | | |
| `j-36374c3f-5861-4fb2-8fb8` | `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` | 28,610 | 113.5 | 8.4 s | +4.8% | -2.0% |
| `j-a832f7c1-6894-4491-b229` | `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1` | 26,978 | 119.1 | 11.4 s | -1.2% | +2.8% |
| `j-c10f4625-692a-4bf8-9321` | both | 27,591 | 113.8 | 10.2 s | +1.1% | -1.7% |

Prefill stage medians for requests under 4,096 new tokens, mid-run: forward (which includes the transfer wait)
3.22 s with early close and 3.35 s with both, against 4.9 to 5.5 s; bootstrap 1.6 to 1.7 s, unchanged.

Early close alone is outside the spread and the TTFT moved as predicted (10.0 to 8.4 s; predicted about 8).
Throughput rose less than predicted (+4.8% against about 8%). The buffered hand-off alone does nothing here and
the combination is worse than early close alone, which I cannot explain yet (TTFT back at 10.2 s although the
prefill-side forward was as short as with early close alone); one run each, so the combination needs the
repeat before it is read. `j-36374c3f-5861-4fb2-8fb8` is on the shared sheet (28,610 at 113.5 against the
sheet's 27,219 at 115.2).

Next: early close repeated at 48 twice and across the curve (52, 56, 44, 32 at cap 16; 40 and 48 at cap 12).

## 69. 2026-12-06 19:45 UTC: early close confirmed across the curve: +3% to +4.5% at most points

`SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` on the prefill, 76 GB, one hour each, against the 76 GB baselines
without the switch.

| Job | Concurrency / cap | tok/s/chip | p90 interactivity | mean TTFT | Baseline | throughput | interactivity |
|---|---|---|---|---|---|---|---|
| `j-36374c3f-5861-4fb2-8fb8` | 48 / 16 | 28,610 | 113.5 | 8.4 s | 27,294 at 115.8 | +4.8% | -2.0% |
| `j-d2ea37df-10f2-485f-a9c4` | 48 / 16 | 28,283 | 113.5 | 8.6 s | 27,294 at 115.8 | +3.6% | -2.0% |
| `j-a03edb7e-31df-481b-b5b5` | 48 / 16 | 28,321 | 114.3 | 9.0 s | 27,294 at 115.8 | +3.8% | -1.3% |
| `j-a98daa6e-4c25-4726-9f1e` | 44 / 16 | 27,006 | 120.8 | 7.0 s | 25,842 at 125.4 | +4.5% | -3.7% |
| `j-52e299fb-78fa-40d8-95fa` | 52 / 16 | 27,278 | 104.9 | 12.5 s | 26,860 at 111.0 | +1.6% | -5.5% |
| `j-e1a01523-b6ab-4a26-8824` | 56 / 16 | 24,859 | 102.0 | 20.7 s | 24,123 at 103.7 | +3.1% | -1.6% |
| `j-17d2502f-06f8-4bfd-8ca6` | 32 / 16 | 24,517 | 152.7 | 4.8 s | 23,549 at 160.8 | +4.1% | -5.0% |
| `j-39941aea-7306-45ce-b477` | 40 / 12 | 25,558 | 138.2 | 7.0 s | 25,334 at 141.7 | +0.9% | -2.5% |
| `j-160bfc56-8c2a-4568-a954` | 48 / 12 | 27,362 | 129.7 | 10.7 s | 26,276 at 131.0 | +4.1% | -1.0% |

Concurrency 48 over three runs: mean 28,405 at 113.8 (spread 1.2%) against 27,294 at 115.8 (spread 1.7%):
+4.1% throughput, -1.7% interactivity. The two distributions do not overlap. Throughput rises at every point;
interactivity drops 1% to 5.5% because more requests reach the decode per unit time. The single-run
baselines at 44, 52, 56, 32 and the cap-12 points carry about 2% noise each, so the per-point gains at 52 and
40/12 are within noise; the direction is uniform.

Peak of the curve is now 28,405 at 113.8; the gap to aggregated (43,552 at 115.5) goes 1.60x to 1.53x.

On the shared sheet (non-dominated): `j-a03edb7e-31df-481b-b5b5`, `j-a98daa6e-4c25-4726-9f1e`,
`j-160bfc56-8c2a-4568-a954`, `j-39941aea-7306-45ce-b477`, `j-17d2502f-06f8-4bfd-8ca6`.

Server logs were not tailed for this batch (local memory); bench logs only.

Next: make early close the recipe default; shorten the bootstrap vote (7 ticks).

## 70. 2026-12-07 00:30 UTC: decode coordinator threads and early parts on top of early close: no gain

Concurrency 48, cap 16, 76 GB, early close on (now the recipe default), one hour each.
Reference = early close alone, mean of three (entry 69).

| Job | Extra switch | tok/s/chip | p90 interactivity | mean TTFT | throughput | interactivity |
|---|---|---|---|---|---|---|
| mean of three | none | 28,405 | 113.8 | 8.7 s | | |
| `j-c6b829a4-6e92-4383-ba80` | decode `SGLANG_RAIDEN_PIPELINE_COORD_WORKERS=4` | 27,658 | 112.2 | 9.7 s | -2.6% | -1.4% |
| `j-297f2286-9de4-42d8-a7b3` | decode `SGLANG_RAIDEN_PIPELINE_COORD_WORKERS=8` | no result | | | | |
| `j-ab899fa3-d32c-489f-a49e` | `SGLANG_RAIDEN_PIPELINE_EARLY_PARTS=1` on both pods | crashed | | | | |
| `j-c5664a64-a11b-451c-ac81` | early parts + 4 coordinator threads | crashed | | | | |

- Four coordinator threads on the decode: slightly worse, outside the 1.2% spread. The transfer is not waiting
  on the decode's single coordinating thread. Closed.
- Eight threads: the servers became unreachable at 23:59 UTC, hours after the run should have ended, and the
  archived server logs hold the start-up only. Read as an infrastructure loss; not repeated, since four
  threads already answer the question.
- Early parts: the prefill dies a few minutes into the run with `Remote Controller Server execution failed:
  Only an empty producer registration may complete before the request block snapshot is claimed`. Early parts
  and early close do not combine in this tree (or not with the submission-tree decode). Closed.

Next: measure where the 1.6 s bootstrap goes, per rank (`SGLANG_PP_BOOTSTRAP_DIAG`, commit `0648de63ae`):
arrival to local readiness (the handshake with the decode), to the merged vote, to consensus.
`j-221f244a-9f24-488b-8e93`, 20 minutes.

Update to entry 47 (2026-12-07 03:40 UTC): the owner asked for the SP + TP megakernel prefill run again
(1P:1D first, for stability). `repro/submktp.sh 48 16 3600 sptp` submitted as `j-b93926af-71fa-4b4c-95d4`.
The restriction of 2026-12-03 is lifted for this run.

## 71. 2026-12-07 05:00 UTC: first-stage bootstrap moves along the curve; decode write-back is worse; 16 GiB premapped pool is OOM-killed

Bootstrap diagnostic (`j-221f244a-9f24-488b-8e93`): on every PP rank the request is locally ready at arrival
and then waits exactly 7 iterations (median 1.4 to 1.6 s) for the ring consensus. First-stage admission
(`SGLANG_PP_PD_FIRST_STAGE_BOOTSTRAP`, commit `aa416fa8bf`, local) admits in the vote iteration on every rank.

All runs 76 GB, early close on, 1 h, cap 16.

| Run | Change | Concurrency | tput/chip | p90 inter. | Reference | Gain tput | Gain inter. |
|---|---|---|---|---|---|---|---|
| `j-9c730190-fd47-4f69-9539` | first-stage bootstrap | 48 | 28,706 | 110.8 | 28,405 @ 113.8 | +1.1% | -2.6% |
| `j-383c9ec7-e713-4fdf-ae5b` | first-stage bootstrap | 32 | 24,901 | 148.2 | 24,517 @ 152.7 | +1.6% | -2.9% |
| `j-9b61fff7-88e8-440f-bb9e` | decode `hicache_write_policy=write_back` | 52 | 24,895 | 82.0 | 27,278 @ 104.9 | -8.7% | -21.8% |

- First-stage bootstrap: TTFT 8.7 s to 8.3 s at concurrency 48, 1 to 2% more throughput, 3% less interactivity.
  The decode is the limit, so requests that arrive earlier only fill it more. A move along the curve, not a
  lift. Not made default; the two other runs (`j-ed53b189-2e5a-4e83-928e`, `j-f94788f8-c036-492c-b6cb`) were
  preempted again at about 04:15 UTC and are rerunning.
- Decode write-back (DECODE.md run 2): clearly worse on both axes. Closed.
- Decode premapped pool 16 GiB (DECODE.md run 1), `j-01e7a316-5d1c-42b9-8d17`: the decode `sglang-server`
  container was OOMKilled (exit 137) 57 minutes into the 60 minute run; 10% of requests failed. Partial
  numbers before the kill: p90 inter-token 9.14 ms, mean TTFT 13.0 s (reference 12.5 s), no visible gain.
  Rerun with 8 GiB as `j-b65524d4-bffc-4166-9221`.
- `TPU_VMODULE=""` (DECODE.md run 3): `j-0f503a26-d1bd-4347-909a` and its retry `j-dcb9b734-e0e1-49fe-859c`
  both went through a node scale-down and retry, after which the bench could not reach the servers. Two of two
  with no result; cause not separated from the node churn. Not retried again.
- SP + TP megakernel prefill `j-b93926af-71fa-4b4c-95d4`: servers up after one preemption, bench started
  04:56 UTC.

## 72. 2026-12-07 07:10 UTC: what bounds the expert `gmm_v2` and the global attention kernel, from xprof and timing-only ablations

Question from the owner: prove with a trace what bounds the experts (entry 38 only quoted a code comment,
"VPU-bound on the per-gm-tile dequant"), and look inside the attention time. Worktree
`/mnt/disks/scratch/alisachen/sglang-pf-trace` (branch `musespark-pf-trace` on the serving prefill tree
`aa416fa8bf`, five local commits, saved as `repro/prefill-tree.trace-ablations.patch`). Benches as entries 38 and
44, 8 ranks of one gsc host, median over ranks, 4096-token chunk. Helpers: `repro/gmmbench.sh` with `GMM_TREE`,
`repro/rpabench_t.sh` (tree from `PF_TREE`), xplane readers `repro/xplane_inspect.py` and `repro/xplane_ops.py`.

### What xprof resolves

Baselines captured with `--xprof-dir` (`j-3928d835-22b4-4108-ab83` experts, `j-58eff41c-685a-411d-a6ac` global
attention, `j-33c10b58-8931-460f-a69c` window attention).

| kernel | xprof device time per call | bench wall per call | rest of the wall |
|---|---|---|---|
| `gmm_v2` gmm1 (skew0.5) | 4.461 ms | 4.378 ms | none: the kernel is 100% of its module |
| `gmm_v2` gmm2 (skew0.5) | 2.343 ms | 2.349 ms | none |
| `RPAm-p256-b1-q256-k768-tr-spq-nm` (global, 172K) | 55.97 ms | 60.45 ms | 0.84 ms other ops of the module (schedule 0.50), the rest is the bench's scalar read-back and dispatch |
| `RPAm-p256-b1-q128-k512-sw2048-tr-spq-nm` (window 2048) | 1.259 ms | 4.68 ms | same bench overhead; module 1.63 ms |

- A Pallas kernel is one event on the `XLA Ops` line. The lines `Pallas Primitives`, `TC Overlay` and
  `Scalar Unit` exist in the plane and hold 0 events; `counters_0` holds 94,039 hardware counters with one sample
  each for the whole capture. So xprof gives the kernel's device time and the gaps between ops, and nothing inside
  the kernel (no DMA, MXU or VPU split).
- Everything inside a kernel below is therefore a timing-only ablation (results wrong by construction), gated
  by `SGLANG_TPU_GMM_ABLATE` / `SGLANG_TPU_RPA_ABLATE`. The variants were timed by wall only (no xprof); for the
  experts wall equals device time, for the attention wall is device time plus a constant 4.5 ms.

### A. Experts: the dequant claim is refuted; half is the weight stream at HBM bandwidth

ms per call, 256 experts, tiles (192, 4096, 2048); `uniform` is 128 rows per expert and exactly 256 gm tiles.

| job | variant | gmm1 uniform | gmm2 uniform | gmm1 skew0.5 | gmm2 skew0.5 | gmm1 uniform vs base |
|---|---|---|---|---|---|---|
| `j-3928d835-22b4-4108-ab83` | base | 3.782 | 2.034 | 4.378 | 2.349 | |
| `j-379c7e46-6e3d-4ab8-b9f3` | `noscale`: fp4 cast to bf16, no scale loads, no multiply | 3.694 | 1.982 | 4.284 | 2.300 | -2.3% |
| `j-cd67e1a3-2284-4316-8948` | `const`: no cast, no scale (row 0 broadcast over K) | 3.679 | 1.990 | 4.264 | 2.300 | -2.7% |
| `j-1b192970-faaa-4fa2-89fd` | `mm8`: 8 lhs rows into the matmul instead of 192 | 3.417 | 1.873 | 3.973 | 2.162 | -9.7% |
| `j-a97dfdf1-f9e2-4e44-859f` | `k2048`: first 2048 of 4096 K rows dequantized and multiplied | 2.319 | 1.454 | 2.676 | 1.615 | -38.7% |
| `j-e0c542a5-bb6b-403a-ad49` | `k1024` | 1.986 | 1.248 | 2.176 | 1.339 | -47.5% |
| `j-3e59ad20-18cb-43c1-ba0a` | `k256` | 1.905 | 1.115 | 2.016 | 1.204 | -49.6% |
| `j-fabc470c-4a2a-4b45-bd8e` | `stream`: tile fetched and read (max over the packed words), no dequant, no matmul | 1.896 | 1.105 | 1.998 | 1.187 | -49.9% |

Not usable: `nomm` (dequant, sum instead of matmul, `j-d9f3f51d-5406-47e2-ad69`) does not compile (the
dequantized tile is spilled: 107.7M of 63.9M VMEM); the first `stream` (`j-ef3891a3-e96d-49c5-916d`) failed on an
unsigned reduction.

us per gm tile (uniform, per call / 256):

| component | gmm1 | share | gmm2 | share | how measured |
|---|---|---|---|---|---|
| weight stream, read and store (`stream`) | 7.41 | 50% | 4.32 | 54% | measured |
| dequant: cast + scale (`base - const`) | 0.40 | 2.7% | 0.17 | 2.2% | measured; a lower bound if the broadcast is not free, `noscale` agrees |
| part that depends on the lhs rows (`base - mm8`) | 1.43 | 9.7% | 0.63 | 7.9% | measured |
| rest: depends on the K rows of weights fed to the matmul | 5.53 | 37% | 2.83 | 36% | by difference |
| total | 14.77 | | 7.95 | | |

- "VPU-bound on the dequant" is refuted: removing the cast and the scale saves 2% to 3%.
- The stream is bound by HBM bandwidth. Bytes per gmm1 call: 4.29 GB of fp4 weights, 1.07 GB of group-16
  scales, 0.27 GB lhs, 0.27 GB output = 5.9 GB in 1.896 ms = 3.1 TB/s; gmm2 3.22 GB in 1.105 ms = 2.9 TB/s,
  against 3.5 TB/s. Entry 38's "1.4 TB/s, so not HBM" divided by the whole call. (Inferred from bytes / time:
  the DMA wait and the VMEM reads of the `stream` variant are not separated.)
- The other half grows with the K rows of weights that reach the MXU, not with the lhs rows and not with the
  dequant: +0.009 / +0.090 / +0.423 / +1.886 ms over the stream floor at K = 256 / 1024 / 2048 / 4096 (gmm1).
  Faster than linear in K, which fits a matmul that overlaps the stream until it outlasts it; the two readings
  (overlap, or a tile too large for the registers) are not separated.
- Floor if only the stream remained: 3.0 ms per layer (uniform) against 5.8 ms, 1.9x.

### B. Global attention: compute-bound; the "empty loop" was DMA wait that the compute hides

ms per call at 172K context (224 key tiles x 16 query blocks = 3,584 grid steps, 128 compute blocks per step).

| job | variant | ms | vs base |
|---|---|---|---|
| `j-58eff41c-685a-411d-a6ac` | base | 60.45 | |
| `j-f25e9b17-ec15-41cc-b607` | `empty` (entry 44) | 15.62 | -74.2% |
| `j-ffb7e472-4695-4fb7-a6d4` | `empty,nokv`: cached K/V pages neither copied nor waited for | 13.71 | -77.3% |
| `j-18559ba1-9836-4ba3-91ad` | `empty,noq`: q block copied once per query block, not on each of its 224 key steps | 6.91 | -88.6% |
| `j-2ec1dbdf-ab71-4006-aa38` | `empty,nokv,noq` | 5.10 | -91.6% |
| `j-563fe73b-3205-4092-98d2` | `noq`, full compute (30K / 172K / 580K: 12.93 / 60.56 / 197.43) | 60.56 | +0.2% |
| `j-7ddf8101-ac21-450e-8d19` | `nokv,noq`, full compute | 60.61 | +0.3% |
| `j-b7f7744b-3495-462f-bf34` | `nokv,noq,qk`: no QK matmul | 37.94 | -37.2% |
| `j-865407f9-a2c3-49ad-b538` | `nokv,noq,qkhd16`: QK over 16 of 64 head dims (a quarter of the multiplies, same scores popped) | 60.57 | +0.2% |
| `j-4aad003c-8b71-48a4-b9e1` | `nokv,noq,exp`: no exponential | 55.81 | -7.7% |
| `j-38d6d829-764c-4a6d-8e48` | `nokv,noq,pv8`: PV with 8 output rows instead of 72 | 55.61 | -8.3% |

Not usable as attribution: `qk8` (`j-a1672610-e4c9-4a90-b5c5`, 73.94 ms) and `pv` (`j-3f3ebd7e-4f15-44d6-8387`,
129.69 ms) replace the matmul by vector copies or a sum that cost more than the matmul; `qkbf`
(`j-9802e3e7-dd3c-426e-b8cc`, 255.14 ms, QK on bf16 operands) is 4.2x slower overall but includes the casts of K
and Q^T in every block, so it does not isolate fp8 against bf16.

- Entry 44's "25% of the kernel is its empty loop" is wrong as a cost. With the compute removed the kernel waits
  for its DMAs: the q block (re-fetched on every key step although Q^T is rebuilt once per query block) 8.7 ms,
  the K/V pages 1.9 ms; 5.1 ms remain, of which 4.5 ms are outside the kernel (wall minus device time), so loop
  control is about 0.6 ms. With the compute in place, removing both DMAs changes nothing (60.61 against 60.45):
  the copies run under the compute. The kernel is compute-bound, and fetching q once per block is not a gain.
- QK is 22.7 ms (37%) and does not depend on the number of multiplies: a quarter of the contraction costs the
  same. It is bound by producing the scores, 768 x 256 f32 per block, 9.0e10 per call, 4.0e12 per s. The known
  limit applies: 16-bit pops are rejected (`'tpu.matmul' op Expected matmul acc to be 32-bit`).
- exp is 4.8 ms (8%); the 64 of 72 PV output rows are 5.0 ms (8%).
- About 23 ms of the 56 ms kernel is not attributed by these runs (60.6 - 22.7 QK - 4.8 exp - 5.6 PV rows - 4.5
  outside the kernel). Candidates, not separated: the f32 to bf16 cast of every score tile, feeding the
  probabilities to PV as an operand, the mask on boundary tiles, the accumulator. Next runs when cdk is back:
  `nokv,noq,qk,exp,pv8` (the floor without DMA), and a variant per candidate.
- Window attention: the kernel is 1.26 ms of device time; the 4.68 ms wall of the bench is mostly the bench's
  own read-back. Nothing finer from xprof.

### What it points to

| change | bound | basis |
|---|---|---|
| experts: feed the MXU the stored codes and scale after the dot (upstream fused-RS `qblock_small_m`: "e4m3 codes, scale after each dot"), needs block-256 scales | up to the K-dependent 36% plus the 3% dequant, about 19 of 48.5 ms per tick; floor is the stream | A; not implemented, numerics change with the requant |
| experts: block-256 scales instead of group-16 | scales are 18% of the streamed bytes: about -17% of the stream, 8% of the experts | A, bytes; inferred |
| attention: scores popped narrower than f32, or the cast fused into the pop | up to 22.7 ms of 60.5 per call plus part of the unattributed 23 ms | B; needs compiler support |

State: the application default credentials expired during the last batch (`invalid_rapt`), so cdk and kubectl
stopped; the last four results were read from the jobs' output files in the bucket. The cdk records of
`j-865407f9-a2c3-49ad-b538`, `j-4aad003c-8b71-48a4-b9e1`, `j-3f3ebd7e-4f15-44d6-8387`,
`j-38d6d829-764c-4a6d-8e48` are not deleted yet (their pods have finished). All other jobs of this entry are
deleted.

## 73. 2026-12-07 07:40 UTC: SP + TP prefill in P/D is 30% under PP8; premapped 8 GiB no gain; PP stage program v0; first direct reading of the prefill's device idle

**Serving** (76 GB, early close, cap 16, 1 h):

| Run | Change | Concurrency | tput/chip | p90 inter. | TTFT | Reference | Gain tput | Gain inter. |
|---|---|---|---|---|---|---|---|---|
| `j-b93926af-71fa-4b4c-95d4` | SP + TP megakernel prefill (submission tree), 1P:1D | 48 | 19,908 | 117.5 | 21.1 s | 28,405 @ 113.8, 8.7 s | -29.9% | +3.3% |
| `j-b65524d4-bffc-4166-9221` | decode premapped pool 8 GiB | 52 | 27,073 | 102.0 | 12.4 s | 27,278 @ 104.9, 12.5 s | -0.8% | -2.8% |
| `j-ed53b189-2e5a-4e83-928e` | first-stage bootstrap | 48 | 28,664 | 109.6 | 8.2 s | 28,405 @ 113.8, 8.7 s | +0.9% | -3.7% |

- SP + TP prefill ran the hour without an error, so it is stable, but it is the tighter bottleneck: no case
  for 1P:2D. Cause not analysed. This is the submission tree's program, not the one merged to main in #2575.
- Premapped pool: 16 GiB was OOM-killed [71], 8 GiB gives nothing. All three decode runs of DECODE.md section 10
  are closed without a gain.
- First-stage bootstrap: second run at 48 agrees with the first. A move along the curve.

**PP stage prefill program, v0** (branch `musespark-pp-prefill-mk` on upstream main, worktree
`/mnt/disks/scratch/alisachen/sglang-pp-mk`, commits `95fb0541c1`, `be2136e1db`, local). One device, 8 layers
(2 global), 4096 rows, random weights; bench `test/manual/tpu/bench_muse_pp_stage.py`, helper
`repro/ppmkbench.sh`. Numerics not checked. `j-aa7b3faf-a14d-4f75-87ac`: 89.3 / 219.4 / 515.8 ms per step at
context 0 / 172K / 580K (median of 8 ranks). xprof of one step at 172K (`j-844e3bd5-2627-4233-8112`, 218.1 ms,
ops sum to the module time): global attention 127.2 ms (58.3%, 2 calls), expert gmm 26.5 + 13.7 ms (18.4%),
window attention 11.4 ms (5.2%), about 1,900 XLA ops 39 ms (18%). Upstream main does not run in the
`muse-disagg` image (JAX 0.10.2; `j-7e3954a0-49d5-4905-bf8e` failed on `tpu_info`); two shared files carry a
0.10-only shim. `transposed_tri` is 2.5x slower at tp 1; sptp's 1024:1024 blocks need 118 of 64 MiB VMEM.
Not comparable with the 246 ms serving tick (different harness and layer count).

**Prefill device idle, measured** (`repro/pfdev.py` on 18 s of the prefill pod's launch log,
`j-f94788f8-c036-492c-b6cb`, 44 lanes, 59 ticks, 3.24 ticks per s): devices busy 78% to 86%. Per tick each
device runs one stage forward (117 to 138 ms median) and two `tt_jit_call_custom_kernel` programs (53 to 60 ms;
taken to be the global attention by time and count, not by name; the last stage differs). Idle: gaps under 5 ms
0.2% to 0.3% (3 to 4 programs queued ahead at launch); gaps of 5 to 200 ms 1.9% on the first stage, 3.9% to
7.7% on the others; three gaps over 200 ms shared by all devices, about 14%. The 1.31x lockstep loss of entry
33 was a model output; skill rules 32 to 39 record how it came to be reported as a measurement.

**Decode host side** (`SGLANG_SCHED_STAGE_LOG`, musesub2 `2e14dd4b4b`; `j-0936ac9e-3cfe-4aae-a515`, a few
10 s windows under load, the archive keeps only the last minute): scheduler thread 83% to 89% on CPU; run_batch
33% to 40%, process_batch_result 25% to 34%, get_next_batch 6% to 19%, process_queue 8% to 12%. Per-iteration
log (`SGLANG_SCHED_ITER_LOG`, `9ba3657190`) is running in `j-d978ff8d-1e3e-417d-9689`.

## 74. 2026-12-07 10:45 UTC: PP stage program v1 (Phase 1 fusion): 219.5 to 203.2 ms at 172K, half of the plan's estimate; attention's unattributed 23 ms is the PV input

Round A of the owner's kernel plan ran as four parallel tracks on the v0 stage program (8 layers, 2 global, 4,096
rows, one device, random weights; `test/manual/tpu/bench_muse_pp_stage.py`), each with its expectation written
before the run and an xprof after it. Round B merged them. All numbers are medians over 8 ranks, wall ms per step.

| Track | Change | Plan expected | Measured at 172K | Why short |
|---|---|---|---|---|
| 1 | attention front end as Pallas (`pp_norm_quant`, `pp_qkvg_dot`), prepared Q layout | 10 to 14 ms | 6.6 ms (`j-03ebffcf-03f9-4790-9f6f` to `j-05a5a176-ffc3-4e73-9a48`) | v0's front end was 15 ms in all; the wqkvg dot has a 4.2 ms MXU floor |
| 2 | post-attention as Pallas (`pp_ogate`, `pp_oproj`, `pp_pool`) | 8 to 12 ms | 4.9 ms (`j-9cc84c6b-bf2c-42ad-bf32` to `j-f88d2f2e-1588-4584-9acf`) | the segment was 11.5 ms; the new kernels take 6.6 |
| 3 | MoE combine as Pallas (`pp_post_combine`), expert tile_m 192 | 12 to 16 ms | 4.0 ms (`j-74bbe077-ae23-4af1-9905` to `j-46ac57b7-86ad-4233-9a7c`) | the removable glue was 9.7 ms; the 268 MB gathers cost 0.35 ms per layer each |

v1 = all three (`build_forward(fused=("qkvg","postattn","pool","combine","tiles"))`, v0 still the default;
commit `e6977f7495` on `musespark-pp-prefill-mk`, local):

| Context | v0 `j-428ef6b2-1041-4581-969e` | v1 `j-96739268-f070-4e41-87e5` | Saved | Gain |
|---|---|---|---|---|
| 0 | 89.63 | 73.51 | 16.1 | 1.22x |
| 172K | 219.53 | 203.24 | 16.3 | 1.08x |
| 580K | 516.20 | 499.44 | 16.8 | 1.03x |

The savings add (expected 203.5 +- 1.5 if additive). The plan's Phase 1 target of 179 to 184 ms rested on op
counts and bytes moved; in the xprof those ops were cheap. v1 at 172K (module 201.96 ms, 525 ops, was 1,922):
global attention 127.04 (62.9%), gmm1 + gmm2 38.31 (19.0%, weight-stream bound about 14.7), window attention
11.36, qkvg kernels 7.93 (bound about 4.6), o proj + o gate 5.12, pool + combine 3.05, row gathers 5.09, other
XLA about 4.0. Remaining numerics-preserving headroom: ceiling about 13 ms, realistically 4 to 6.

Numerics: `--check` (new, against an f32 reference, upstream tolerances) passes on 8 of 8 ranks for v0
(`j-6aadd1c2-953b-4915-971c`) and v1 (`j-be52271e-627e-4a24-a185`, 4.62 / 3.77 / 3.38% per layer against v0's
4.60 / 3.75 / 3.38%). With random weights the gate sees layout and indexing errors, not rounding: the reference
itself moves 4.4% for a 1e-3 input change. A recompile of the same torch op reuses the first executable even
after the cache is cleared; the A/B now uses separate ops and raises if an arm was not traced.

**Global attention, the 23 ms left open in entry 72** (Track 0, 172K, 60.45 ms wall, 56.10 device): feeding the
probabilities into the PV matmul 24.2 ms (linear in keys: 9.32 / 18.27 / 30.48 at 96 / 384 / 768 keys); QK score
pops 22.5 to 24.6; exp 4.8; PV output rows 5.0 to 7.6; V cast + accumulator read + store 1.0 together; score cast
0.3 or less; boundary mask under 0.1. Parts sum to about 65, so about 7% overlap. Avoidable without the pop and
exp limits: 1.0 ms per call. With pops free the P feed still leaves about 26 of 56 ms, so the three-part rewrite
is bounded at about -23% (inferred).

Corrections to the plan's assumptions: a layer's wqkvg at tp 1 is 151 MB, not 18.9 MB, so it is streamed; the
prepared Q path does take 16 KV heads; `transposed_tri` and sptp's 1024:1024 blocks stay off (entry 73).

Next (running): expert Phase 2 timing probes (first batch: 3-D scales gmm1 -4.2%, gmm2 -2.2%, same arithmetic;
tile_n 1024 and tile_k 2048 slower). Not started: the compile-only probe of the three-part attention rewrite
needs Anvil.

## 75. 2026-12-07 11:30 UTC: measured slopes (prefill tick, decode step); decode host cache off is worse; PP stage program v2 at 183.4 ms and ahead of sptp per device-time; expert Phase 2 is already in the program

**Serving, 48 lanes unless noted, cap 16, 76 GB pool, early close, 1 h.** Gains against the mean of the two
baselines (28,202 at 112.2, TTFT 8.7 s); 52 lanes against 27,278 at 104.9.

| Run | Change | tput/chip | p90 inter. | TTFT | Gain tput | Gain inter. |
|---|---|---|---|---|---|---|
| `j-5b295e92-75a4-4850-9a70` | baseline A | 28,323 | 112.3 | 8.6 s | | |
| `j-de61394e-90d3-4ae1-bcfe` | baseline B | 28,080 | 112.0 | 8.8 s | | |
| `j-765e4281-8adb-4142-81f6` | prefill tick +25 ms (`SGLANG_PP_TICK_DELAY_MS`) | 28,051 | 112.8 | 9.2 s | -0.5% | +0.6% |
| `j-fa3a2dae-22c8-49c0-887e` | prefill tick +50 ms | 27,775 | 113.3 | 9.8 s | -1.5% | +1.0% |
| `j-65b7aa42-6c8a-47f2-bed1` | decode host sleep 4 ms per step (`SGLANG_DECODE_STEP_DELAY_MS`) | 27,928 | 108.8 | 8.8 s | -1.0% | -3.0% |
| `j-8e0b1a94-43c2-47b5-a9a3` | decode host sleep 8 ms per step | 27,897 | 113.8 | 8.7 s | -1.1% | +1.5% |
| `j-216993ed-b8ba-496f-9600` | decode `enable_hierarchical_cache=false` | 27,047 | 95.2 | 9.4 s | -4.1% | -15.1% |
| `j-abb84b65-a038-40b2-a798` | the same, 52 lanes | 24,748 | 82.7 | 14.4 s | -9.3% | -21.2% |
| `j-f94788f8-c036-492c-b6cb` | first-stage bootstrap, 44 lanes (ref 27,006 at 120.8, 7.0 s) | 27,719 | 121.7 | 6.0 s | +2.6% | +0.7% |

- **Prefill tick slope (measured):** about -0.03% throughput and +22 ms TTFT per ms of tick; two points, roughly
  linear. Identical baselines differ by 0.9% in throughput; p90 interactivity of single runs moves about 3%
  (the 4 ms and 8 ms sleeps disagree in sign).
- **The decode's steady step is device-bound (measured).** From the sampled per-iteration log at the cap: the
  8.3 ms sleep is absorbed, the wait for the result falls from 9.8 to 2.2 ms and the iteration stays at 25.3 ms
  mean (baselines 25.7 and 26.3; medians 21.5 to 23.1). The scheduler thread's 83% to 89% CPU reported in entry
  73 is polling while it waits, not work; the "host is close to the device step" reading was wrong. What is
  left on the decode is the batch-change steps (mean minus median, about 3 ms) and the megakernel.
- **Decode host cache off: closed.** Queue processing and batch forming rise to about 6.5 ms per iteration each.
  With write-back, premapped pool and `TPU_VMODULE` that makes four zero-code decode experiments without a gain.
- `j-57f08228-1da7-4e65-b14e` (SP + TP at 24 running) failed at start: the branch has configs for 32 only.
- The recipe-side log capture (`MUSE_DIAG_LOG`) was first added to the wrong start script (the runs use the
  owner-launcher path); fixed, and these runs were sampled instead (40 s every 4 minutes).

**PP stage program v2** (branch `musespark-pp-prefill-mk`, `ec97c0ec2e`, `f47b3532a0`, local): v1 + `guardkv` +
`winblk` + `scale3d`. Per 8-layer step, 4,096 rows, median of 8 ranks:

| Context | v0 as built | v0 + serving attention (`j-31390dda-0318-40c3-a2a9`) | v1 | v2 (`j-68b8b6f2-5ecb-4c3d-bc87`) |
|---|---|---|---|---|
| 0 | 89.63 | 88.46 | 73.51 | 71.92 |
| 172K | 219.53 | 199.78 | 203.24 | 183.39 |
| 580K | 516.20 | 460.92 | 499.44 | 444.21 |

- `guardkv` is a correction, not an optimization: the serving tree's attention kernel skips the new-KV fetch
  unconditionally, upstream made it opt-in, so v0 and v1 were 16.7 ms slow against the serving PP8 path. Against
  the fair baseline the fusion is worth 16.4 ms (8.2% at 172K).
- `winblk` 128:512 for window layers: -4.5 ms (1.89 to 1.22 ms per call). `scale3d`: about 0 at stage level.
- v2 xprof at 172K (`j-aab258a3-6402-4f14-b286`, 182.3 ms, 515 ops): global attention 112.1, gmm 37.8 (bound
  about 14.7), window attention 7.3, qkvg 7.9 (4.6), o proj + gate 5.1 (2.7), row gathers 5.2, pool + combine
  3.0, other XLA 3.8. Stop rule reached: every remaining numerics-preserving item is under about 1.5 ms;
  ceiling roughly 170 ms. `--check` passes (`j-c7830bed-e45d-4105-b418`).

**Against the aggregated engine's prefill (sptp), same tree and image**, device-us per token for 62 layers:

| Context | sptp 8,192 rows (`j-dae7c264-ca70-4f56-8594`) | sptp 4,096 rows (`j-d69c407a-c245-4cdd-aeb2`) | PP v0 | PP v1 | PP v2 |
|---|---|---|---|---|---|
| 0 | 253 | 285 | 170 | 139 | 136 |
| 172K | 475 | 507 | 415 | 385 | 347 |
| 580K | 984 | 1,021 | 977 | 945 | 841 |

PP was ahead of sptp at v0 already; v2 needs 27% less device time at 172K. These are full-batch kernel numbers:
PP leaves out hand-off waits, empty pipeline time and partial batches (45% mean fill in the baseline's batch
trace). The serving gap to aggregated is pipeline utilisation and the chip split, not kernel time.

**Expert Phase 2 (Track 4): nothing to take.** The stage program already runs block-256 fp4 experts with the
codes straight into the dot and the block scale after it. Per layer (xprof): without the block dots 1.61 / 0.96
ms (gmm1 / gmm2), dots for the first half of K +0.38 / +0.25, second half +1.05 / +0.43, of which the scale
multiply 0.60 / 0.17. Probes: 3-D scales -4.2% / -2.2% (bit-identical); codes cast to e4m3 0%; tile_n 1024 and
tile_k 2048 slower; f32 scales +58%; folded scales (numerics change) -6% / -3%. Per 8 layers: stream bound 14.8
ms, no-dot floor 20.6, today 37.1.

**Serving is not the microbench on experts.** The PP8 serving path runs group-16 experts (48.5 ms per tick) and
bf16 dense; the stage program runs block-256 experts (38 ms) and e4m3 dense, the layouts the aggregated prefill
and the P/D decode already serve. Wiring the program into serving therefore changes the prefill's numerics; it
is in progress on branch `musespark-pd-prefill-wb-ppstage` behind a switch.

## 76. 2026-12-07 13:10 UTC — eleven runs lost to a bench-script syntax error; resubmitted

**What happened (measured, bench logs of all eleven jobs).** Between about 11:20 and 11:59 UTC the shared recipe
`musespark-pd-agentx.jsonnet` carried a fixed-prompt sanity step written as a here-document. The recipe's `fill()`
re-indents script lines, so the terminator never matched and the bench container died with
`syntax error: unexpected end of file` before sending any request. Every job rendered in that window failed at bench
start, after the servers had loaded: the seven SP+TP runs (`j-b219a890-2fd6-453e-9916`, `j-f08c1e56-c0c3-4d5b-ae07`,
`j-baa63c9e-76d7-4068-a151`, `j-fa5cc683-c4ed-4aa1-bcfd`, `j-04606ed2-a06d-4c86-8771`, `j-260911d3-22dc-45bc-b38f`,
`j-d38ec5aa-d5fd-44f7-804b`) and the four prefill-idle runs (`j-68bbf8dc-8207-49e0-8c9b`,
`j-85805f29-35b0-4a60-819e`, `j-a5d5a2c6-9558-485a-bbf2`, `j-4c590a74-e135-4c4f-a963`). No data came out of them.
The one useful observation: the 2P:4D layout (three 2-pod child jobs) was admitted and the router listed the six
backends with the intended roles, so the layout itself is not what failed.

**Resubmitted with identical commands (13:02–13:06 UTC).** SP+TP with transfer limit 12: `j-d0e4a536-2e51-4419-b99e`
(48 lanes), `j-df90ad91-af42-4c14-87af` (52), `j-b9704e7e-92c0-48ba-9e11` (56); 2P:4D with the limit:
`j-e12e8c80-544b-4673-896a` (144), `j-8274fa45-c8a4-468b-b53f` (192); 2P:4D without: `j-c61db9c6-8c21-4a67-aeec`
(144), `j-b04fb396-f580-46be-8781` (192). Prefill-idle: baseline `j-a71a01b2-28de-41b8-a258`, hardened first-stage
bootstrap `j-7085fe12-d287-41aa-9daf` (48), `j-108acadd-291e-42c0-880e` (52), `j-eff802a1-c06e-4dd5-818a` (56).

**Second defect in the same step.** In the stage-program A/B (`j-33145872-bf1e-4c29-94ee` off,
`j-a42ef7e9-3dad-48c7-b567` and `j-e1b54a6b-8e80-44fb-986b` on) the sanity step ran but raised
`KeyError: 'VLLM_URL'` (shell variable, not exported), so these three runs carry **no** real-weight output check;
their numbers are performance only. Fixed in the recipe for later runs.

**Rule taken.** A change to the shared recipe is rendered and the bench script syntax-checked (`bash -n` on the
rendered script) before any other job is submitted from it; forks edit a copy of the recipe, not the shared one.

## 77. 2026-12-07 15:25 UTC — PP stage program in serving: A/B and real-weight output check; bootstrap closed

**Stage program wired into the PP8 serving prefill** (branch `musespark-pd-prefill-wb-ppstage`, switch
`SGLANG_TPU_MUSE_PP_STAGE_PROGRAM=1`, v1 kernels; local). One hour, 48 lanes, cap 16, 76 GB, early close (measured):

| Run | Switch | tput/chip | Gain | p90 interactivity | Gain | mean TTFT | Gain |
|---|---|---|---|---|---|---|---|
| `j-33145872-bf1e-4c29-94ee` | off | 28,363 | | 111.5 | | 8.8 s | |
| `j-a42ef7e9-3dad-48c7-b567` | on | 28,669 | +1.1% | 105.1 | -5.7% | 7.8 s | -1.0 s |
| `j-e1b54a6b-8e80-44fb-986b` | on | 28,730 | +1.3% | 106.5 | -4.5% | 7.7 s | -1.1 s |

Prefill launch log, 30-minute steady window (off against the first on-run): new tokens/s 8,503 -> 8,964 (+5.4%),
device time per new token 106 -> 99 µs (-6.7%). Expected from the tick slope: +0.5% to +0.8% throughput and 0.35 to
0.6 s of TTFT; measured is above that, consistent with the serving per-layer path being slower than the microbench
v0. The point moves along the curve (decode fills), it does not lift it. Not tagged onto the dashboard.

**Real-weight output check** (10 minutes, 16 lanes, decode with `SGLANG_SIMULATE_ACC_LEN=-1`, three fixed prompts at
temperature 0; `j-174f36e9-3d54-464a-bf79` off, `j-308d984a-067e-4cf6-875f` on). The earlier pair
(`j-c13e63f4-67fc-49d1-b6b9`, `j-578fd6bd-e063-4e7a-971c`) could not discriminate: with simulated acceptance the decode
emits placeholder tokens on both sides. With real acceptance both sides answer all three prompts correctly, including
the 5,216-token retrieval prompt (Fact 5 = 135 crates, Fact 250 = 1,850 crates, city 28, item 8 on both). The texts
differ in wording after the first sentences, as expected from block-256 experts and e4m3 dense. This shows the KV
the program produces is usable over a 5K context; it is three prompts, not an accuracy evaluation. GSM8K before
default remains the owner's decision; no fallback for non-extend batches yet; v2 kernels not vendored.

**First-stage bootstrap, hardened failure path** (tree `sglang-wb-bubble` `b149d0f90c`; references 28,202 @112.2,
27,278 @104.9, 24,859 @102.0):

| Lanes | Run | tput/chip | Gain | p90 interactivity | Gain | mean TTFT |
|---|---|---|---|---|---|---|
| 48 | `j-a71a01b2-28de-41b8-a258` (baseline) | 28,435 | +0.8% | 113.8 | +1.4% | 8.8 s |
| 48 | `j-7085fe12-d287-41aa-9daf` | 28,548 | +1.2% | 110.8 | -1.3% | 8.3 s |
| 52 | `j-108acadd-291e-42c0-880e` | 27,516 | +0.9% | 101.1 | -3.6% | 11.7 s |
| 56 | `j-eff802a1-c06e-4dd5-818a` | 25,018 | +0.6% | 101.6 | -0.4% | 20.4 s |

Inside the 0.9% run-to-run spread on throughput, interactivity flat or lower. Closed.

**Prefill device time, baseline `j-a71a01b2-28de-41b8-a258`** (all 8 devices, 14:00-14:24 UTC, 7,200 ticks,
measured): forwards 62%, running stages waiting for the tick's longest forward 16%, empty stage slots 12%, hand-off
and host 11%. The earlier "91-94% busy" counted the hand-off program, which contains the lockstep wait; it is
withdrawn. All 8 stages run a forward in 68% of the time (44% of ticks). Nine ticks of 0.6-4.7 s in a 12-minute
sample (3.3% of time) had every device idle while one rank's host sat in result processing; cause not yet named
(`j-9ec62c0d-d6c6-4269-867f` captures the stack).

## 78. 2026-12-07 17:50 UTC — prefill bubbles over the full hour; SP+TP + transfer limit 12; oversized closing pull found; a deletion mistake

**Prefill waits and idle (fork report, baseline `j-a71a01b2-28de-41b8-a258`, timed hour, 8 devices, 20,947 ticks,
measured).** Device time: forwards 46.5%, empty stage slots 20.7%, running stages waiting for the tick's longest
forward 15.5%, hand-off and host 17.3%. Entry 77's 62/16/12/11 split was a 24-minute sample at the busiest part of
the hour; the full hour replaces it. All 8 stages run a forward in 40.6% of the time (26% of ticks); mean tick with a
forward 181 ms. Gaps over 0.6 s between batch results are 6.2% of time: first batch after an empty pipeline 2.8%,
host stalls with every device idle 3.2% (68 ticks, 109 s), a long forward 0.5%.

Request time, 5,465 requests (46% one chunk, 41% 2-4 chunks, 13% 5 or more), measured:

| Component | All | One chunk (n=2,534) | 5+ chunks (n=717) |
|---|---|---|---|
| Arrival to batch formed (bootstrap, vote, queue) | 3.73 s | 3.73 s | 2.83 s |
| First to last chunk | 0.41 s | 0 | 2.25 s |
| 8-tick depth of the last chunk | 2.33 s | 2.46 s | 2.03 s |
| Last result to first token | 2.22 s | 2.18 s | 2.24 s |
| TTFT | 8.84 s | 8.36 s | 9.86 s |

Bubbles and bounds (sizes measured; bounds inferred from the measured slope of 1-1.4% throughput per second of TTFT):
lockstep, tick = longest of 8 forwards, 17.1% of tick (31 ms), bound 0.5 s and +0.6%; host launches late, 16.3% of
tick (29 ms), 0.45 s and +0.5%; other stalls of 1 s or more, about 45 per hour (last-rank token copy 25,
host-to-device prefix load 6-9, write-back wait 1-4), 0.1 s; short requests split into 2-4 chunks by
`pending_step_limit` = pending/8, 1.7 extra ticks for 41% of requests, 0.15 s; empty slots 20.7% of device time have
no bound because nothing is waiting to run. Removing every bubble is worth about +2% at 48 lanes (inferred).

**Stall cause: our own diagnostic.** Stack capture `j-9ec62c0d-d6c6-4269-867f` (28,242 @112.5, TTFT 8.7 s): the
batch trace's 60-second copy to the gcsfuse output mount runs on the scheduler thread. With the copy on its own
thread (`bf728eb107`, tree `sglang-wb-bubble`), `j-5bb88275-f620-4399-a77e`: 28,322 @109.3, TTFT 8.3 s; host-late
stall time 109 s -> 21 s per hour; throughput unchanged (+0.4%, inside the 0.9% spread), as expected. Every
`submix*.sh` run so far carried this stall, references included.

**SP+TP megakernel prefill + decode transfer limit 12, 1P:1D, 48 lanes, 1 h, 76 GB** (PP8 reference 28,202 @112.2,
TTFT 8.7 s):

| Run | tput/chip | Gain | p90 interactivity | Gain | mean TTFT | Errors |
|---|---|---|---|---|---|---|
| `j-36323c79-f9be-417e-b96f` | 28,394 | +0.7% | 114.7 | +2.2% | 4.3 s | 20 of 6,283 |
| `j-d0e4a536-2e51-4419-b99e` | 29,608 | +5.0% | 110.1 | -1.9% | 5.7 s | 11 of 6,178 |

Not below PP8 on either axis in either run and TTFT 3-4.4 s shorter; the two runs differ 4% in throughput, so the
margin is not determined. `j-d0e4a536-2e51-4419-b99e` is tagged onto the dashboard sheet.

**Oversized closing pull (new defect in the SP+TP path).** `j-2ddcae71-4559-40d7-b5a1` (44 lanes) aborted in
warmup: the decode rejected three requests with "request needs 1412 / 1443 / 2343 pages but a host staging slot
holds 256", the client saw a disconnect, and AIPerf aborts when a root warmup request fails. Same signature as the
2P:4D failures (`j-e12e8c80-544b-4673-896a`, `j-8274fa45-c8a4-468b-b53f`) and the source of the 11-20 errored
requests in the two successful runs above; in the timed phase it only costs the request, in warmup it costs the run.
Reading `receiver.py`: chunk announcements are checked against `SGLANG_RAIDEN_MAX_BLOCKS` (256 pages of 128 tokens
in our scripts) and the closing pull carries every page no chunk covered, so a request whose prefill ran as one
last chunk on top of a prefill-side cached prefix arrives as one pull of the whole context (inferred from the code;
the prefill log of that run is filtered and has no per-room lines). PP8 runs with the same 256 do not show it.
Staging admission is by pages (`StagingAdmission.admit`), so raising the slot size does not change how many pages
can be in flight if the pool is resized with it. Fix under test: `MB=3072 DHP=24` hooks in `repro/submktp.sh`
(decode `SGLANG_RAIDEN_MAX_BLOCKS=3072`, host pool 24 GB: about 15 slots of 3,072 pages per rank):
`j-8e79af32-acee-4e57-83fc` (44 lanes), `j-c8c31062-eff3-4587-a49d` (48 lanes). Expected: zero oversized-pull
errors; throughput and interactivity inside the spread of the two runs above.

**Mistake: four running jobs deleted.** A waiter exited once three of seven jobs were terminal and I ran the
collection script (which deletes) on all seven without reading each status. `j-df90ad91-af42-4c14-87af` (52 lanes)
and `j-b9704e7e-92c0-48ba-9e11` (56 lanes) were about 50 minutes into the timed hour; `j-c61db9c6-8c21-4a67-aeec`
and `j-b04fb396-f580-46be-8781` (2P:4D, no limit) were stuck in warmup past 8,000 s. Resubmitted as
`j-a2c0adc2-5252-4a0b-908d` (52) and `j-29b2dbfa-52ed-45cb-a963` (56). Rule: read each job's `job_status` before
collecting it; waiters exit only when every job is terminal.

**2P:4D.** Debug run `j-62afaf91-f0fc-4911-9b03` (96 lanes, router session hash on) serves on both prefill pods and
all four decode pods with zero errors at 300 s of warmup, so the six-pod layout works; the earlier failures carry
the oversized-pull signature above plus its downstream timeouts. Not yet a valid hour.

## 79. 2026-12-07 21:15 UTC — SP+TP curve with the staging fix; decode and prefill occupancy at 44 lanes; 2P:4D is prefill-bound; PP4 x TP2 not servable; PR 2664

**SP+TP megakernel prefill + decode transfer limit 12, 1P:1D, 1 h, 76 GB** (measured; gains against the PP8
reference at the same lanes: 27,006 @120.8 at 44, 28,202 @112.2 at 48, 27,278 @104.9 at 52, 24,859 @102.0 at 56):

| Lanes | Run | Staging slot | tput/chip | Gain | p90 interactivity | Gain | mean TTFT | Errors |
|---|---|---|---|---|---|---|---|---|
| 44 | `j-8e79af32-acee-4e57-83fc` | 3,072 pages | 28,840 | +6.8% | 115.9 | -4.1% | 4.0 s | 3 of 5,975 |
| 48 | `j-36323c79-f9be-417e-b96f` | 256 | 28,394 | +0.7% | 114.7 | +2.2% | 4.3 s | 20 of 6,283 |
| 48 | `j-d0e4a536-2e51-4419-b99e` | 256 | 29,608 | +5.0% | 110.1 | -1.9% | 5.7 s | 11 of 6,178 |
| 52 | `j-a2c0adc2-5252-4a0b-908d` | 256 | 29,010 | +6.4% | 111.6 | +6.4% | 7.5 s | 28 of 6,343 |
| 56 | `j-29b2dbfa-52ed-45cb-a963` | 256 | 25,435 | +2.3% | 108.9 | +6.8% | 13.1 s | 56 of 6,229 |

- `j-8e79af32-acee-4e57-83fc` is above the previous dashboard best (28,405 @113.8) on both axes; it and
  `j-a2c0adc2-5252-4a0b-908d` are tagged onto the sheet.
- **Staging fix (`MB=3072 DHP=24`): expected zero oversized-pull errors and unchanged performance; measured 3
  errors against 11 to 56, no warmup abort.** The 3 are not yet attributed. 48 lanes with the fix
  (`j-c8c31062-eff3-4587-a49d`) is still running.

**Occupancy over the timed hour at 44 lanes (`j-8e79af32-acee-4e57-83fc`, diag logs, measured).** Decode: 10.5
running on average under the cap of 16; at the cap 26% of samples, at 8 or fewer 35%; queue non-empty 24%; 3.1 in
transfer; 1,538 generated tok/s on average and 1,884 at the cap (+22%). Prefill: 1.58 batches/s, 7,904 new tok/s,
4,993 tokens and 1.42 requests per batch, queue non-empty at 28% of batches, 1.5 requests in flight. About 17 of
the 44 lanes are inside the system at a time; the rest are in the replay's gaps. Neither side is full on average:
the load is bursty, p90 interactivity is set by the periods at the cap, and the throughput ceiling by the prefill
queue above 52 lanes (TTFT 4.0 / 4.3-5.7 / 7.5 / 13.1 s at 44 / 48 / 52 / 56).

**2P:4D (the 1P:2D ratio) with the staging fix: both runs failed in warmup, and the prefill is the limit.**
`j-98e246a0-f319-4bc5-ab19` (120 lanes) and `j-36ee7c78-5dfb-4678-aa85` (144 lanes). At 144 the warmup ran 1,650 s
with zero errors (1,002 of 1,598 returned), then 67 requests failed: decode pods answer `/health_generate` with 503
("couldn't get a response from detokenizer for last 20 seconds") and decodes report "Prefill rank N had already
failed room". The prefill pods carry 72 lanes each and their queue is 22.8 requests deep on average (8 or more at
98% of batches). The oversized-pull signature is gone. Root cause of the failed rooms not determined (prefill log
is filtered). This agrees with the expectation that one SP+TP prefill cannot feed two decodes; a valid 2P:4D hour
would need about 48 lanes per prefill, 24 per decode, which is the low-throughput end of the curve. Both deleted.
`j-00e05363-1706-4678-a65d` (168 lanes) still running. 4P:2D (the 2P:1D ratio): `j-1ab2fbd6-5095-4149-9c64` (104
lanes), `j-214ca15f-d720-4353-8c52` (128 lanes) running.

**PP4 x TP2: not servable (read from code, no job).** The engine takes a TP pair per stage
(`tpu_platform.py:505-518`), but the Raiden pipeline transfer requires a producer with attention TP 1
(`raiden/pipeline.py:563-567`, same check on the decode tree) and is the only transfer path when `pp_size > 1`.
Lifting it is a protocol change on both trees (about 3,100 lines of transfer code). Not started.

**PR.** The PP stage program went upstream as draft PR 2664 (`prefill/pp/`, one commit, 9 files): v0/v1/v2 and the
stage bench. Left out: the JAX 0.10 shims, the change to `test_muse_mk_prefill_numerics.py`, the serving wiring.

**In progress.** SP+TP time split at 172K (interim: global attention 43%, experts 32%); SPEP (upstream PR 2655)
microbench and e2e.

## 80. 2026-12-07 23:20 UTC — xP1D measured and closed; the SP+TP prefill is bound by batch formation, not the kernel; PP kernel work does not port to SP+TP; SPEP PR does not compile here

**SP+TP, 48 lanes with the staging fix:** `j-c8c31062-eff3-4587-a49d` 29,839 @109.4, TTFT 6.0 s, 2 errors of 6,245
(+5.8% throughput, -2.5% interactivity against PP8's 28,202 @112.2). Preempted once before the bench started; the
timed hour is whole. Tagged onto the sheet. With `j-8e79af32-acee-4e57-83fc` (3 errors) the fix holds on two runs.

**4P:2D (the 2P:1D ratio), SP+TP + transfer limit 12 + staging fix, 24 chips, 1 h (measured).** Expected before the
run: 19K to 24K per chip, not above 29,010.

| Lanes (per decode) | Run | tput/chip | Gain vs 1P:1D 52 lanes (29,010) | p90 interactivity | Gain (111.6) | mean TTFT | Errors |
|---|---|---|---|---|---|---|---|
| 104 (52) | `j-1ab2fbd6-5095-4149-9c64` | 17,669 | -39.1% | 102.7 | -8.0% | 12.6 s | 6 of 13,511 |
| 128 (64) | `j-214ca15f-d720-4353-8c52` | 16,689 | -42.5% | 98.1 | -12.1% | 21.7 s | 14 of 13,646 |

Below the expectation. Per decode pod the total is 212K tok/s at 52 lanes against 232K for 1P:1D at the same
lanes: two prefill pods per decode did not even raise what one decode delivers, and TTFT is longer than with one
prefill. Why the decode delivers less was not analysed. xP1D is closed. 2P:4D at 168 lanes
(`j-00e05363-1706-4678-a65d`) failed like 120 and 144; 1PxD stays without a valid hour and is prefill-bound.

**Where the SP+TP prefill's time goes (`j-e34e0ecc-706b-4cd3-bb75`, 56 lanes, prefill rank 0 SCHEDSTAGE, timed
phase 22:33-23:03 UTC, 2,580 batches, measured).** 1.43 batches/s (698 ms apart), 9,105 new tok/s, 58% of cached
tokens loaded from host memory, 76% of batches in the 8,192-row graph.

| Scheduler stage | Share | ms per batch |
|---|---|---|
| get_next_batch_to_run | 60.6% | 423 |
| process_batch_result | 20.4% | 142 |
| process_queue | 10.1% | 70 |
| idle | 2.8% | 20 |
| recv, run_batch, sanity, other | 5.9% | 41 |

The forward is dispatched asynchronously and takes about 365 ms (8,192 rows) or 202 ms (4,096 rows) at 80K
context (inferred from the microbench): about 47% of the window. Batch formation takes longer than the forward,
so the prefill's rate is set by the scheduler thread. Across 44 / 52 / 56 lanes the prefill serves a flat 8,038 /
8,242 / 8,053 new tok/s while the host-loaded share of cached tokens rises 24% / 46% / 62% and the decode stays at
10.5 / 11.2 / 11.1 running (at the cap 26% / 36% / 39%). Hypothesis: the synchronous host-to-HBM load-back inside
batch formation. A fork is adding sub-spans to the prefill path to name it.

**SP+TP kernel split (fork, serving tree, 4,096 rows at 172K, 8 layers, per device, xprof).** 33.17 ms: global
attention 14.35 (43.2%), experts 10.81 (32.6%), qkvg + all-gather 2.43, other XLA 1.62, window attention 1.22,
collectives 0.90, o proj / combine / pool / gate 1.73. Step wall 18.86 / 34.41 / 67.61 ms at 0 / 172K / 580K
(8,192 rows at 172K: 62.88). Attention costs the same per KV head as in PP (3.59 against 3.50 ms); experts take
2.3x PP's device time (expert-TP: every rank processes every row). The PP v1/v2 segments are already in sptp (PP
v1 was a port of them); window blocks 256:512 and 1024:1024 move the step by under 2%; SP+EP in the old tree is
0.7% to 8.2% slower. Nothing to port. Bench for the serving tree: branch `musesub2-sptp-bench` `787927db53`, local.

**SPEP, upstream PR 2655: blocked at the microbench.** The PR's spep program fails to compile on every image we
have (`spmd_partitioner.cc:7595 ... Side-effect HLO must have sharding`, on the new `sp_moe_wait` Pallas call),
including the two newest jax 0.11.2 images. sptp at the PR head reproduces 507 / 475 device-us per token at 172K.
Needs the author's runtime. Worktree `sglang-spep`, branch `musespark-spep-pr2655`, local.

**Also:** upstream main has `#2573` (Raiden pool transfer for TP pipeline stages, PP4xTP2 and PP2xTP4), which
lifts the block recorded in entry 79 on main, not on our serving trees. Scratch disk is at about 220 MB free.

## 81. 2026-12-08 01:55 UTC — correction to entry 80: the SP+TP prefill is device-bound; "batch formation" was the wait for the forward; 2P:2D control

**Sub-spans (measured, `j-e807b47f-01b0-47b5-81c2`, 56 lanes, branch `musesub2-pf-sched-diag` `7bfb6e4ad2`,
`SGLANG_SCHED_ITER_LOG` on the prefill, rank 0, 00:56 to 01:42 UTC, 4,837 batches, 7,268 new tokens per batch).**
Scheduler thread, 567 ms per batch:

| span | ms/batch | share |
|---|---|---|
| `prepare_for_extend` (device tensors; queues behind the forward in flight) | 201.6 | 35.5% |
| result sync (`process_batch_result`) | 165.1 | 29.1% |
| `init_load_back` (host to HBM, 1,282 calls, 337 ms and about 155K tokens each) | 89.2 | 15.7% |
| process_queue | 26.7 | 4.7% |
| hicache events | 16.7 | 2.9% |
| run_batch (dispatch) | 12.7 | 2.2% |
| chunk processing | 9.5 | 1.7% |
| idle | 9.2 | 1.6% |
| everything else | about 36 | 6.6% |

During warmup (one 8,192-token batch, no cache, no final chunk) the result sync is 19 us and
`prepare_for_extend` is 380 to 400 ms: the same wait lands in whichever span touches the device first. So
`prepare_for_extend` + result sync = 367 ms per batch (64.6%) is the forward (inferred from that shift; it matches
the microbench's 365 ms for 8,192 rows). Entry 80's "batch formation 61%, forward about 47%" misread a device wait
as scheduler work. The prefill is about two-thirds kernel-bound, batches are already 89% full (7,268 of 8,192),
and the host part that can be removed is `init_load_back` (16%) plus about 19% of small items. Bound on a host-only
fix: +19% prefill rate from load-back alone, +54% if every non-forward ms went away (modelled).

**Full-hour control (measured, `j-e34e0ecc-706b-4cd3-bb75`, 56 lanes, write_back).** 26,333 tok/s/chip at 100.7,
mean TTFT 16.8 s, 6 errors. 8,639 new tok/s, 1.35 batches/s. By quartile of host-loaded tokens per 10 s window
(218,902 / 1,070,355 / 1,636,140 / 2,316,847) `get_next_batch_to_run` takes 5,632 / 6,148 / 6,925 / 7,629 ms: the
load-back explains the slope, not the floor.

**2P:2D control (measured, `j-b53fb9d3-3e5b-4747-bdf7`, 104 lanes, 16 chips).** 22,020 tok/s/chip at 104.4, mean
TTFT 22.2 s, 18 errors. 1P:1D at the same lanes per pod (`j-a2c0adc2-5252-4a0b-908d`) gave 29,010 at 111.6. Two
pods per role lose 24% per chip at an unchanged 1:1 ratio, so part of the 4P:2D loss in entry 80 is the multi-pod
path, not the ratio. Not yet attributed (candidates: cached contexts split across two prefills, session hash).

**State.** `j-56180eb8-fe15-4e57-9f12` (prefill `write_through`, 56 lanes) was preempted and is queued again; its
expected gain is now small. `j-7a2bcefb-c558-4bf1-becd` (4P:6D, 208 lanes) is running. `repro/submktp.sh` has a
`WP` hook (`87596e0`).

**Addendum 02:00 UTC — 4P:6D (the 2:3 ratio), measured, `j-7a2bcefb-c558-4bf1-becd`, 208 lanes, 40 chips.**
19,684 tok/s/chip at p90 interactivity 157.8, mean TTFT 20.5 s, 17 errors, 5,989 output tok/s. Throughput per
chip is 32% below 1P:1D at 52 lanes per prefill (29,010 at 111.6) but interactivity is 41% higher: the six
decodes are lightly loaded and the four prefills are the limit (TTFT 20 s). It is the only point above 120
tok/s interactivity, so it extends the curve to the right and was tagged onto the sheet. Pushing lanes higher
cannot convert the spare decode capacity into throughput while the prefills are saturated.

## 82. 2026-12-08 11:10 UTC — first run in gsc `priority-dev`; at 48 lanes 1P:1D is balanced and the decode's occupancy is bimodal; SP+EP compiles and is 14% to 28% faster at the kernel; attention parameter probes all lose

**`priority-dev` path validated (measured, JobSet `alisa-sptp-c48`, 1P:1D SP+TP, 48 lanes, 2,700 s timed).**
29,894 tok/s/chip at p90 interactivity 113.2, mean TTFT 5.0 s (p90 11.4 s), 2 errors, 1.611 req/s. cdk control over
3,600 s (`j-c8c31062-eff3-4587-a49d`): 29,839 at 109.4, TTFT 6.0 s. Throughput +0.2%, interactivity +3.5%, TTFT
-16%: the same point within run-to-run spread (the control curve spans 28,394 to 29,839 at 48 lanes), on a
different node pool and a 25% shorter window. Admitted 09:15:43, engines ready about 09:58, warmup 18 minutes,
timed 10:16:27 to 11:01:27, completed at 138 minutes after creation (105 after admission; limit 120). No restart.
Not a cdk job, so it cannot be tagged onto the dash sheet.

**Trace, timed window.**

| Prefill (rank 0) | value |
|---|---|
| batches/s, cycle | 1.64, 610 ms |
| new tok/s, new tokens per batch | 8,407, 5,129 (63% of 8,192) |
| queue (mean) | 1.3 |
| host-loaded share of cached tokens | 29% |
| `get_next_batch_to_run` + `process_batch_result` (mostly the wait for the forward) | 43.1% + 33.5% |
| process_queue (KV send) | 7.4% |
| idle | 5.8% |

| Decode (rank 0) | value |
|---|---|
| running (mean) | 10.8 of 16 |
| at the cap / at 8 or fewer | 35% / 36% of samples |
| waiting for transfer / queued | 3.7 / 2.1 |
| gen tok/s (mean) | 1,553 |
| gen tok/s at 4 / 8 / 12 / 16 running | 1,211 / 1,478 / 1,672 / 1,866 |

Reading: at 48 lanes neither side is saturated on average (prefill queue 1.3 and 5.8% idle; decode mean 10.8),
but the decode is bimodal: a third of the time at the cap with requests queued, a third at 8 or fewer. Output per
step grows only 26% from 8 to 16 running, so each stream gets 185 tok/s at 8 and 117 at 16: the p90 interactivity
of 113 is set by the time spent at the cap. The mean load is fine; the variance costs the interactivity. The
prefill cycle is longer here (610 ms for 5,129 tokens) than at 56 lanes (567 ms for 7,268): the cost of a batch
is not proportional to its new tokens (context per sequence and the number of sequences matter), which is why
fuller batches are cheaper per token.

Consequences: (1) a faster prefill alone (SP+EP) will lower TTFT and push more turns at the decode, which then
sits at the cap more often and loses p90 interactivity: the curve moves only if the decode step gets cheaper per
running request or the arrivals get smoother; (2) the decode step's cost per running request is the next kernel
target on the interactivity side (README table item 3, never worked).

**SP+EP (PR 2655) compiles with one switch and is faster at the kernel (measured).** Cause of the compile failure:
`has_side_effects` on `sp_moe_wait` / `sp_moe_combine` inside `shard_map`; `SGLANG_TPU_MUSE_SP_SIDE_EFFECTS=0`
(local `1ba231e68d`). Same tree and image, 8 layers, ms per step, SP+TP / SP+EP: 4,096 rows 18.87 / 14.33 (ctx 0),
29.56 / 25.20 (128K), 33.59 / 29.02 (172K), 67.53 / 62.88 (580K); 8,192 rows 33.29 / 23.83, 55.26 / 45.26,
62.85 / 52.96, 130.09 / 120.15 (`j-cbd3f7dc-7534-4e9e-8ff8`, `j-28cc03f1-6336-4a6d-ab98`,
`j-1f1a7875-546e-450e-8db4`, `j-08fbc833-d83f-4a32-9f46`). No numerics check exists for the EP layout. Serving
integration is in progress (three startup failures so far: env JSON braces, `blake3`, CUDA model path).

**Attention parameter probes on SP+EP: none wins** (eight variants, table in `ANVIL_SPEP_PREFILL_KERNEL.md`).
xprof: global attention 0.26 / 14.35 / 47.53 ms of 13.70 / 28.55 / 62.46 at context 0 / 172K / 580K.

**Also:** PP2 stage proxy (`j-70bb3c69-c73a-4256-a4d8`, `j-5c99bc85-fff2-4ce8-90a3`): the megakernel prefill only
builds at 8 devices, PP2 rows are interpolated and within +-7% of SP+EP8. Two ratio runs lost to a control-plane
incident (`etcdserver: mvcc: database space exceeded`). Multi-pod runs never left init on the cdk shared queue;
they move to `priority-dev`. Lessons are kept in `LESSONS.md` from now on, updated after every run.

## 83. 2026-12-08 13:05 UTC — PR 2655's SP+EP does not serve from its base; the serving tree's older SP+EP serves, 4.4% slower; SP+EP kernel round 2; a mis-set decode knob

**PR 2655 SP+EP in serving: blocked outside the program.** Seven breaks in a row on our images, none in the spep
program; five fixed locally (branch `musespark-spep-serving-compat`, `fc8f4758cc`, parent `2e2bfde3fb`), two open:
the draft-model KV write (`_fused_rope_write`) fails to compile on JAX 0.11.2 (`CompileTimeScopedVmemOom`), and on
JAX 0.10.2 the tree does not import (`jax._src.tpu_info`). Both images carry the same libtpu 0.0.50 and torch_tpu
0.2.1.dev20261028. A port of the seven spep files into the serving tree conflicts in 37 hunks. Table in README
14.7. Needed from the PR author: the serving image and launch config, or a rebase.

**Older SP+EP of the serving tree, end to end (measured, `alisa-spep-old48d`, `priority-dev`, 48 lanes, 2,700 s).**
28,589 tok/s/chip at 113.7, TTFT 6.76 s, 2 errors, against the control `alisa-sptp-c48` 29,894 at 113.2, TTFT
5.03 s: -4.4% / +0.4% / +34%. Prefill 8,202 against 8,432 new tok/s, 1.42 against 1.64 batches/s, host-loaded
share 43% against 29%; decode 9.9 against 10.8 running, at the cap 28% against 35%. The prefill KV pool was cut
from 5,138,432 to 4,200,000 tokens so that the EP extend program loads (4.98 GB needed, 4.14 GB free); the kernel
effect and the pool effect are not separated. Submit script `repro/submkep.sh` (`e98b61f`). Two `START_SESSION
failed` on node `gke-tpu-b492c5b3-n64b`, retries elsewhere passed.

**SP+EP prefill kernel, round 2 (trace-driven; all measured unless labelled).** Attention phases by ablation, per
408K extra keys (slope 33.8 ms): QK pops 13.4, exp 3.2 to 3.8, PV rows 0.3 to 2.6, P feed + accumulator + step
overhead 11.0 to 16.3, empty kernel 5.2. About 2.5x above the MXU FLOP bound; bound by elements through the vector
unit. Why the round-1 variants lost: QK has one fast shape (256-lane right operand, 8x to 10x off it); P must be
the second PV operand; fp8 PV is 3x cheaper but converting P costs about 30 ms. Outside the attention at context
0 (13.70 ms): experts 5.37 (ideal 4.73; 0.85 input waits), qkvg + all-gather 2.71 (1.15 without the gather), EP
glue about 1.9, o proj a2a 0.80, window attention 0.70. No change is faster yet. Round 3 started: routing-skew
sensitivity, EP glue fusion, expert input waits. Details and job ids in `LESSONS.md` C.4 to C.8.

**Decode step, interim.** The tuned 4-token plan is applied at 16, 32 and 64 rows only; at 24 and 48 rows (5-6 and
9-12 requests) it cuts the step 2% to 6% (three samples). The gain comes from the non-QK parts (-4.0% against
-3.8% for the bundle; fp8 QK alone -1.0%); without fp8 QK 58% to 79% of rows are bit-identical to the untuned
plan, the cause of the rest is being isolated (attention tail suspected). e2e A/B running: `alisa-q4b-c48`
(`SGLANG_TPU_MUSE_MK_DEV_Q4_ROWS=16,24,32,48,64`) against `alisa-ctl-c48`. My first treatment run `alisa-q4r-c48`
had request counts in a knob that takes row counts and replaces the default; deleted after 11 minutes
(`LESSONS.md` F.10).

## 84. 2026-12-08 17:25 UTC — exact decode rows land (e2e A/B on cdk); priority-dev loses three of four long runs; SP+EP kernel rounds 3 and 4; PR SP+EP prefill comes up in serving

**Exact decode rows, e2e A/B on cdk (measured, 1P:1D SP+TP, 48 lanes, 3,600 s each).** Switch
`SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48` (serving tree `0c587edb2b`): the tuned 4-token plan's scheduling parts at
5-6 and 9-12 requests, without fp8 QK and the attention tail; microbench -1.6% to -4.7% step at those buckets,
outputs bit-identical on all 8 ranks (entry 83, `LESSONS.md` C.9 to C.11).

| | Control `j-9f91e777-6263-44e9-b65e` | Exact rows `j-4e0b66eb-aaac-40d6-a01b` | Gain |
|---|---|---|---|
| Timed window (UTC) | 14:58 to 15:58 | 16:07 to 17:08 | |
| tok/s/chip | 29,912 | 29,973 | +0.2% |
| p90 interactivity | 111.7 | 108.7 | -2.7% |
| mean TTFT | 5.96 s | 6.23 s | +4.6% |
| errors | 2 | 4 | +2 |
| Decode running (mean) | 11.24 | 11.07 | -1.5% |
| Decode at the cap | 37.9% | 37.0% | -0.9 points |
| Decode samples in the changed buckets | 22.3% | 23.7% | |
| Decode gen tok/s, changed buckets (5, 6, 9-12), weighted | | | +1.74% |
| Decode gen tok/s, unchanged buckets, weighted | | | -0.44% |
| Differential, changed minus unchanged | | | +2.18 points |

Per bucket (gen tok/s, control / exact rows): 5: 1,262 / 1,311 (+3.9%); 6: 1,374 / 1,363 (-0.8%); 9: 1,451 / 1,507
(+3.8%); 10: 1,538 / 1,559 (+1.4%); 11: 1,570 / 1,606 (+2.3%); 12: 1,647 / 1,658 (+0.7%); unchanged 7: -0.9%, 8:
-1.5%, 16: 1,855 / 1,833 (-1.2%). Reading: the headline is inside the run-to-run spread, as modelled (mean step
about -0.8%). The differential of +2.2 points at the changed buckets agrees with the microbench. The 16-request
bucket, which the change does not touch (identical digests), is 1.2% slower in the treatment run, and p90
interactivity is set there: the -2.7% is run-to-run variation (the treatment ran 70 minutes later after one
preemption), not an effect of the switch. No regression attributable to the change. **Adopted:** on by default in
`repro/submktp.sh` (`QX` hook, `29e5545`). Both points tagged onto the dash sheet.

The run in `priority-dev` (`alisa-q4x-c48`) lost its prefill pod 23 minutes into the timed phase; its 19.5 minutes
against the morning control show +0.4% to +6.1% at the changed buckets and +5.7% / +6.1% at the unchanged 7 and
8: a run-level offset, not evidence (`LESSONS.md` F.13).

**`priority-dev` (measured).** Calendar daemon deactivated two running workloads at 13:17:33 UTC (`alisa-ctl-c48`,
`alisa-q4b-c48`); `alisa-q4x-c48` was preempted once ("Fair Sharing within cohort") and later lost a pod;
`alisa-ctl-c48` failed again after its restart. Of four long runs submitted after 12:00 UTC none finished there.
The cdk shared queue completed both 48-lane runs (one after a preemption).

**SP+EP prefill kernel, rounds 3 and 4** (README 14.9; `LESSONS.md` C.15 to C.23). SP+EP's gain over SP+TP shrinks
from -24.0% / -13.5% (context 0 / 172K) at uniform routing to -10.2% / -5.7% at skew 0.5; popularity-aware expert
placement gives back -4.0% / -3.1% at skew 0.1 and -9.0% / -5.6% at 0.2, bit-exact. SP+EP keeps 0.65 to 1.24 GB
more per device than SP+TP; `SGLANG_TPU_MUSE_EP_SPLIT_CAP=loop` takes 322 / 658 MB of it back, bit-exact, step
unchanged. SP+EP runs on JAX 0.10.2 with two shims at the same speed. A routing-histogram dump for serving
(`SGLANG_TPU_MUSE_ROUTE_HIST`, `60af01ef4a`) crashed in its first e2e (`j-cc1377d0-66b7-457b-b23d`):
data-dependent Python inside the torch.compile trace; fix in progress. A fused w13 -> w2 expert kernel needs a new
kernel.

**PR 2655 SP+EP in serving.** The draft-KV break was not a JAX issue: the PR base lacks the writer for the
SEQ_ALONG_LANE draft pool our P/D uses (serving-tree `ebf9a0224f`), ported into the combined tree (`84047c03d4` on
`musespark-spep-serving-compat`). With that, on JAX 0.10.2 with the shims and the default KV pool, the EP prefill
engine came up in `alisa-spep-j10c` at 16:43 UTC, 77 minutes after admission, and answers health probes; whether
its Raiden transfer matches our decode's layout fingerprint is not yet known, and the 120-minute limit leaves no
room for a timed phase in this attempt.

## 85. 2026-12-08 19:40 UTC — PR 2655's SP+EP program serves end to end inside the serving tree; at 48 lanes it changes nothing measurable

**How it serves.** The PR base's P/D protocol does not match our decode (`alisa-spep-j10c`: the decode rejected the
bootstrap reply, `PrefillServerInfo.__init__() got an unexpected keyword argument 'state_wire'`; the disaggregation
and Raiden code differ by thousands of lines between the trees). So the PR's megakernel went into a copy of the
serving tree as a side package, `sglang_tpu/muse_megakernel_pr/` (69 files, +31,359 lines), selected by
`SGLANG_TPU_MUSE_MK_SPEP_PR=1` through a 20-line switch in `muse_megakernel_v2/ops.py`; bootstrap, Raiden transfer
and draft KV stay the serving tree's. Local branch `musesub2-spep-pr`, `80fc5e9b21` (parent `4551693fc0`; saved from
`/dev/shm/musesub2-spep-pr` after the integration agent stopped on a usage limit before reporting).

**End to end (measured, `priority-dev`, 1P:1D, 48 lanes, 2,700 s, default prefill KV pool).**

| | SP+TP `alisa-sptp-c48` | SP+EP (PR) `alisa-spep-pr-a` | Gain | SP+EP (PR) + split cap `alisa-spep-pr-b` | Gain |
|---|---|---|---|---|---|
| tok/s/chip | 29,894 | 29,588 | -1.0% | 29,586 | -1.0% |
| p90 interactivity | 113.2 | 110.6 | -2.3% | 109.9 | -2.9% |
| mean TTFT | 5.03 s | 5.32 s | +5.8% | 5.20 s | +3.4% |
| p90 TTFT | 11.36 s | 12.25 s | +7.8% | 13.58 s | +19.5% |
| errors | 2 | 3 | +1 | 1 | -1 |

Timed-window trace, control against `alisa-spep-pr-a`: prefill 1.64 / 1.62 batches/s, 8,407 / 8,034 new tok/s,
5,129 / 4,948 new tokens per batch, cycle 610 / 616 ms; `get_next_batch_to_run` + `process_batch_result` (mostly
the wait for the forward) 467 / 444 ms per batch (-4.9%; 91.0 / 89.7 ms per 1,000 new tokens, -1.4%);
`process_queue` 45 / 61 ms (+35%); queue 1.3 / 1.1; host-loaded share of cached tokens 29% / 29%. Decode 10.8 /
11.0 running, at the cap 35% / 37%, 1,553 / 1,547 gen tok/s.

Reading. (1) It works: both runs pass startup, complete with 1 to 3 errors, and need no KV pool cut (the older
SP+EP's 18% cut was not needed for this program; host load-back is unchanged). (2) All three headline numbers are
inside the run-to-run spread of the SP+TP point (29.8K to 29.9K at 109 to 113): no end-to-end gain at 48 lanes, as
section 14.2 predicted for a point where the prefill is not the limit. (3) The forward wait per batch drops about
5%, not the 14% to 16% of the microbench at 172K. Not explained yet; candidates: real routing skew (the microbench
routes near-uniformly and the gain falls to 5% to 10% under skew), the mix of contexts and batch sizes in serving,
or the share of that span that is not the forward. The routing histogram that would decide the first is still not
available. (4) The split cap changes nothing here, because the default pool already fits.

**Routing histogram, still not working in serving.** After the trace fix (`4551693fc0`) `j-ac434a6e-c865-4946-ad1d`
logged two probe batches and died on the first real request: the forward now returns `aux` as a slice, and the
separately compiled draft-KV writer recompiles under the fail-on-recompile stance. Fix requested (carry the counts
in a separate output); the kernel agent stopped on the usage limit before delivering it.

**Agents.** Both background agents (SP+EP kernel, SP+EP serving) ended at 19:10 UTC on a model usage limit that
resets on 2026-12-14; their work is saved in the branches named in entries 83 to 85.

## 86. 2026-12-08 22:00 UTC — the routing histogram lands; the prefill device turns out to be idle half of the time; "device-bound" was wrong

**Routing histogram (fourth attempt, `j-f007be7c-4a6b-45d1-a74c`).** After the stride-recompile fix (`a78afdc166`,
mechanism reproduced first in `j-240daed6-5043-44fb-b542`) the run logged 172 batches of 8,192 live rows and
finished. Real AgentX routing: 61 effective experts of 256, hottest expert 14.3x the mean, busiest rank 1.53x the
mean under SP+EP's contiguous blocks, 1.17 with snake placement, 1.07 with a greedy table that also holds on
batches it was not built from. On the bench's scale that is skew 0.1 to 0.15. Microbench at that skew (8,192 rows):
contiguous SP+EP 26.13 / 55.46 and 27.27 / 56.74 ms at context 0 / 172K, snake 24.35 / 53.61 and 25.02 / 54.24
(-6.8% / -3.3% and -8.2% / -4.4%). My SP+TP control for it failed: `--sp` without `--sp-ep-layout` is not SP+TP
(`j-738198e7-ceda-4ea9-8501`, vmem). Placement went into the serving tree as a table
(`SGLANG_TPU_MUSE_EP_PLACE_FILE`, `musesub2-spep-pr` `db726f8183`), with a byte-exact selection test on the image
(`j-4054143e-a48a-459a-b988`); first e2e `j-11cec81e-190e-489e-8d5a`, output reference `j-5f456624-da4e-4a3c-934b`.

**Why I looked at the device.** The microbench at the real skew still says SP+EP's forward should be 10% to 12%
faster, serving stage timers said 4.9%. Instead of another timer I paired the device's own
`ExecutablesStart/Complete` lines (they were in every diag log) and summed the time each program ran.

**What it shows.**
- SP+EP's forward in serving is 7.5% (8,192 rows, p50) to 13.2% (4,096 rows, p50) faster: the kernel result
  holds; the stage timers contained something else.
- The something else: at 56 lanes the prefill device is busy 51% to 55% of the hour. 74% of its idle time is
  inside `get_next_batch_to_run`, and there `init_load_back` alone is 32.5% of the hour (mean 547 ms per event,
  growing through the run), with no forward on the device.
- The decode device is busy 90.7% at 48 lanes.

**What was wrong before.** Entry 81 and README 14.1 called the prefill device-bound because two spans that wait for
the forward made up 65% of a cycle; the load-back was put at 16% by dividing over a window that included the
warmup. Both are corrected in LESSONS A.0 and README 15. A day of prefill kernel work (SP+EP, placement) addressed
half of the cycle; the other half was a blocked scheduler.

**Mechanism and experiment.** Code reading (an Explore agent, then the files): the load-back copy itself is issued
asynchronously and waited for at the launch gate; the blocking part is the write-back of eviction victims, done
synchronously unless they sit in the copy-ahead window, whose default is 32,768 tokens against load-backs of about
51K. Running: copy-ahead 262,144 on the prefill at 56 lanes, `j-32fda4cf-804a-4bc7-a074` (cdk), `alisa-ca262k-c56`
with control `alisa-ca0-c56` (`priority-dev`, waiting for admission). The recipe's diag filter now keeps the
fence and copy-ahead lines.

**Infrastructure.** Between 19:30 and 21:20 UTC node evictions (`EvictionByEvictionAPI`) restarted every one of my
five long cdk runs at least once, including a cdk-p0 job after 82 minutes; cdk re-queues them.

**Next.** (1) Read the copy-ahead result against its written prediction; if the device-busy share does not rise,
find the remaining wait with `repro/dev_gaps.py` before trying anything else. (2) With the prefill unblocked, the
measured work says the matching ratio is near 1P:2D: run 2P:4D with the balanced router and 1P:3D for the
high-interactivity end. (3) SP+EP with the placement table on top.

## 87. 2026-12-09 02:20 UTC — copy-ahead and host-duplicate experiments both confirm the mechanism and gain nothing; SP+EP with placement: forward -25%, run +1.5%; sub-agents split across prefills; ratio sweep submitted and preempted

**Prefill idle time, two experiments** (56 lanes, one hour each, control `j-b150325d-06e8-4934-b70b` 26,263 tok/s
per chip at 100.4). Details and tables: LESSONS A.
- Copy-ahead window 262,144 tokens (`j-32fda4cf-804a-4bc7-a074`): 18,609 at 109.2 (-29.1%). Nodes with a copy in
  flight are locked, the evictable pool shrinks, batches fall to 4,994 tokens. Closed.
- Host duplicates kept (`SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`, `j-f2a6273f-9144-48eb-8d8c`): 26,106 at
  97.0 (-0.6%). `get_next_batch_to_run` 472 -> 195 ms per batch, device busy 57.5% -> 79.8%, so reclaiming
  duplicates first is what makes every device eviction a synchronous full write-back. The time was spent again:
  hit rate 0.9600 -> 0.9424 (+45% new tokens per request) and 552 s of KV free fence syncs that did not exist
  before. An Explore agent is reading which nodes host pressure takes under the switch and why the fence waits.
- Along the way: `#transfer-req` on the decode is every request from its PullReq to KV arrival, not requests in
  transfer; the pool sizes (5.1M tokens on device, about 20M on host per rank at 3.8 KB per token and rank)
  correct an earlier "87 KB per token".

**SP+EP in serving.** Output check with real acceptance passes with and without the placement table (three
prompts; texts agree for 68 / 90 / 500 characters, then differ: bit-identity in serving is not shown, the same
configuration was never run twice). Two hour-long runs without the table were OOM-killed (prefill pod 847 GiB of
900). With the table, 56 lanes, a whole hour (`j-11cec81e-190e-489e-8d5a`): 26,668 at 97.7 (+1.5% / -2.7%), the
8,192-row forward 488 -> 364 ms mean on the device (-25%), device busy 46.7%. The decode sits at its cap 62% of
the hour: the faster forward is capacity that 1P:1D cannot use. LESSONS E.14.

**Why two prefills lose** (LESSONS B.7). 58% of the requests are sub-agent conversations with their own
`X-Correlation-ID`; the router keyed on it, so a sub-agent reached its trajectory's prefill by chance. 2P:2D:
hit rate 0.925 to 0.951 against 0.959, new tokens per request +8% (hash) to +46% (my count-balanced pins, which
also lost 10.5% throughput: `j-8ec1e6fe-0790-49ba-a7e8` 19,701 at 110.3 against 22,020). Fix: the client sends the
parent's id (`CLIENT_ENV` hook in the recipe), the router routes by the root of the conversation tree
(`SGLANG_MINI_LB_SESSION_PARENT_HEADER`, serving tree `d3e51e712c`, SP+EP branch `583a1182d8`, unit tests).

**Decode.** The owner asked whether the decode can be made faster. EP on the decode exists in the tree and is not
a speed lever (weight bytes, busiest rank 1.09x to 1.19x TP, tuned plan is TP-only; read, not measured; LESSONS
C.13b). What is left: 11% idle device time, bytes per accepted token, decode chips per prefill.

**Ratio sweep with SP+EP** (owner's request: more ratios, fewer lane counts per ratio; predictions in LESSONS
B.6). In the queue after trimming: 1P:1D 32 and 48 lanes, 2P:2D (old and new routing), 2P:4D, 3P:5D, 4P:6D, 6P:8D,
48 lanes per prefill, 72 GB host cache. Ten of the runs were preempted at 02:06 UTC when a 1,472-chip booking took
back the capacity the cdk queue was borrowing (LESSONS D.12); only 1P:1D 48 lanes kept running. The owner was told
the large layouts need a booking.

**Dashboard.** `d-026c5a6c-5efd-439d-86ef` now carries four sheets for the megakernel-prefill work: SP+TP 1P:1D,
SP+TP ratios, SP+EP, closed levers. The ADC expired at about 00:55 UTC and was replaced at 01:31 (LESSONS D.13).

**Next.** (1) Agent's reading of the host eviction order and the fence wait, then one change that keeps the
duplicates of live sessions without losing live prefixes. (2) First multi-pod run to reach warmup: check
`with-parent` in the router's log. (3) Collect the ratio runs against their predictions as they finish.

*Correction to entry 87 (02:55 UTC):* "552 s of KV free fence syncs that did not exist before" is not supported.
The control's log does not contain the fence line (its diag filter predates the pattern); the comparison column
was a zero printed for a missing line (LESSONS F.22). The extra recompute under the switch is +460 uncached
stretches of 8K to 64K tokens, not whole prefixes; the path that drops those tails is still being read.
