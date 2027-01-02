---
name: cdk-gsc
description: Run cdk jobs on the gsc shared-capacity TPU cluster (bodaborg-tpu7x-gsc), with or without a capacity booking (queue r-xxxxx). Use when a booking notice names bodaborg-tpu7x-gsc, when the default cdk cluster has no free non-spot chips, or when a job on gsc is rejected, stays InQueue or hangs in Init.
---

# cdk on bodaborg-tpu7x-gsc

## Mandatory placement for Muse P/D experiments

Owner instruction, 2027-01-02. Run the complete experiment on **one cluster**. Use the same CDK cluster for every P, every D and the control and candidate jobs being compared. Keep the physical placement local too. On Exos a common CDK cluster name alone can hide a cross-region KV transfer.

1. Before submitting, check the cluster, rendered topology, expected hosts, queue and shared capacity. Request joint placement. On Exos the grouping policy for two linked-runner pod sets requires one singleton. For multiple P and D, use one head plus indexed workers with explicit role assignment. Do not force controller-managed node selectors.
2. Before measuring, read the actual admitted placement and every live server pod. Require the expected number of hosts, a single metro and a single physical cell for the P and D fleet. Record these checks again after requeue or restart. A submitted annotation alone does not prove co-location.
3. If placement is unknown, hold the comparison. If the fleet spans clusters or cells, stop only the affected job that you own after verifying its receipt. Preserve evidence, correct placement through the normal submission path, and verify that no duplicate is active. Never use a split placement to rank ratios, publish a curve or claim a speedup.
4. A controlled comparison also requires matching cell, recipe, workload and overlapping measurement time, with only the declared variable changed. Label historical results from other clusters as context only.

**Check reservations before each capacity query.** Owner instruction, 2027-01-02. Check the accepted booking ledger and any available owner booking feed for **both NAP and GSC** before looking at general capacity in either pool or a fallback cluster. On this VM run `python3 -B ~/muse-setup/reserve_first501.py --chips N --minutes M --before-shared` with actual allocated chips and the complete runtime including startup, warmup, drain and collection. Exit 23 means an active booking is usable or needs verification. Resolve it first. The local ledger is `~/muse-setup/reservations.tsv`. Add new accepted windows in UTC, keep consecutive namespaces distinct and update cancellations. The ledger cannot discover future bookings never supplied to the VM.

Use an eligible reservation first. Check live ownership, queue readiness, remaining quota including pending work, access and remaining time in that individual namespace. Distinguish CDK booking queues from normal namespaces. Plan the next wave for upcoming windows. If no reservation fits, record why before checking shared capacity. Recheck at submission and after requeue. Do not split an experiment across pools or let a booking run past its own end.

Written 2026-12-01 from the first Muse Spark P/D runs on gsc. Everything under "Verified" was observed on that
day; the rest is marked.

The rules of the cdk skill still hold: ack codes on every call (`~/bin/cdkx` does it), tag jobs
`agent-jobs,alisachen`, job ids in full, read-only kubectl on cdk objects, delete jobs once their outputs are
collected, never delete a job you did not create.

## 1. Connect

```bash
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit"
export KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc"
export CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
cdkx usage -o json | head -c 300          # read-only check: must list gsc nodes
```

- **`CDK_CLUSTER`, not `CDK_PROFILE`.** Booking notices say `CDK_PROFILE=cloud-tpu-shared-capacity-gsc`. The cdk
  build on this VM ignores `CDK_PROFILE` without an error and keeps talking to the default cluster; the symptom is
  `context "gke_cloud-tpu-inference-test_us-central1_cloud-devkit-gke" does not exist`. `CDK_CLUSTER` accepts
  `cloud-tpu-inference-test`, `cloud-tpu-inference-test-west8`, `cloud-tpu-shared-capacity`,
  `cloud-tpu-shared-capacity-gsc`, `cdk-tpu-exos`.
- **Kubeconfig.** `~/.config/cdk/kubeconfig-gsc` is hand-written: the cluster's DNS endpoint and the ADC exec
  plugin, context `gke_cloud-tpu-shared-capacity_us-central1_bodaborg-tpu7x-gsc`. A copy is beside this file
  (`kubeconfig-gsc.yaml`, no secrets). Do not regenerate it with `gcloud container clusters get-credentials`: the
  VM's active gcloud account is a service account and the command fails or writes the wrong auth. To rebuild it,
  read the endpoint from the GKE API with the ADC token:

  ```bash
  TOK=$(gcloud auth application-default print-access-token)
  curl -s -H "Authorization: Bearer $TOK" \
    "https://container.googleapis.com/v1/projects/cloud-tpu-shared-capacity/locations/us-central1/clusters/bodaborg-tpu7x-gsc?fields=controlPlaneEndpointsConfig"
  ```
- **ADC expires daily.** `cdkx: failed to parse ack codes` or `invalid_rapt` means the user has to hand over a new
  `adc.json` through `gs://alisachen/tmp/` (`/mnt/disks/scratch/alisachen/tmp/wait_adc.sh` installs it and deletes
  the bucket copy).
- The job database is shared by all clusters: `cdkx job list` shows every job whatever `CDK_CLUSTER` is, but
  `job create`, `job log`, `usage` and kubectl act on the selected cluster. Keep the three exports together.

## 2. Submit

```bash
cdkx job create <recipe> -t "agent-jobs,alisachen,<experiment>" --log-mode k8s-sync-log \
  --pending-timeout-seconds 3600 <K=V ...>
```

`--log-mode k8s-sync-log` is required on gsc.

A JobSet that runs on the default cluster needs three changes on gsc. For `musespark-pd-agentx-alisachen` they are
recipe parameters:

```
TPU_TOPOLOGY=2x2x2 EPHEMERAL_STORAGE=none MODEL_STORAGE_CLASS=dynamic-rwo
```

| Symptom on gsc | Cause | Fix |
|---|---|---|
| `K8s job submission failed ... admission webhook "mjobset.kb.io" denied the request: ... configuration results in 8 TPUs requested, but must be exactly 4 TPUs (full utilization)` | A replicated job must fill its slice exactly. Two 4-chip pods with topology `2x2x1` ask for 8 chips on a 4-chip slice. | One slice for the whole replicated job: two 4-chip pods need `2x2x2`. |
| Job stays `InQueue`; the Workload says `couldn't assign flavors to pod set <name>: Flavor "default-flavor" does not support TopologyAwareScheduling` | `ephemeral-storage` requests map to a Kueue flavor without topology-aware scheduling. | Drop the `ephemeral-storage` requests and limits from every container. |
| Pods stay `Init:0/N`; events show `FailedAttachVolume ... pd-ssd disk type cannot be used by tpu7x-standard-4t machine type` | `premium-rwo` volumes are pd-ssd, which tpu7x machines cannot attach. | Storage class `dynamic-rwo` (hyperdisk-balanced), the one other cdk jobs on gsc use. |

`EPHEMERAL_STORAGE` is a switch added to the recipe on 2026-12-01 (`~/cloud-devkit/recipes/experimental/alisachen/
musespark-pd-agentx.jsonnet`, an untracked local file); the other two parameters already existed. Other recipes need
the same three changes made by hand.

Each of the three costs 10 to 15 minutes to notice. Check in this order after a submit:

```bash
id=j-xxxxxxxx-xxxx-xxxx-xxxx
cdkx job desc $id --no-color | python3 -c "import sys,yaml; d=yaml.safe_load(sys.stdin); print(d['state'], d['job_status']); [print(e['timestamp'], e['message'][:300]) for e in d['cdk_events']]"
W=$(kubectl get workloads -n cloud-devkit-jobs -o name | grep ${id:2:8})
kubectl get -n cloud-devkit-jobs $W -o json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['spec'].get('queueName')); [print(c['type'], c['status'], c.get('message','')[:200]) for c in d['status'].get('conditions',[])]"
kubectl get pods -n cloud-devkit-jobs | grep ${id:2:8}
kubectl describe pod -n cloud-devkit-jobs <pod> | sed -n '/^Events:/,$p' | grep Warning
```

Dropping `ephemeral-storage` removes the guard against eviction on a full node disk; the bench pod of this recipe
was evicted once on the default cluster before that request was added. Not seen on gsc so far.

## 3. Queues and bookings

- **Without a booking** jobs go to `cdk-local-queue` (ClusterQueue `cdk-cluster-queue`, 768 chips on gsc). On
  2026-12-01 it admitted 8-chip jobs within a minute with 460 chips in use.
- **A "cdk" booking** appears as LocalQueue and ClusterQueue `r-xxxxx` in `cloud-devkit-jobs` only during its window.
  Jobs of the booking's owners are routed there with no change to the command. Jobs still pending at the end go back
  to the shared queue. **A job still running at the end of the window is stopped and restarted from the
  beginning in the shared queue** (seen on 2026-12-01 at the end of `r-e0f62`: three jobs, 30 to 70 minutes in, were
  torn down about 12 minutes after the window closed and re-admitted 10 minutes later). Submit only what finishes
  inside the window, or submit without relying on the booking.
- **A "normal" booking** is a namespace `r-xxxxx` with LocalQueue `multislice-queue`, outside cdk: cdk jobs are
  **not** routed there (during `r-2a049` on 2026-12-01 they all stayed in the shared queue). Submit a JobSet with
  kubectl (the owner allows kubectl create/delete in a booked namespace). Verified with
  [normal-booking-jobset.example.yaml](normal-booking-jobset.example.yaml), admitted and running within a minute:
  - name of 20 characters or fewer; label `kueue.x-k8s.io/queue-name: multislice-queue`; annotation
    `cloud.google.com/gke-tpu-slice-topology: <shape>` on the JobSet **and** the pod template;
  - the Job template must set `parallelism` (and `completions`), or the webhook answers
    `parallelism must be set for Sub-/SuperSlice workloads`;
  - pods there cannot read `gs://cloud-devkit` (`storage.objects.get` denied), so there is no `--map-dir`: the image
    holds its source under `/sgl-workspace/sglang`, and local changes go in as ConfigMaps (1 MiB each: split a
    tarball with `split -b 700k`, one ConfigMap per part, `cat` them in the pod);
  - output is only `kubectl logs`; the namespace and everything in it disappear when the window ends, so copy logs
    out before that. A 600 s P/D run (about 75 minutes with start-up) needs the model weights and a results path
    and was not tried there; kernel microbenchmarks (7 minutes) fit well.
- Read a booking's quota and use:

  ```bash
  kubectl get localqueue -n cloud-devkit-jobs
  kubectl get clusterqueue r-xxxxx -o jsonpath='{.status.flavorsUsage}'
  ```
- Booking times are given in PST: add 8 hours for UTC.

## 4. What differs from the default cluster

| | Default (`cloud-devkit-gke`) | gsc |
|---|---|---|
| Model fetch from `gs://cloud-devkit/ckpt/hf` | works | works, about 4 minutes for Muse Spark |
| Image pull from `cloud-tpu-inference-test` registries | works | works |
| Node pools | named pools, spot and non-spot | slices cut from 64-chip cubes by a slice controller; no spot label |
| Topologies with nodes | `2x2x1` single hosts | `2x2x1`, `2x2x2`, `2x2x4`, `2x4x4`, `4x4x4`, `4x4x8`, `8x8x16` |

### GSC PHX dynamic sub-slices, verified 2027-01-02

Use the current booking ledger for both pools first. A live LocalQueue can appear before the TPU quota. Check the reservation ClusterQueue's actual `tpu7x-flavor-v2` nominal quota, reservations, pending work and conditions. A successful personal ADC check does not validate a Pod's workload identity. In r-a86db the CPU probe could not list the model bucket. Keep credential files out of jobs.

For a one-host kernel test on a normal booking, use `multislice-queue`, explicit parallelism and completions of one, four TPU chips, and a name of at most 20 characters. Put `cloud.google.com/gke-tpu-slice-topology: 2x2x1` on the JobSet and the pod template. Select the TPU7x accelerator and require healthy partitions. Let the controller configure the slice. Filtering for an already configured `gke-tpu-topology` skips healthy unconfigured partitions. See [GKE dynamic slicing with Kueue](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/use-gke-dynamic-slicing).

Reconstruct reservations before counting a host as free. On Kueue v1beta2 inspect `status.admission.podSetAssignments[].topologyAssignment.slices` for every unfinished workload, including reservations awaiting admission. For a hostname level, decode `valuesPerLevel` as either a universal value or individual prefix, roots and suffix. Check domain counts, TPU requests, pod occupancy, taints, CPU and memory, and the physical partition. Do not treat a missing legacy `domains` array as an empty assignment. After admission verify actual UIDs, assignment, zone, physical block, slice health and absence of reclaim events again before timing. Check that a released JobSet, its Jobs, Pods and Workload are gone before a replacement attempt.

## 5. After the job: results and logs

Two things a job gets for free on the default cluster are missing on gsc.

- **The result is not recorded.** Bench pods cannot read the cdk database secret
  (`result-updater` fails with `PermissionDenied ... secretmanager.versions.access`), the job ends with
  `No results.json in the job's outputs`, and no point appears on a dash. The metrics are in the archived bench log.
  Replay them from the VM once the job is `Complete`:

  ```bash
  bash ~/my-tpu-inference/skills/cdk-gsc/gsc_publish.sh j-xxxxxxxx-xxxx-xxxx-xxxx
  ```

  It re-runs the `result-updater -a '<payload>'` calls found in the bench log with `CDK_JOB_ID` set (binary at
  `~/bin/result-updater`, fetched from `gs://cloud-devkit/tools/result-updater`; `/dev/shm` is mounted noexec).
- **Server logs are archived as a tail only.** With `k8s-sync-log` the archived `sglang-server.log.gz` of a
  two-hour run held a few hundred KB and one scheduler line. Anything a later analysis needs from the server log
  must be collected while the job runs:

  ```bash
  bash ~/my-tpu-inference/skills/cdk-gsc/gsc_logtail.sh j-xxxxxxxx-xxxx-xxxx-xxxx   # run in the background
  ```

  It appends the scheduler lines (`Prefill batch`, `Decode batch`, pool sizes, tracebacks) of each server pod to
  `/dev/shm/gsclog/<job-id>/{p,d}.txt` every minute until the job ends. Files written under `$CDK_OUTPUT_DIR`
  (xprof traces for example) are kept in full under `gs://cloud-devkit/jobs/<id>/outputs/`.
- **`START_SESSION failed` at server start** (`RuntimeError: failed to retrieve the PjRt client ... tPU initialization
  failed: GRPC_ERROR ... START_SESSION failed`): a bad slice. Four of twelve jobs hit it on 2026-12-01 afternoon and
  all restarts of a job land on the same nodes, so `MAX_RESTARTS` does not help. Delete and resubmit.
- A pod evicted by the node (`EvictionByEvictionAPI`) is retried by cdk from the start, as on the default cluster.

## 6. Verified and not verified

Verified on 2026-12-01 with `musespark-pd-agentx-alisachen` (prefill and decode pods of 4 chips each):

- submission, routing to a booking queue (`r-0d722`) and to the shared queue, admission within a minute;
- volume attach with `dynamic-rwo`, model download, server start;
- two independent 4-chip engines inside one `2x2x2` slice (the Muse configuration sets `FORCE_SINGLE_HOST=1`), and
  full 3600 s runs to completion (`j-50182989-a5f1-44ed-ba63`, `j-5ecdc4b1-1f6b-4dd2-afc4`).

Also verified on 2026-12-01: a kubectl JobSet in a "normal" booking namespace (`r-2a049`, section 3).

A full P/D serving run inside a "normal" booking namespace **cannot start** (probed again on 2026-12-09 in
`r-6fc7c`): pods there run as the namespace's Kubernetes service account through workload identity, can *list*
`gs://cloud-devkit` and get 403 on `storage.objects.get`, so the weights (`ckpt/hf/...`), a `--map-dir` tree and
the job outputs are all out of reach. Hugging Face is reachable, but the model is a gated repo. To use such a
booking for serving, someone has to grant that identity read access to the bucket, or the booking has to be of
the "cdk" kind. Kernel microbenchmarks (no weights) do run there.

**Creating anything in a booked namespace takes nodes from borrowed cdk jobs, possibly your own.** The booking's
queue has no chips of its own: it borrows up to its size from the pool, and the slice controller makes room by
evicting pods (`EvictionByEvictionAPI`). On 2026-12-09 a 4-chip probe JobSet in `r-6fc7c` evicted my own 8-chip
cdk run 88 minutes into a 115-minute run; cdk restarted it from the beginning. Before `kubectl create` in a
booked namespace: list your cdk jobs that are past start-up, and wait for them or accept the loss.

## 7. Operating rules learned the hard way (2026-12-09)

- **A waiter watches every job in flight.** A run that dies in start-up (`START_SESSION failed`) is otherwise found
  an hour later. Add each new submission to the waiter when it is made; break on `Failed` and `Deleted` of any of
  them; test for the result line in the bench log (`{"exit_code`), not for the log file, which exists (truncated)
  before the run ends.
- **`cdkx job retry <id>` prints the old id as well as the new one.** Read the new id from `cdkx job list`, not
  from the command's output, before deleting anything.
- **cdk's nominal quota moves with the bookings** (768 chips on 2026-12-08, 708 at 15:00 and 644 at 19:30 UTC on
  2026-12-09, with 120 to 212 borrowed). An 8-chip job is still admitted within minutes; a job submitted while a
  booking starts can sit `InQueue` for 10 to 15 minutes.
- **A pod without an `ephemeral-storage` request that uses nearly all of the host's memory is the kubelet's first
  victim** (`TerminationByKubelet`, retried by cdk). The aggregated Muse Spark profile stands at 890 to 915 GiB of
  a 918 GiB host; do not add anything that fills the page cache next to it (write logs through a FIFO and a
  filter, never raw to disk and back).
- **A second pass over a GCS log for a different pattern costs minutes; keep the extracted lines.** The device
  log of an hour is 1 to 1.4 GB unpacked: stream it through `grep` once into the few files the analysis needs,
  on scratch, and delete them after (`/dev/shm` is RAM and filled up at 7.9 GB on 2026-12-09).

- **`InitFailed` with `failed calling webhook "mutate-jobset-x-k8s-io-v1alpha2-jobset.x-k8s.io" ... context
  deadline exceeded`** (five attempts in a minute, 2026-12-09 22:15 UTC) is the JobSet webhook timing out, not the
  job: resubmit the same command.
- **The queue can be full for a long time**: 836 chips in use against 676 nominal with 38 workloads pending at
  22:16 UTC on 2026-12-09; the Workload says `insufficient quota for google.com/tpu`. Jobs submitted then wait in
  `InQueue`; do not resubmit them.
- **Per-dollar numbers are the portal's, not the job's**: no result stores `million_token_per_dollar`; the portal
  derives it from `metrics.token_throughput_per_chip` and its own price table (TPU7x $1.21, VR200 $3.61, GB300
  $2.31 per chip-hour). A dash chart on `million_token_per_dollar` works for any job that reports throughput per
  chip. Tagging a deleted job still works, so sheets can be made after the fact.

Update this section when one of them is settled.
