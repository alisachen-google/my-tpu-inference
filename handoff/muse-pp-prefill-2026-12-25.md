# Handoff: Muse Spark P/D on TPU7x, make the PP prefill beat SP+EP

Written 2026-12-25, 01:40 UTC, for an agent that has never launched a job here and knows neither the codebase nor the
history. Numbers are measured unless marked *estimate*. If something here disagrees with the latest entry of
[`MAIN_PORT.md`](../benchmarks/2026-12-01-musespark-pd-perf-analysis/MAIN_PORT.md) (the running log), the log is newer.

**Contents:** 1 The task · 2 First hour · 3 Access · 4 Words used here · 5 The codebase · 6 Launching a run ·
7 Collecting and reading results · 8 Where we stand · 9 What was tried · 10 What to do next · 11 Rules · 12 Traps ·
13 Where everything is

---

## 1. The task

We serve the model Muse Spark on TPU7x with **disaggregated serving (P/D)**: one engine only reads prompts (prefill),
others only write answers (decode). The prefill can be programmed in two ways:

- **SP+EP**: all prefill devices work on the same tokens together. Our best curve uses it.
- **PP** (pipeline, 8 stages): each device pair holds 1/8 of the layers and prompts flow through. Its kernel costs less per
  token, but end to end it is slower.

**Goal, from the owner:** get the PP prefill's P/D curve level with SP+EP, then past it. The current job is to
*optimize the things around the kernel* (scheduling, KV cache, hand-over). Somebody else is optimizing the PP kernel itself.
Standing wishes: keep analysing and benchmarking, use free chips, decide without asking, document what is learnt.

**Where it stands:** PP is 12.6% behind in requests/s at the layout that stresses the prefill most (section 8). One fix works as designed but its throughput
gain (+1.7%) needs more pairs, a second is written but its safety check has not exercised it yet, one setting was rejected. The biggest open question is why the pipeline stages stand still.

## 2. First hour

You work on **your own VM**. The previous agent's VM is not needed: code, recipe and scripts are public, results are in cloud buckets.

1. Read this file, then the last five entries of `MAIN_PORT.md` (`grep -n "^### " MAIN_PORT.md | tail`).
2. Set up your VM (section 3.1) until the check prints `READY`.
3. Read section 11 before touching anything shared.
4. **Ask the owner to confirm that you are now the only one launching jobs.**
5. Look at free chips and running jobs: `bash /mnt/disks/scratch/alisachen/ubench-muse/w8free.sh`
6. Follow section 10. **No runs are open:** the previous agent stopped launching on 2026-12-25 after the runs below.

| Name | Job | What it answers | State |
|---|---|---|---|
| `w-ctl80b` | `j-ccc0e1df-8021-46ca-84ff` | AgentX control, pinned tree, 1P:2D, 80 lanes | done: 2.820 requests/s, 27,038 tok/s per chip |
| `w-rt80` | `j-ea3e63d6-9a63-4ff8-994d` | same with the recall time estimate | done: 2.869 requests/s (+1.7%), 27,433 tok/s per chip (+1.5%), 265 fewer new tokens per request, p50 interactivity -4.0% |
| `w-ctl80` | `j-7312c122-48f9-42db-b564` | AgentX control with the diagnostic lines | done: 2.774 requests/s. Its log is the starting point of section 10 step 2 |
| `w-ca80` | `j-736f50fe-f308-4811-97f4` | copy-ahead window 1,048,576 | done: -4.5% requests/s, rejected |
| `w-kvctlh` / `w-kvlah` | `j-5a8d937c-027f-4e3c-9266` / `j-a09ded21-4c4e-4cfe-bb55` | harder recall check, pinned / load-ahead | done: 562 / 566 of 720 right, 0 failed, **but load-ahead ran only 3 times: not cleared** |

## 3. Access and setup

### 3.1 Set up your VM

Needs: Linux x86-64, about 15 GB of free disk, `sudo`, no TPU. It should be a VM in the team's Google Cloud environment. Steps marked **(owner)** need
the owner at the keyboard: a login cannot be done by an agent, and credentials are never copied from another machine or pasted into a chat.

1. **Tools:** `git gh docker kubectl gcloud gsutil gke-gcloud-auth-plugin uv python3` (with `pyyaml`) and `curl`.
   `gcloud components install kubectl gke-gcloud-auth-plugin` gives two of them (or the matching apt packages, if gcloud came from apt).
2. **(owner) Logins:**
   ```bash
   gcloud auth login                          # downloads cdk and the recipes; used by gsutil and by kubectl
   gcloud auth application-default login      # used by cdk and by our scripts
   gh auth login                              # to push to the fork and the notes repo
   ```
3. **CDK, the team's job tool:** the program, its wrapper `cdkx`, the internal `cloud-devkit-recipes` repository (our recipe imports `cdk.agentx` and
   `cdk.common` from it, for runs on nap too) and the files of the two cdk clusters. Repeat it until the last line is `CDK READY`:
   ```bash
   git clone https://github.com/alisachen-google/my-tpu-inference.git ~/my-tpu-inference
   bash ~/my-tpu-inference/handoff/install_cdk.sh
   ```
   What it does, the same steps by hand, and fixes for its errors: [cdk-install.md](cdk-install.md).
4. **Files of the two clusters outside cdk.** The scripts expect exactly these names:
   ```bash
   S="--project cloud-tpu-shared-capacity --region us-west8 --dns-endpoint"
   KUBECONFIG=~/.config/cdk/kubeconfig-nap    gcloud container clusters get-credentials bodaborg-tpu7x-nap $S
   KUBECONFIG=~/.config/cdk/kubeconfig-gscphx gcloud container clusters get-credentials bodaborg-tpu7x-gsc-phx $S
   ```
   Do not merge the files into one and do not rename the contexts: cdk looks for the names gcloud gives them.
5. **Everything else, in one script.** It clones the code and notes, creates the folders, installs the recipe and the unit-test environment, and
   then checks tools, logins, clusters and a dry render. It launches nothing and can be run again at any time.
   ```bash
   DATA_DIR=$HOME/muse-data bash ~/my-tpu-inference/handoff/setup_new_vm.sh
   ```
   Repeat it until the last line is `READY: nothing missing`. Later, `setup_new_vm.sh --check` only runs the checks. The scripts use fixed paths, so it
   makes `/mnt/disks/scratch/alisachen` a link to your `DATA_DIR`; **every path in this guide then works on your VM.**

*Tested 2026-12-25 in an empty container:* cloning, folders, two of the trees, recipe, cluster reads and the dry render; the package list resolves.
*Tested 2026-12-27:* step 3 in an empty home folder, except its `get-credentials` commands; our job renders identically from the recipes checkout it makes and
from the old VM's.
*Not tested:* installing the packages on a new machine, and the `get-credentials` commands of steps 3 and 4 (the old VM used hand-written files). If the default
cluster is unreachable from your VM, go on without it: current work runs on us-west8.

### 3.2 Things to know about access

- **Logins expire, about once a day on the old VM.** Symptoms: `invalid_rapt`, `cdkx: failed to parse ack codes`, `Unable to connect to the server`. Ask the
  owner to repeat the first two commands of step 2. Jobs already running continue.
- Always call cdk as `cdkx` (`~/bin/cdkx`, installed by the script): it adds the acknowledgement codes the tool demands from agents. Read the rules once
  with `~/bin/cdk agent-letter`.
- Never print, copy or edit credential files or tokens. An old `~/.cdk.ini` may exist: leave it alone, cdk no longer reads it.
- cdk records a user name for each job. The old VM's jobs read `alisachen_google_com`; yours may differ. Check with `cdkx job desc <your first job>` and use
  that value when you test whether a job is yours.
- Set the commit identity in every clone you commit from (section 11). The setup script does not do it.

### 3.3 The clusters

| Cluster | Reach it with | Good for | Limits |
|---|---|---|---|
| **us-west8 cdk** (used now) | `KUBECONFIG=~/.config/cdk/kubeconfig-cdkw8 CDK_CLUSTER=cloud-tpu-shared-capacity-cdk` | everything; no time limit | shared queue: hold at most 64 chips while others wait |
| **default cdk** | `KUBECONFIG=~/.config/cdk/kubeconfig`, `CDK_CLUSTER` unset | everything | spot nodes (a run can be lost); disk quota fills up and leaves pods pending |
| **nap** (`ubench-regression-tests`) | `~/.config/cdk/kubeconfig-nap`, not cdk | short runs | stops a job after 120 minutes; its own quota is often 0: run `napfree.sh`, and at 0 or below do not launch |
| **gsc phx** | `~/.config/cdk/kubeconfig-gscphx`, not cdk | the owner's booked windows (namespaces `r-xxxxx`) | needs a permission grant per booking: ask the owner; `mphx.sh` launches there |

The owner wants booked chips used first, then free ones. Reservation windows are given in PST: add 8 hours for UTC.
`CDK_CLUSTER` selects the cluster with the cdk build used so far; `CDK_PROFILE` was silently ignored by it.

---

## 4. Words used here

| Word | Meaning |
|---|---|
| **1P:1D, 1P:2D** | one prefill engine with one or two decode engines. Each engine uses 4 chips. 1P:2D counts as 12 chips; the job creates a fourth, idle pod, so it occupies 16. |
| **AgentX** | the benchmark: replayed coding-agent sessions. Prompts average 115K to 140K tokens and mostly repeat the previous turn, so cache hits decide the result. |
| **lanes** | concurrent sessions of the client. |
| **cap** | requests a decode engine runs at once (16 in all runs here). |
| **requests/s (rps)** | the fairest single number for PP against SP+EP. |
| **tok/s per chip** | input (cached included) + output tokens a second, over counted chips. Depends on which sessions completed, so check rps as well. |
| **p90, p50** | interactivity: output tokens/s a user sees; p90 is the slow end. Higher is better. |
| **TTFT** | time to first token. Report it; never use it as a pass/fail gate. |
| **HiCache** | the engine's KV cache: chip memory first, then host RAM. A radix tree is the directory. |
| **decode-DRAM offload** | the prefill pushes cold KV to the decode hosts' RAM (**push**) and pulls it back when a session returns (**recall**). Must stay on in PP runs. |
| **SWA / window** | the sliding-window part of the KV, kept in its own small pool. A prefix is only usable where a window was kept. |
| **buffered hand-off** | each PP stage launches its next batch without waiting for the next stage to take the previous one. On in our best setup. |
| **load-back** | copying a cached prefix from host RAM to chips before computing the new tokens. |
| **recall check** | the KV correctness test: long prompts holding known facts, asked again over several rounds. |
| **pinned tree** | the one code tree all runs start from; path and commit in `ubench-muse/BEST_TREE`. |

## 5. The codebase

The serving engine is a fork of SGLang for TPU: upstream `sgl-project/sglang-torchtpu`, our fork `alisachen-google/sglang-torchtpu`.
**A run uses the working directory of a git worktree as it is**: the launcher uploads it and mounts it over the image's copy.

### 5.1 Trees (all under `/mnt/disks/scratch/alisachen/tmp/`, each branch is also on the fork)

| Directory | Branch @ commit | What it is |
|---|---|---|
| `wt-pd-ppkb` | `muse-main-pd-pp-keep-buf` @ `4936a4b42f` | **the pinned best tree**, used for PP and SP+EP |
| `wt-pd-pprt` | `muse-main-pd-pp-recall-time` @ `1efa73036b` | pinned + recall time estimate |
| `wt-pd-ppla` | `muse-main-pd-pp-load-ahead` @ `64495494bb` | pinned + load-ahead |
| `wt-pd-ppfd` | `muse-main-pd-pp-formdiag` @ `bcf7cc9c00` | pinned + diagnostic lines (measurement only) |
| `wt-pd-ppcand` | `muse-main-pd-pp-cand` @ `83bfa106bf` | all three together |

Make a new change in its own worktree, from the pinned commit:

```bash
cd /mnt/disks/scratch/alisachen/tmp
git -C wt-pd-ppkb worktree add -b muse-main-pd-pp-<change> $PWD/wt-pd-<short> 4936a4b42f
```

A worktree is about 240 MB. Remove worktrees you created when done.

### 5.2 Where things are in a tree

| Topic | File |
|---|---|
| PP scheduler loop (`event_loop_pp_disagg_prefill`), stage agreement, release of finished requests | `python/sglang/srt/managers/scheduler_pp_mixin.py` |
| Forming a prefill batch (`_get_new_batch_prefill_raw`) | `python/sglang/srt/managers/scheduler.py` |
| Admission and pricing of a request, load-back at admission | `python/sglang/srt/managers/schedule_policy.py` |
| The KV directory: match, evict, load-back, locks | `python/sglang/srt/mem_cache/unified_radix_cache.py` |
| Eviction with host copies made ahead of time | `sglang_tpu/hicache_write_back_copy_ahead.py` |
| Reuse of KV pages only after running forwards are done | `sglang_tpu/kv_free_fence.py` |
| Offload to decode RAM: push, recall, votes on each stage | `sglang_tpu/disaggregation/decode_dram_offload/` (`stage_prefill_ops.py`, `recall_time.py`) |
| Load-ahead | `sglang_tpu/pp_load_ahead.py` |
| Diagnostic lines | `python/sglang/srt/managers/scheduler_components/pp_form_diag.py` |
| PP kernel (somebody else's work) | `sglang_tpu/megakernels/muse_megakernel/prefill/pp`, `sglang_tpu/attention/pallas/batched_rpa`, `sglang_tpu/moe/pallas` |

**The one fact that shapes every change here:** the 8 stages are separate processes with their own KV caches. They do not exchange cache
state. They stay consistent only because each takes *the same decision at the same iteration from the same inputs*. A decision that
depends on a clock, on a copy having finished, or on anything else local to one stage corrupts the KV.

**Compile cache:** the key covers the whole `sglang_tpu/` package. Any edit there makes the first boot cold (about 50 minutes instead of
about 25). Put measurement code under `python/sglang/srt`, which is not in the key.

### 5.3 Unit tests

Tests run in a container (needs `sudo docker`), one file at a time:

```bash
cd /mnt/disks/scratch/alisachen
bash tmp/ut.sh $PWD/tmp/wt-pd-ppla test/registered/unit/hardware_backend/tpu/test_pp_load_ahead.py
```

Some files also fail on the unchanged tree, so always compare with `wt-pd-ppkb`. Format with `uvx ruff format <files>`. Useful files in
`test/registered/unit/hardware_backend/tpu/`: `test_pp_buffered`, `test_pp_load_ahead`, `test_pp_scheduler_mixin`, `test_prefill_early_send`,
`test_hicache_write_back_copy_ahead`, `test_decode_dram_offload_{stage_prefill,stage_pair,recall,push,recall_time}`.

## 6. Launching a run

Scripts live in `/mnt/disks/scratch/alisachen/ubench-muse/` (`$H` below).

### 6.1 The launcher

```
matched.sh <pp|spep> <name> <lanes> <cap> <seconds>
```

It gives both prefill kinds the same settings, defaults to the pinned tree, prints branch and commit, refuses a tree with uncommitted
changes, and appends name, job id and commit to `jobs22.txt`. Settings are environment variables:

| Variable | Meaning | Value in the best PP setup |
|---|---|---|
| `TREE` | code tree to run | pinned tree if unset |
| `MRUN` | cluster: `$H/w8_run.sh` (us-west8), `$H/dc_run.sh` (default cdk), `$H/ub_run.sh` (nap) | |
| `CCFROM` | cdk job id whose compile cache to reuse (on nap: `UB_CC_FROM=<run name>`) | see 6.4 |
| `DRY=1` | render only, submit nothing | |
| `PPBUF`, `PPART` | buffered hand-off; layers per stage | `1`; `8,8,8,8,8,8,8,6` |
| `M_ND` | decode engines | `2` |
| `M_MT` | decode transfer slots (0: no limit) | `0` |
| `M_PFRUN` | requests the prefill runs at once | `32` |
| `M_COPY_MIB` | size of one landing copy on the decode | `32` |
| `M_COPY_AHEAD` | copy-ahead window, tokens | `32768` (1,048,576 lost 4.5%) |
| `M_PEX`, `M_DEX` | one more `K=V` for the prefill or the decode | `SGLANG_PP_PREFILL_FORM_DIAG=1` turns the diagnostic lines on |
| `DRAFT` | fused draft kernels | `off` (both arms) |

**The best-setup values are defaults only on the pinned tree. On any other `TREE`, pass all of them**, as the example does.

### 6.2 An AgentX run, step by step

```bash
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp
bash $H/w8free.sh                                   # 1. free nodes? 1P:2D needs 4 nodes (16 chips), 1P:1D needs 2
export MRUN=$H/w8_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_ND=2 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off
export M_PEX=SGLANG_PP_PREFILL_FORM_DIAG=1 CCFROM=j-62adb991-8b8d-49b2-8fbc
DRY=1 TREE=$T/wt-pd-ppfd bash $H/matched.sh pp my-test 80 16 900        # 2. render, submit nothing
python3 $H/checkrender.py $H/my-test.dc.rendered.yaml                   # 3. must print "bad 0"
#   4. write the prediction and what would falsify it into MAIN_PORT.md, commit, push
TREE=$T/wt-pd-ppfd bash $H/matched.sh pp my-test 80 16 900              # 5. submit; prints the job id
bash $H/w8watch.sh /tmp/my-test.done <job id> [<job id>...]             # 6. in the background: exits on finish, failure, stuck start
```

- SP+EP arm for comparison: `NDC=2 bash $H/matched.sh spep <name> 80 16 900` with the same `MRUN`, **in a fresh shell**: the exported
  `PPBUF`, `M_*` and `CCFROM` values of the PP example would otherwise change it.
- An AgentX run takes well over an hour, most of it start-up, compile and warm-up; the timed phase is 15 minutes (`900`).
- **Never let a timed phase cross 00:00 UTC.** The client's prompts contain the date, so every cached prefix is lost at midnight.
- Submit both arms of a comparison together, on the same cluster.
- `w8watch.sh` watches us-west8 only.

### 6.3 A recall check (KV correctness), needed before AgentX for any KV cache change

`w8wave1225b.sh` (8 prompts at a time) and `w8wave1225c.sh` (24 at once, deeper queue) are complete examples: copy one, change tree,
names and `CCFROM`. Always run the pinned tree beside it with the same settings. About 40 to 50 minutes, 8 chips each.

- **Check that the changed code actually ran.** The first load-ahead check scored well but had run load-ahead 3 times in 120 prompts.
- Two runs of this check can differ by tens of right answers out of 720; do not read a small difference as an effect.

### 6.4 Compile caches to start from (`CCFROM`)

| Tree | us-west8 or default cluster | nap |
|---|---|---|
| pinned, and `wt-pd-ppfd` | `j-62adb991-8b8d-49b2-8fbc`, `j-885b2a5e-d702-45c9-ae44` | `q-kb80m` |
| recall time | `j-0720a51b-6965-4a82-b9ab` | none |
| load-ahead | `j-1472d03c-35e3-4e05-816f` | none |
| combined tree | none: first boot is cold | none |

### 6.5 When a job does not start

```bash
export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-cdkw8 CDK_CLUSTER=cloud-tpu-shared-capacity-cdk
kubectl get pods -n cloud-devkit-jobs | grep <job id>
cdkx job desc <job id> --no-color | tail -n 60
kubectl logs -n cloud-devkit-jobs <pod> -c sglang-server --tail=200     # reading is fine; never kubectl apply/patch/delete on cdk objects
```

`Init:1/4` for about 10 minutes is the weight download. A volume `Pending` with `QUOTA_EXCEEDED` is disk quota. The runners ask for
Hyperdisk (`DC_STORAGE=dynamic-rwo:640Gi`); the other class, `premium-rwo`, has its own quota, which has also been full. Read the message to see
which one is exhausted, then wait or switch. `cdkx job delete <job id>` only for jobs you launched: check `user` in `cdkx job desc`
(ours reads `alisachen_google_com`).

## 7. Collecting and reading results

Results and logs live in the cloud buckets, so any run can be collected from any VM by its name and job id, including runs the previous agent started.

```bash
cd /mnt/disks/scratch/alisachen/ubench-muse
export KUBECONFIG=$HOME/.config/cdk/kubeconfig-cdkw8 CDK_CLUSTER=cloud-tpu-shared-capacity-cdk   # the job's cluster
CH=12 bash dccollect.sh <name> <job id> 80 16 | tee <name>.collect.txt     # AgentX on cdk clusters; CH = counted chips (8 for 1P:1D)
bash kvcollect_cdk.sh <name> <job id> | tee <name>.collect.txt             # recall check on cdk clusters
bash napcollect.sh <name> 16 12 | tee <name>.collect.txt                   # AgentX on nap
```

They print the headline (`RESULT ... tok/s/chip rps`), interactivity and TTFT, and leave engine logs in `stall/<name>.prefill.gz` and
`stall/<name>.decode.gz`. A cdk run with two decodes stores only one decode log this way; nap collection fetches both. Then:

| Question | Command |
|---|---|
| Why did the first PP stage launch nothing? How long is finished memory held? | `python3 perreq/form.py stall/<name>.prefill.gz HH:MM:SS HH:MM:SS` (needs the diagnostic tree) |
| How much of the scheduler's time goes to cache waits? | `python3 perreq/cwd.py stall/<name>.prefill.gz HH:MM:SS HH:MM:SS PP0` |
| How busy are the stages? | `python3 perreq/ppbusy.py stall/<name>.prefill.gz HH:MM:SS HH:MM:SS` |
| Did the offload work? | `python3 perreq/offaudit.py <name> HH:MM:SS HH:MM:SS` |

Use the timed window the collector prints. The recipe saves only log lines matching a filter: a *new* log line must be added to it in
`musespark-pd-agentx.jsonnet` (search `PPFORM |`, two places), then rendered and checked with `checkrender.py`.

**After every result:** add an entry to `MAIN_PORT.md` (numbers, prediction met or not, why, next step), commit and push. Update
`PP_PREFILL_IMPROVEMENTS.md` when the PP standing changes. Tables that compare two arms carry a gain column. Mark estimates.

## 8. Where we stand

### 8.1 The gap (1P:2D, 80 lanes, cap 16, nap, same wave on 2026-12-23, one run each)

| | SP+EP `q-s80b` | PP `q-kb80m` | PP vs SP+EP |
|---|---|---|---|
| requests/s | 3.256 | 2.846 | -12.6% |
| tok/s per chip | 32,758 | 26,918 | -17.8% |
| interactivity p90 / p50 | 189.9 / 272.7 | 211.1 / 307.8 | +11.2% / +12.9% |
| mean TTFT | 5.5 s | 11.3 s | 2.1x longer |

PP's completed requests were smaller (113K against 121K tokens), which explains about 6 of the 18 points in tok/s per chip.
At 1P:1D with 40 lanes PP reached 95% of SP+EP's requests/s. PP rose from 2.274 to 2.846 requests/s on 2026-12-23 (different waves).

### 8.2 Why

Requests/s = new tokens/s ÷ new tokens per request. PP loses about 3% to 7% on the first and about 10% on the second.

**The stages stand still.** PP's kernel costs 28.5 µs per new token and stage against 45.6 µs for SP+EP, but a PP stage is inside a
forward 49.5% of the time against 83.4%. When saturated, the first stage loses:

| First stage, share of wall time | |
|---|---|
| requests queued, nothing launched, chip pool 85% locked or more | 13.9% |
| requests queued, nothing launched, cause unknown | 10.9% |
| all 8 in-flight slots taken (raising the limit did not help) | 16.7% |
| making room for prefixes loaded from host, which holds up the launch | about 11% |

PP finds only about 20% of its cached tokens on chips (SP+EP 55%), so it loads twice as much from host. A finished request holds its
memory 2.5 s (SP+EP 0.62 s).

**It computes more.** 5,851 new tokens per request against 5,263. The cache loses prefixes worth 578 tokens a request (SP+EP 137): 269 are
recalls refused as "too slow" by a wrong time estimate, 202 are a warm-up effect of 15-minute runs, 107 other.

**Newer, measured over the timed phase of `w-ctl80` (2026-12-25):** the first stage spends 64.6% of wall time waiting for one of the 8 in-flight
slots (partly while its own device is busy) and only 5.6% with requests queued but no memory. The table above came from an older run and an inferred
method: **trust these numbers over it.** A finished request's memory is held 1.9 s, 1.6 s of it waiting for the stage's own result, about one trip
through the pipeline. So the main loss is the time a batch takes through the eight stages, not memory.

### 8.3 The changes being tested

| Change | Expected (*estimate*) | State |
|---|---|---|
| **Recall time estimate** (`1efa73036b`): fixed plus per-page time over the last 8 pulls | up to +5% requests/s | reviewed; unit tests pass; recall check passed; **first AgentX pair +1.7% requests/s**, refused pages -90%. Needs three more pairs |
| **Load-ahead** (`64495494bb`): load the prefixes of queued requests while a stage waits for a result | up to about +5% (lowered from +4% to +10% after `w-ctl80`) | reviewed; unit tests pass; two recall checks had 0 failures but used it 3 times each. **Not cleared** |
| **Copy-ahead 1,048,576** (setting) | +3% to +8% | **rejected**: -4.5% requests/s in one pair; the time moved to host eviction |
| **Diagnostic lines** (`bcf7cc9c00`) | none | work live |

Open risks of load-ahead: its unit tests use a fake copy engine; it can wait on running forwards longer than the wait it hides behind
(watch `sync_wait`); on SP+EP a similar idea gave no gain. It can only act when requests are queued *and* memory is free, so if the
diagnostics show the queue is mostly blocked by memory, expect little from it.

## 9. What was tried

Adopted, all in the pinned tree: bigger host pool (80 GB a rank), push lead sized to the chips, write-back on every stage as SP+EP has it,
32 MiB landing copies (+8%), decode keeps served prompts on its chips, buffered hand-off with a per-stage memory reserve, no
transfer-slot limit. The last three together: +25% requests/s at 1P:2D.

**Do not repeat these without a new reason:**

| Tried | Result |
|---|---|
| Copy-ahead window 1,048,576 | -4.5% (one pair) |
| Pipeline depth 3 (more batches in flight) | -3.4%; takes chip memory |
| Six coordinating threads for the transfer | neutral |
| 24 transfer slots at 1P:1D | neutral |
| Stage drops an already covered recall offer without a vote | neutral (-2.4%) |
| Buffered hand-off without the memory reserve | -33% to -41%: it cut the chip pool to a third |
| Unlocking the decode-held prefix when a transfer starts | does not work: eviction goes leaf first, so nothing is freed |
| More than about 40 lanes per decode when the decode keeps prefixes | the decode pool cannot hold them; gain vanishes |
| Loading a prefix in pieces | no gain, from the code |
| Changing the eviction order, push cadence or push placement (SP+EP, 1P:1D) | neutral or worse |
| Fully optimized new decode kernel (head of PR #3020's decode part) | wrong answers on long prompts; use it up to its commit 16 |

Longer lists: `LESSONS.md` (what each day taught) and section "tried, not adopted" of `PP_PREFILL_IMPROVEMENTS.md`. **Search `MAIN_PORT.md`,
`LESSONS.md` and `README.md` for an idea before building it.**

## 10. What to do next

1. **Repeat the recall-time pair three more times**, control and change submitted together each time. Adopt it into the pinned tree if requests/s holds and
   interactivity is not lower on average (it was 2% to 4% lower in the first pair).
2. **Find what each stage waits for between forwards.** This is now the biggest item: a batch needs about 1.8 s through eight stages and the devices
   have a forward in flight only 58% of the time. Start from the saved logs of `w-ctl80` (no new run needed): input from the previous stage, cache
   copies, eviction, or host work before launch.
3. **Give load-ahead a recall check that uses it.** Both checks so far ran it 3 times: with `KVPOOL=2000000` every later round was served from chips, so
   nothing was loaded from host. It needs a chip pool smaller than one round *and* a queue; try `KVPOOL` between the two values used in
   `w8wave1225b.sh` and `w8wave1225c.sh` (*untested*). Pass: 20 or more load-aheads on every stage with equal counts, 0 failed, within 50 right
   answers of a control. Only then an AgentX pair.
4. If two or more arms gain, run the **combined tree** (`wt-pd-ppcand`): recall check first, then AgentX beside the pinned control.
   A tree becomes the pinned one (edit `BEST_TREE`, log it) only after unit tests, a recall check and an AgentX gain in the same hour.
5. **Shorten the hold of finished requests' memory:** low priority now. The hold is one trip through the pipeline and memory stalls are 5.6% of
   wall time, so step 2 comes first.
6. **Beat noise:** one pair shows a direction, not a size. Run four or more same-hour pairs of the best PP tree against SP+EP at 40 lanes 1P:1D
   and 80 lanes 1P:2D before claiming a percentage.
7. **Publish** full-length runs (3,600 s) on the per-dollar and frontier dashboard `d-98daa381-510e-4d1f-8641` (http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) under the tag
   `alisachen-muse-tpu7x-pd-frontier-pp8-prefill` (SP+EP points: `alisachen-muse-tpu7x-pd-frontier-spep-prefill`), with
   `cdkx job tag <job id> <tag>`. Tag after the job is deleted, then check that the tag stuck: tags set just before a delete can be lost.
8. **Read the new upstream PRs that overlap with this work before building anything more.** junyanxu opened #3098 to #3113 on 2026-12-24. By title
   (*not reviewed or measured by us*): #3110 lookahead load-back (compare load-ahead), #3107 load-back ordering and the KV fence, #3102 a per-stage
   reserve for the buffered hand-off, #3109 chunking, #3105 offload walk, #3112 transfer scheduling, #3113 a PP8 AgentX recipe. They may
   replace or conflict with our changes.
9. **Before each PP wave** check for a newer PP kernel and say in the report which one was used. Last check 2026-12-25: PR #3020 head
   `3adf07f62c`, identical to ours.
   ```bash
   cd /mnt/disks/scratch/alisachen/tmp/wt-pd-ppkb && git fetch -q upstream pull/3020/head && git diff --stat HEAD FETCH_HEAD -- \
     sglang_tpu/megakernels/muse_megakernel/prefill/pp sglang_tpu/attention/pallas/batched_rpa sglang_tpu/moe/pallas
   ```

*Estimate:* recall time and load-ahead together may not close the 12.6% gap; step 2 is probably needed to get level.

## 11. Rules

**Shared clusters**
- Tag every cdk job `agent-jobs,alisachen` (the launcher does). Write job and dash ids in full, always.
- Never delete or restart a job you did not launch. Delete your finished jobs after collecting.
- At most 64 chips on a cdk cluster while others queue. Never launch on nap when `napfree.sh` says 0 or less.
- No `kubectl apply`, `create`, `patch` or `delete` on cdk objects. Do not work around time limits, permission denials or terminal-only commands.
- Ask the owner before changing any bucket permission.
- Never kill processes you did not start; no `pkill`, no `killall`.

**Code**
- Push code only to the fork `alisachen-google/sglang-torchtpu`, never to `sgl-project`. The five branches of section 5.1 are public; ask before publishing others.
- **Any pull request to `sgl-project/sglang-torchtpu` is opened as a draft** (`gh pr create --draft`). Do not merge, and do not comment on others' PRs.
- Commit as `alisachen-google <280552753+alisachen-google@users.noreply.github.com>`, without co-author or tool trailers.
- No feature flags for our own features: they are the default of their mode. Tunables and measurement-only switches are fine.
- Never a bare `git stash` in these worktrees. No p-state 7 runs.

**A KV cache change must** evict nothing it is not meant to, keep answers correct, be free of deadlocks and races, be modular without
hard-coded sizes, and make no metric worse. Order: unit tests, recall check that really uses the change, AgentX.

**Comparisons**
- PP against SP+EP: only the prefill kernel (and what it forces) may differ. The decode-DRAM offload stays on.
- Never compare numbers from different clusters or hours. Compare with GPUs only at the same benchmark, metric and definition, with fresh data.
- A feature that lowers performance is a bug to diagnose, not a reason to drop the feature.
- Published runs must satisfy the InferenceX rules: the draft model is served as shipped (bf16).

**This repository is public.** No credentials, tokens, prompts, or benchmark logs containing prompts. Never mention it in
upstream issues or pull requests.

## 12. Traps

| Trap | What happens |
|---|---|
| Setting `DC_DRY` or `DC_RX` for `matched.sh` | It overrides both and submits a real job. Use `DRY=1` and `CCFROM=`. |
| Another `TREE` without the PP variables | The run silently uses old settings. |
| Editing a worktree while it is being submitted | The half-edited tree is what runs. |
| Editing a script while it runs | Bash reads it as it goes. Copy it first. |
| Watching jobs with `cdkx job list -A` | It lists active jobs only, so a finished one vanishes. Use `-n 60 -o json`. |
| `sleep` loops in the foreground | Run watchers in the background. |
| Believing a check that passed | Confirm from its log lines that the new code ran. |
| Reading one decode's log at 1P:2D | It once made half the pushes look missing. |
| GSM8K as the accuracy gate of a kernel | It does not see long-prompt errors. Use the 130K recall check. |
| Disk | Collected engine logs are 10 to 60 MB each and extracts can reach GB. Delete large extracts you made. |
| The older [`HANDOFF.md`](../benchmarks/2026-12-01-musespark-pd-perf-analysis/HANDOFF.md) (2026-12-02) | Out of date: branches, settings and numbers have all moved. |

## 13. Where everything is

| What | Where |
|---|---|
| Running log, newest last | `benchmarks/2026-12-01-musespark-pd-perf-analysis/MAIN_PORT.md` |
| PP summary: improvements, gap, next steps | `PP_PREFILL_IMPROVEMENTS.md` (same folder) |
| Numbers of the four runs of 2026-12-25 | `results-2026-12-25-pp-agentx.csv` (same folder) |
| Lessons by day | `LESSONS.md` (same folder) |
| Aggregated and GPU comparisons | `PD_VS_AGGREGATED_GAP.md`, `ROOFLINE_PD_VS_AGG.md`, `GLM_PD_COMPARISON.md` (same folder) |
| Script snapshot | `repro/pp-handoff/` (same folder) |
| Working scripts, your run records | your VM: `/mnt/disks/scratch/alisachen/ubench-muse/` (`jobs22.txt`, `*.collect.txt`, `stall/`) |
| CDK: install, first commands, errors | `handoff/cdk-install.md`, `handoff/install_cdk.sh` |
| Setup and check of a new VM | `handoff/setup_new_vm.sh` |
| Job outputs | `gs://cloud-devkit/jobs/<job id>/outputs` (cdk), `gs://ubench-logs/alisachen-tpu7x/muse-pd/<name>/outputs` (nap) |
| cdk manual | `~/cloud-devkit/skills/cdk/` in the team's recipes repository |

**Not verified in this handoff:** every gain marked *estimate*; the split of the memory hold under full load; anything about booked gsc windows after 2026-12-23.
