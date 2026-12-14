# Handoff: why the prefill KV cache hit rate drops at high concurrency

Written 2026-12-14 03:40 UTC for an agent with no prior context. Everything needed to continue is here or linked
from here. Statements are marked **measured**, **read from code** or **inferred**; do not promote an inferred one
without evidence.

## 1. The question

Muse Spark, prefill/decode-disaggregated (P/D) serving on TPU7x, AgentX benchmark. When one prefill engine serves
more than about 60 client sessions ("lanes", "concurrency"), its KV cache hit rate falls, it recomputes whole
prompts, and throughput goes **down** as load goes up. Find the mechanism, prove it per request, and fix it (code
or configuration) so that a conversation's prefix is still recoverable after it has been idle for minutes.

Why it matters: this is what stops the P/D curve from rising at high concurrency. One prefill delivers 1.96
requests/s at 48 lanes, 2.23 at 60, 2.04 at 76 and 1.80 at 88.

## 2. What is measured so far

One prefill, timed hour of 3,600 s, write policy `write_back`, KV offload to decode DRAM on.

| Run | Layout, lanes, decode cap | Hit rate | Cached tokens served from host | New tokens (whole run) | Prefill busy | Idle with requests waiting | Requests/s | tok/s per chip |
|---|---|---|---|---|---|---|---|---|
| `j-c17e7531-25a3-4826-8770` | 1P:2D, 48, 4 | 0.959 | 35% | 48.4M | 56.7% | 7.7% | 1.96 | 25,061 |
| `j-b1b6af5e-4c06-4724-b38d` | 1P:3D, 60, 4 | 0.952 | 54% | 61.0M | 69.0% | 19.8% | 2.23 | 19,649 |
| `j-cc14fe9e-debb-4f4c-bcc3` | 1P:3D, 76, 4 | 0.938 | 69% | 70.2M | 80.2% | 15.7% | 2.04 | 17,079 |
| `j-e8f486f1-4d2d-4323-b291` | 1P:3D, 88, 5 | 0.922 | 75% | 76.7M | 73.8% | 23.6% | 1.80 | 14,219 |
| `j-92806a43-77c6-4440-8abb` | 1P:2D, 84, 16 | 0.922 | 74% | 74.5M | 80.7% | 16.6% | 1.76 | 18,208 |
| `j-2c421f56-3dcd-4f63-af9e` | 1P:3D, 76, 4, `write_through` | 0.914 | 71% | 90.3M | 94.4% | 0.3% | 1.95 | 15,671 |

**Where the extra recompute is** (requests of the timed hour that computed 4,096 tokens or more new; prefill
"Recompute diag" lines):

| Cause | 48 lanes | 88 lanes | Change |
|---|---|---|---|
| A. no prefix found, prompt under 60K | 220 req / 4.8M tok | 246 / 5.1M | +0.3M |
| B. no prefix found, prompt 60K or more | 43 / 4.6M | 95 / 16.1M | **+11.5M** |
| C. prefix found, only the new tail computed | 783 / 7.5M | 853 / 9.4M | +1.9M |
| D. full KV found, sliding-window copy missing | 178 / 6.2M | 232 / 8.4M | +2.2M |

**A + B joined to the client's per-request log** (`repro/noprefix_join.py`):

| | 48 lanes | 88 lanes |
|---|---|---|
| first request of its conversation (nothing to recall) | 216 req / 6.5M tok | 234 / 7.4M |
| later turn, no earlier turn had half the prompt | 45 / 2.7M | 43 / 2.4M |
| **later turn whose prefix was lost** | **2 / 0.2M** | **64 / 11.3M** |

So the increase is prefixes that existed and were lost, not new sessions.

**What decides a loss** (measured on the 88-lane run, returning turns of 60K tokens or more):

- Idle time of the conversation: 0.1% lost when idle under 60 s; 13% to 23% at 170 to 310 s.
- **Not prompt size**: the same loss rate for 60K-200K prompts as for 200K and more. Prompts of 410K to 767K
  dominate the lost *tokens* only because they are large.
- Queue wait on the prefill, for turns idle 170 s or more: 0 of 120 lost when first scheduled within 30 s of
  arrival, 10% at 30 to 60 s, 26% to 39% at 60 s or more.
- Onset: 0 of 20 such turns lost before 00:49 UTC, 40 of 114 after 00:59 UTC. Each decode's window host pool
  (823,552 tokens) filled at 00:51 to 00:52 and its full host pool (13.23M tokens) at 00:53 to 01:03.
- Working set: 20M to 22M tokens per 300 s at 88 sessions, 12M to 15M at 48. The prefill host tier holds 12.30M
  tokens of full KV and is pinned full; the prefill device pool is 5.03M.
- Offload counters over the 88-lane run: pushes 2,060 started, 1,957 stored, 99 declined (all `prefix_missing`),
  1,044 tail pushes; recall offers 602, pulls 448 (86.6M tokens), `skipped_local_host` 91,
  **`filtered_offers` 2,950**. 602 - 448 - 91 leaves 63 offers with no counter.

**Feedback loop (inferred from the two results above):** more lanes -> longer queue wait -> more prefixes lost ->
more recompute -> longer queue wait.

**Ruled out**

- A size limit on a push or pull: 766,837 tokens is 2,996 pages of 256, under `SGLANG_RAIDEN_MAX_BLOCKS=3072`;
  loss is size-independent (measured).
- The recall going to a different decode than the push: the gateway's `manual` policy is sticky on the
  conversation id with a 4 h idle limit (read from configuration and `manual.rs:74`; not confirmed from a log).
- Removing the eviction wait: `write_through` takes prefill idle-with-requests-waiting from 15.7% to 0.3% and
  loses 4% to 8% throughput in three single-prefill pairs, because it recomputes 29% more (measured). The
  allocation reserve (branch `muse-main-defer-load`) removed the same wait with no throughput gain on 2026-12-12.
- A larger prefill host tier: `hicache_size` 144 does not start (`Not enough host memory available. Requesting
  100.80 GB but only have 99.58 GB free`, 2026-12-10). 72 GB per rank is the ceiling.

**Candidate mechanisms, read from code, not proven per request**

1. Decode side: once a decode's host pool is full, `write_back` reclaims host copies of device-resident nodes
   first (`python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:2412-2432`,
   `_reclaim_full_host_duplicates`). An offer needs the full path and a window in decode host RAM
   (`radix_host_ops.py:442-469`), so a reclaimed path is no longer offerable. Fits the onset at pool fill.
2. Prefill side: an offer is dropped ("filtered") when it is no longer than the coverage computed **once**, when
   the request is first seen in the bootstrap queue (`prefill_dram_prefix_puller.py:201-211, 273-283`;
   `dram_offload_channel.py:506-516`). Coverage is never refreshed and a covered path is not pinned (only recalled
   ones are, `:102`), so a prefix evicted during a 60 to 180 s wait leaves nothing to load and nothing recalled.
   Fits the queue-wait result; does not explain the absence of losses before the decode pools filled.
3. Eviction order: session refs appear to be off, so host eviction is plain LRU
   (`unified_cache/components/full.py:207-209, 266-296`). A stored push stamps the whole path as oldest on device
   and host (`prefill_dram_victim_pusher.py:297`, `radix_host_ops.py:393`), which makes a pushed conversation the
   next host victim.
4. `drop_subtree_no_host` under host pressure ("write_back: KV subtree dropped without backup",
   `unified_radix_cache.py:1366, 1463`): could not be checked, the saved diag filter drops that warning.

**In flight when this was written**

- `j-65c04449-f79e-4c62-9ca3`: 1P:3D, 76 lanes, cap 4, decodes run with `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`
  (tests mechanism 1; control `j-cc14fe9e-debb-4f4c-bcc3`). Prediction logged: lost-prefix tokens at least halved,
  hit rate 0.945 or more, requests/s +3% or more. Falsifier: lost-prefix tokens not 25% lower.
- Deferral tree at real load: `j-87cbbcad-360a-47fc-85da` (48 lanes), `j-70dbb66f-1f3b-4892-acc5` (60),
  `j-3d6762b8-49eb-4a9b-80e4` (76).
- A separate agent is working on cause D (missing sliding-window copy) on branch `muse-main-swa-slice-keep`,
  worktree `/mnt/disks/scratch/alisachen/tmp/wt-swa-keep` if it was created. Do not edit that worktree.

**The same offload on the synthetic stress test** (for a 12-minute reproducer, section 6): rounds 2/3/4 take
31.8 / 44.2 / 55.3 s with the offload off (`j-891acd7b-c0c5-4096-bc3e`, hit rate 0.538) and 21.3 / 17.2 / 17.2 s
with it on (`j-8c3cb780-ca01-4d84-91d9`, hit rate 0.717, 63 recalls). The stress test does **not** reproduce the
high-concurrency loss: its decode pool never fills.

## 3. The stack

- **Model / workload**: Muse Spark (hybrid sliding-window attention: some layers keep full-context KV, others a
  2,047-token window; DFlash draft model for speculative decoding). AgentX = replay of agentic session trees
  (root agent plus subagents) through `aiperf`; `concurrency` session trees are live at once; a lane cycles about
  every 24 s (think time + TTFT + generation). Typical prompt 125K to 155K tokens, a few sessions of 400K to 770K.
- **Hardware / cluster**: TPU7x, 4 chips (8 TensorCores, TP8) per engine pod. GKE cluster `bodaborg-tpu7x-gsc`
  reached through `cdk` (Cloud DevKit) with `CDK_CLUSTER=cloud-tpu-shared-capacity-gsc` and
  `KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc`, namespace `cloud-devkit-jobs`, `--log-mode k8s-sync-log`.
- **Recipe**: `musespark-pd-agentx-alisachen` in `~/cloud-devkit` (recipes repo). Image
  `us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c`; the
  serving tree is mapped over it with `--map-dir`.
- **Serving code**: SGLang TPU fork. Clone with many worktrees under `/mnt/disks/scratch/alisachen/`.

| Branch | Commit | Worktree | What |
|---|---|---|---|
| `muse-main-best-offload` | `cdc6c546b8` | `/mnt/disks/scratch/alisachen/tmp/wt-main-best-offload` | **the serving tree of every run above**; keep it clean, never edit it |
| `muse-main-defer-load` | `4323e74e50` | `/mnt/disks/scratch/alisachen/tmp/wt-main-defer` | + deferral of host loads, pin, 4-batch bound, allocation reserve (18 commits on top) |
| `muse-main-decode-hostgap` | `0e87d9e16f` | `/mnt/disks/scratch/alisachen/tmp/wt-main-loadahead` | + decode wait fixes (+1% to +1.5%) |

  The serving branch is published on the owner's public fork:
  https://github.com/alisachen-google/sglang-torchtpu/tree/muse-main-best-offload (head `cdc6c546b8`, 46
  commits on upstream `main` at `41b92ade17`). Get it with
  `git clone https://github.com/alisachen-google/sglang-torchtpu -b muse-main-best-offload`. The other two are on the fork too:
  https://github.com/alisachen-google/sglang-torchtpu/tree/muse-main-defer-load (`4323e74e50`, 18 commits on the
  serving branch) and https://github.com/alisachen-google/sglang-torchtpu/tree/muse-main-decode-hostgap
  (`0e87d9e16f`, 4 commits on the serving branch). Remotes there: `origin` = the fork, `upstream` = `github.com/sgl-project/sglang-torchtpu`.
- **Router**: with more than one decode the image's gateway routes: prefill policy `manual`, decode policy
  `manual`, `--assignment-mode=min_load`, routing key = the conversation's correlation id
  (`AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=1` on the client).

### Engine settings of a current run (read from the stored recipe of `j-65c04449-f79e-4c62-9ca3`)

Prefill environment:
```
SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1
SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1   SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1
SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON=1   SGLANG_TPU_HICACHE_FREE_AHEAD=262144
SGLANG_RAIDEN_HOST_POOL_GB=96   SGLANG_RAIDEN_MAX_MODEL_LEN=1048576   SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600
MUSE_PD_PREFILL_TP8=1  MUSE_PD_MK_PREFILL=1  MUSE_PD_PROFILE=4:4:64  MUSE_PD_QBLOCK=256
MUSE_PD_ARGS_JSON={"hicache_size":72,"hicache_swa_fraction":0.3,"max_running_requests":16,"ep_size":8,"hicache_write_policy":"write_back"}
diagnostics: SGLANG_CACHE_WAIT_DIAG=1  SGLANG_RECOMPUTE_DIAG_MIN_TOKENS=4096  SGLANG_SCHED_STAGE_LOG=1  MUSE_DIAG_LOG=1
```
Decode environment:
```
SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1 (inside MUSE_PD_ENV_JSON)
SGLANG_RAIDEN_HOST_POOL_GB=96   SGLANG_RAIDEN_MAX_BLOCKS=3072   SGLANG_DECODE_MAX_TRANSFER_REQS=12
MUSE_PD_PROFILE=4:4:64 (max running requests : verify width : stream interval)   MUSE_PD_SAL_DRAFT=1
SGLANG_TPU_SPEC_H2D_NONBLOCKING=1
```
Base configuration of both engines: `benchmark/tpu/recipe/configs/muse_spark/agentic.py` in the serving tree
(`hicache_ratio` 2.0, `hicache_write_policy` `write_back`, fp8 KV, page size 256).

## 4. How the cache and the offload work

**Tiers on the prefill** (code: `python/sglang/srt/mem_cache/unified_radix_cache.py`,
`unified_cache/unified_tree_core.py`, `unified_cache/components/{full,swa,base}.py`):

| Tier | Size (measured from start-up lines) | Notes |
|---|---|---|
| Device (HBM) full-KV pool | about 5.0M tokens | about a third is locked by requests in the pipeline |
| Device window pool | 319,488 tokens | sliding-window slices |
| Host ("HiCache") full KV | 12.30M tokens (72 GB per rank, window share 0.3) | cannot grow |
| Host window pool | about 0.4M to 0.8M tokens | |

- Device eviction happens only on demand (a request needs room), least recently used, leaf first. Under
  `write_back` a victim with no host copy is copied to host first and the scheduler waits for the copy; with a
  host copy the pages are freed at once. "Copy ahead" backs up likely victims early; "free ahead" releases
  acknowledged ones early.
- Host eviction also happens only on demand, on nodes that live on host alone and are not pinned; a victim is then
  gone from both tiers.
- A returning conversation: match in the radix tree; load the part that is on host back to the device ("load
  back"); compute only what is not cached.

**KV offload to decode DRAM** (code: `sglang_tpu/disaggregation/decode_dram_offload/`:
`prefill_dram_victim_pusher.py`, `prefill_dram_prefix_puller.py`, `dram_offload_channel.py`, `radix_host_ops.py`):

- The decode already receives each request's KV from the prefill (P/D transfer over "raiden") and keeps it in
  its own host pool (`SGLANG_RAIDEN_HOST_POOL_GB`, 96 GB, 13.23M tokens of full KV plus an 823,552-token window
  pool per decode).
- **Push**: when the prefill is about to evict a path from its host tier, the pusher sends what the decode does
  not already hold ("tail push") and marks the path as held by that decode.
- **Recall**: when a request arrives whose prefix is not on the prefill, decodes that hold it make an *offer*;
  the puller takes an offer longer than the prefill's own coverage and pulls the pages back.
- Counters are logged every 30 s on the prefill as `[dram-offload] push ...` and `[dram-offload] recall ...`.
  There is **no per-push, per-offer or per-eviction log line**; that is the main gap for proving the mechanism.

## 5. Where everything is

**Run artefacts** (every job id is a cdk job; use the full id):

- `gs://cloud-devkit/jobs/<id>/recipe.yaml`: the submitted JobSet (all settings).
- `gs://cloud-devkit/jobs/<id>/outputs/**/diag-prefill.txt.gz`: prefill log. Rank-0 scheduler lines contain
  ` TP0 EP0 PID`; the file also holds a very large device log (lines starting with `I12`). Always filter first:
  `gsutil cat <f> | zcat | grep ' TP0[ \]]'`.
- `.../diag-decode.txt.gz` (one per decode pod), `.../engine_metrics.txt.gz` (Prometheus samples once a minute,
  server pod 0), `.../router.log`.
- `.../bench/conc_<lanes>/aiperf_artifacts/profile_export.jsonl`: one record per client request
  (`metadata.x_correlation_id` = conversation, `root_correlation_id`, `turn_index`, `agent_depth`,
  `request_start_ns`, `request_end_ns`, `benchmark_phase`; `metrics.input_sequence_length.value`,
  `time_to_first_token`).
- `gs://cloud-devkit/jobs/<id>/logs/**`: container stdout. Perfetto link `go/cdk-perfetto/<id>` covers start-up
  only; `repro/diag2perfetto.py` builds a trace of the timed hour from the diag file.
- Dashboard of the curves: `go/cdk-portal/dash/d-98daa381-510e-4d1f-8641`.

**Log lines to know** (prefill, rank 0):

- `Prefill batch, #new-seq, #new-token, #cached-token, #hbm-hit-token, #host-hit-token, ... #queue-req`
- `Recompute diag: rid= isl= waited= full_kv_hit= swa_branch= host_promised= host_loaded= prefix= uncached=`
  (first line per `rid` is the state at match time; later lines as chunks are computed)
- `Cache wait diag over <n>s: <timer> <count> / <ms> ms; ...; tokens: ...` (eviction and copy waits)
- `[dram-offload] push ...`, `[dram-offload] recall ...`

**Scripts** (this directory, `repro/`; all read stdin or a gs path, none download):

| Script | Use |
|---|---|
| `kvflow.py` | `... | grep ' TP0[ \]]' | python3 repro/kvflow.py`: hit rate, tokens from device / host, backups, waits, offload counters |
| `pfgaps.py [WIN]` | prefill diag on stdin: busy share, idle with requests waiting, idle with the queue empty |
| `noprefix_join.py <recompute lines> [out] < profile_export.jsonl` | splits no-prefix requests into new conversations and lost prefixes |
| `emstat.py <engine_metrics.txt.gz>` | per-engine gauges and counters over a window |
| `gscres.sh <job> <chips>` | headline result of a run |
| `hi_intv_gsc.sh "<lanes>:<cap>:<decodes>"` | submit a 1P:nD run (env `TREE=`, `SFX=`, `DEXTRA=` extra decode env, `WPOL=`) |
| `ratio_gsc.sh "<np>:<nd>:<lanes>:<cap>"` | submit a multi-prefill run |
| `kvstress_gsc.sh <tree> <suffix> [host GB] [offload 1|0]` | 12-minute stress test of the cache |
| `gscwait.sh <ids file>` | wait for runs (run it in the background) |

**Extracts already made** (`data/kv-hit-highconc/`): `rc.<job>.txt.gz` (all Recompute diag lines of the 48- and
88-lane runs), `lost.<job>.txt` (`uncached rid isl` of each lost-prefix request, largest first),
`off.j-e8f486f1-4d2d-4323-b291.txt.gz` (offload counter lines), `trace_agent_join.py` (the idle-time / queue-wait
join used for section 2). More extracts on the VM: `/mnt/disks/scratch/alisachen/tmp/lad/bub/`
(`cli.*.txt`, `dec*.tp0.*.gz`, `pf.batch.*.gz`).

**Logs of record**: `MAIN_PORT.md` (chronological, every run with prediction and result; the entries of
2026-12-14 are this investigation), `LESSONS.md` (sections J and L on the window-slice loss, "OFFLOAD_TRACE"),
`WRITE_BACK_JOURNEY.md` (the eviction-wait work), `README.md` section 19 (state of the three TPU curves). Grep
them before deriving anything; several "obvious" levers are already closed there.

## 6. How to run things

```bash
export PATH="$HOME/bin:$PATH"            # cdkx wrapper adds the agent ack code to every cdk call
export KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc

# headline of a finished run
bash repro/gscres.sh j-e8f486f1-4d2d-4323-b291 16

# cache flows and offload counters of its prefill
f=$(gsutil ls "gs://cloud-devkit/jobs/j-e8f486f1-4d2d-4323-b291/outputs/**/diag-prefill.txt.gz" | head -1)
gsutil cat "$f" | zcat | grep ' TP0[ \]]' | python3 repro/kvflow.py

# lost prefixes: recompute lines, then the join with the client log
gsutil cat "$f" | zcat | grep ' TP0[ \]]' | grep 'Recompute diag' > rc.txt
p=$(gsutil ls "gs://cloud-devkit/jobs/j-e8f486f1-4d2d-4323-b291/outputs/**" | grep 'profile_export.jsonl$')
gsutil cat "$p" | python3 repro/noprefix_join.py rc.txt lost.txt

# a new one-hour run: 1 prefill, 3 decodes, 76 lanes, decode cap 4, from another tree, extra decode env
TREE=/path/to/clean/worktree SFX=mytag DEXTRA='\"SOME_ENV\":\"1\"' bash repro/hi_intv_gsc.sh "76:4:3"

# the 12-minute stress test (24 conversations of 128K growing each round, 8 at a time, 16 GB prefill host)
bash repro/kvstress_gsc.sh /path/to/clean/worktree mytag 16 1
```

A code change is tested in this order: CPU unit tests of the cache (`git ls-files | grep -i 'test.*\(hicache\|unified\|swa\|radix\)'`),
then the stress test, then one AgentX hour next to its control.

## 7. Suggested next steps

1. **Add the missing log lines** (diagnostic only, default off) and rerun 76 or 88 lanes: per push (path tokens,
   decode, outcome), per offer (decode, offered length, prefill coverage, taken / filtered and why), decode host
   eviction or reclaim of a path it received by push, prefill host eviction with a "held by a decode" mark. Then
   follow the 64 lost requests of an hour one by one. This is what turns "inferred" into "measured".
2. Read the result of `j-65c04449-f79e-4c62-9ca3` (mechanism 1). If lost-prefix tokens fall, make it the decode's
   default behaviour for pushed paths rather than a switch.
3. Mechanism 2: recompute coverage when the offer is taken, or host-lock the covered path from first sight until
   admission. Needs code and the stress test extended so that requests wait 60 s or more in the queue.
4. Mechanism 3: do not stamp a pushed path as oldest on the prefill host, or evict by session recency.
5. Check the dropped warning of mechanism 4 by adding `dropped without|TTL eviction` to the recipe's diag grep.
6. Whatever fixes the loss, show it on the hit rate **and** on requests/s at 76 to 88 lanes; a hit-rate gain that
   does not raise the request rate is not a result.

## 8. Rules that apply to this work

- Tag every cdk job `agent-jobs,alisachen`; write job and dash ids in full, always. Delete your own finished
  jobs once their outputs are read; never delete or restart anyone else's.
- No `kubectl apply/create/delete/patch` on cdk objects (read-only `get` / `describe` is fine). Never print or
  modify `~/.cdk.ini`; never regenerate a kubeconfig with `gcloud`.
- Never use `pkill`, `killall` or `pgrep | xargs kill`; never kill a process you did not start; never bare
  `git stash`.
- Submit only from a clean worktree nobody is editing; one worktree per change; never edit
  `wt-main-best-offload`.
- A timed hour (and the warm-up before it) must not cross 00:00 UTC: every cached prefix is lost at midnight.
  `hi_intv_gsc.sh` refuses after 21:00 UTC.
- On gsc: pass `MODEL_STORAGE_SIZE=704Gi` (the scripts do), keep to roughly 60 to 90 engine pods at once, and
  check `kubectl -n cloud-devkit-jobs get pvc` after a wave.
- Disk: `/mnt/disks/scratch` has under 1 GB free and `/tmp` is a 7.9 GB tmpfs. Stream logs, never download them.
  Python is 3.8; the VM has 4 cores.
- Before a run: write the prediction and what would falsify it in `MAIN_PORT.md`; after it: the result against
  the prediction, then commit and push. Single runs differ by up to 10% at multi-engine layouts: about three runs
  a side before claiming a throughput difference there.
- KV cache fixes must: not evict other full KV or window state; keep KV results exact; introduce no deadlock or
  race (copies are asynchronous; pages may not be reused before a copy has read them); be modular with no
  hard-coded model constants; cause no regression on any metric. No on/off feature flags for our own features
  (numeric tunables and diagnostics are fine). Anything that changes batching, eviction or selection must be
  deterministic across the 8 ranks.
- Code: commit as `alisachen-google <280552753+alisachen-google@users.noreply.github.com>`, no attribution or
  co-author lines. Push code only to the owner's fork, never to `sgl-project`; PRs are opened as drafts from the
  fork and not merged. Never mention this results repository in an upstream PR, issue or comment.
- No p-state 7 runs. Time to first token may rise; report it, never gate on it.
