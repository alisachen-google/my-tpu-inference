> **Superseded.** This note is from 2026-12-02 to 12-06. Continue from
> [`handoff/muse-pp-prefill-2026-12-25.md`](../../handoff/muse-pp-prefill-2026-12-25.md); branches, settings and numbers below are out of date.

# Handoff: Muse Spark P/D on TPU7x (prefill optimization)

Written 2026-12-02 22:50 UTC for the agent that continues this work. Read this file first, then
`PREFILL_PD_OPTIMIZATION.md` (goal, runs, roofline gap, strategy). `JOURNAL.md` has the evidence for every number
(entries numbered up to 45; `ROOFLINE_PD_VS_AGG.md` compares P/D with aggregated at the floor), `JOBS.md` the job list.

## 1. Where things stand

- Goal: raise the P/D curve (`metrics.token_throughput_per_chip` against `metrics.p90_interactivity_tok_s`) toward
  TPU aggregated (43,552 tok/s/chip at 115.5) and GPU VR200 (165,142 at 120.3).
- Best P/D point (2026-12-06): 28,405 tok/s/chip at 113.8, mean of `j-36374c3f-5861-4fb2-8fb8`,
  `j-d2ea37df-10f2-485f-a9c4` and `j-a03edb7e-31df-481b-b5b5` (concurrency 48, cap 16). Gap to aggregated 1.53x.
  Two configuration gains got there from 24,485 at 115.6: prefill host pool 76 GB (+11%) [entries 60, 62, 66] and
  early close of the pipeline transfer, `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1` (+4.1%) [entries 68, 69]. Both are
  the defaults of `benchmark/tpu/recipe/configs/muse_spark/agentic.py` on `musespark-pd-prefill-wb`.
- The prefill is the bottleneck. Its tick is 246 ms; 190 ms fills the decode, 140 ms is parity with aggregated.
- Every configuration lever tried on the prefill is null. What is left is kernel work (global attention first,
  then the expert `gmm_v2`) and the chunk size.

## 2. Code pickup points

All local code is pushed. Nothing below exists only on the analysis VM.

### 2.1 Serving code: two branches on the fork `alisachen-google/sglang-torchtpu`

A P/D job runs two trees, one per pod, on one image.

| role | branch | head | base | on the VM |
|---|---|---|---|---|
| prefill (PP8, write-back, no megakernel) | `musespark-pd-prefill-wb` | `eb2d5df71c9760d89d085c34628fada3caf8955a` | `be53364f9d` (KV offload series, 40 commits over upstream `eb503fb387`) | `/mnt/disks/scratch/alisachen/sglang-agentx-wb` |
| decode (TP8, megakernel v2) | `musespark-pd-decode-mkv2` | `8fb8a184e3b2e5797090ec4ae6f4c34c36778fd9` | upstream `dcc5fd2f60` (#2532) + 5 `local:` commits | `/mnt/disks/scratch/alisachen/sglang-musesub2` (local branch `musesub2-pd`) |

```bash
git clone https://github.com/alisachen-google/sglang-torchtpu.git sglang-prefill
git -C sglang-prefill switch musespark-pd-prefill-wb
git clone https://github.com/alisachen-google/sglang-torchtpu.git sglang-decode
git -C sglang-decode switch musespark-pd-decode-mkv2
```

What the head commit of the prefill branch adds over its base (all inert unless the env var is set):

| file | what | switch |
|---|---|---|
| `benchmark/tpu/recipe/configs/muse_spark/agentic.py` | P/D knobs: JSON into server args and runtime env | `MUSE_PD_ARGS_JSON`, `MUSE_PD_ENV_JSON` |
| `python/sglang/srt/managers/scheduler_components/metrics_reporter.py` | per-batch prefill trace, local file copied to the output dir every 60 s | `MUSE_PREFILL_BATCH_TRACE=<dir>` |
| `python/sglang/srt/managers/schedule_policy.py` | context-sweep ordering; no gain measured, keep off | `MUSE_PREFILL_CTX_SWEEP=1` |
| `sglang_tpu/attention/pallas/batched_rpa/transposed.py`, `kernel.py` | ablation switches for the attention microbench | `SGLANG_TPU_RPA_ABLATE=qk\|exp\|pv\|pv8` |
| `test/manual/tpu/bench_muse_prefill_rpa.py` | global and window attention microbench | |
| `sgl-model-gateway/.../mini_lb*.py`, `router_args.py` | mini-lb session header | |

Where to start editing for the kernel work:

- Global attention: `sglang_tpu/attention/pallas/batched_rpa/transposed.py`, function `tile` (the loop over KV
  heads, query chunks and key chunks; `acc_ref[kv_head, :, cs]` is updated per key chunk).
- Experts: `gmm_v2` and `fused_moe_op.py`, tiles in `tuned_block_sizes.py` (`GMM_V2_TUNED_BLOCK_SIZES`).
  The expert microbench is not on the branch: apply `repro/prefill-tree.gmm-bench.patch`. Do not apply
  `repro/prefill-tree.gmm-experiments.patch` to a serving tree (both of its switches are slower).
- PP hand-off: `sglang_tpu/pp_wave.py`.

Not pushed anywhere else: nothing went to `sgl-project/sglang-torchtpu`. PR 2202 there stays a draft.

### 2.2 Recipes, scripts, analysis: this repo, `benchmarks/2026-12-01-musespark-pd-perf-analysis/`

| what | file |
|---|---|
| P/D serving recipe (`musespark-pd-agentx-alisachen`) | `repro/musespark-pd-agentx.jsonnet` |
| microbench recipe (`muse-mk-bench-alisachen`) | `repro/muse-mk-bench.yaml` |
| registration of both in `recipes.yml` (on cloud-devkit `f3eb3cea`) | `repro/cloud-devkit.recipes-yml.diff` |
| submit a P/D run | `repro/submix.sh <conc> <running> <duration> <suffix>`; variants `submix_pftrace.sh` (batch trace), `submix_hc.sh` (host pool GB), `submix_pa.sh` (prefill server args JSON) |
| collect a run (publish result, save logs, delete job) | `repro/autofin.sh <job id>` |
| attention microbench | `repro/rpabench.sh <tag> "<env exports or true>" "<args>"`, `repro/rpawait.sh <job id>` |
| expert microbench | `repro/gmmbench.sh`, `repro/gmmwait.sh` |
| window attention and small-ops attribution | `repro/opsbench.sh`, `repro/opswait.sh`, `repro/pf_ops_attr.py`, `repro/pf_ops_seg.py` |
| prefill work per request, recompute analysis | `repro/pfwork.py`, `repro/recomp.py` |

The recipes live outside the shared recipes repo: copy the two files to
`recipes/experimental/<you>/` in your cloud-devkit checkout and apply the `recipes.yml` diff. The scripts carry
VM paths (`/mnt/disks/scratch/alisachen/...`); change the two `--map-dir` sources to your clones.

Image for both pods:
`us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg`.

### 2.3 Cluster settings (gsc)

`CDK_CLUSTER=cloud-tpu-shared-capacity-gsc`, a kubeconfig for that cluster, `--log-mode k8s-sync-log`, recipe
overrides `TPU_TOPOLOGY=2x2x2 MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none`. A run takes about 45 min
of startup, 20 min of warmup and 3600 s timed. Tag every job `agent-jobs,alisachen`.

## 3. Open at handoff

1. The two serving runs open at the first handoff are collected and deleted [entries 42, 43]:
   8192-token chunks are slower (`j-dfacb535-0e51-4248-bbc6`: 22,406 tok/s/chip at 151.3, mean TTFT 21.0 s against
   24,485 at 115.6, 15.6 s) and dropped; an 80 GB host pool at concurrency 64 (`j-c0c11280-f7ff-46e6-97bc`:
   19,839 at 105.6) is +38% over 60 GB but under the concurrency-48 point. The prefill computes about 10K tokens/s
   in every run; only a shorter tick moves the curve.
2. Next experiments, in order (`PREFILL_PD_OPTIMIZATION.md` section 6): attention with a larger query block and the rolled loop [entry 44: 25% of the kernel is empty grid steps]; QK stage; small ops; fusion probe.
3. Anvil (kernel microbench service with xprof and LLO per case) would replace the cdk microbench loop. Its
   controller (`172.27.0.4`, ports 50060 and 50070) is reachable only inside its VPC; the analysis VM is not in it.
   Its public recipes `muse_spark_prefill_*` and the results bucket
   `gs://cloud-tpu-inference-test-anvil-results/sweeps` are the starting point. Cases must compile on CPU only, so
   the two bench scripts need porting to its `JaxBenchCase` form.
4. `README.md` sections 1 to 3 and 9 predate the v2 decode curve; `PREFILL_PD_OPTIMIZATION.md` is current.

## 4. Rules that cost time when broken

- Anything that reorders or regroups prefill batches under PP must be identical on all 8 ranks: depend only on
  queue contents and position, never on a clock. A per-process timestamp crashed the prefill
  (`write_back duplicate-reclaim victims diverged across PP/TP ranks`) [entry 32].
- A file written to the gcsfuse output dir appears only on close; a killed pod loses it. Write locally and copy.
- Prefill `hicache_size` is per rank: 8 x size + about 100 GB must stay under the 804 GiB cgroup limit (80 GB
  fits, 90 GB does not).
- One microbench variant per job: the compile cache ignores an override in a second run of the same process.
- No cdk nodepool pins, no p-state 7 runs, no gating on a 5 s TTFT.
- Dropped and not to be retried in another form: TP8 megakernel prefill; the submission tree's PP8 prefill;
  prefill in-flight limit; smaller prefill compile sizes; context-sweep ordering; cost-equalized chunking; 2P1D;
  a larger host pool at concurrency 48; 8192-token chunks.
