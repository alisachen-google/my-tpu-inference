#!/bin/bash
# capsweep_gsc.sh: 1P:1D on gsc (cdk, one-hour timed phase) with the decode capped at a small running count and
# enough lanes to keep it full: TTFT is traded for interactivity. The prefill keeps 16 running requests.
# Usage: [TREE=<tree>] [SFX=<sheet suffix>] capsweep_gsc.sh "<lanes>:<cap> <lanes>:<cap> ..."
set -u
H=$(date -u +%H); if [ "$H" -ge 21 ]; then echo "too close to 00:00 UTC ($H h): not submitting"; exit 1; fi
export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
PXA='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
PEA='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
DEA='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
T=${TREE:-/mnt/disks/scratch/alisachen/tmp/wt-main-best-offload}; SFX=${SFX:-capsweep}
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean: not submitting"; exit 1; }
for x in $1; do l=${x%%:*}; c=${x##*:}
  env MKTREE=$T PAX='\"hicache_swa_fraction\":0.3,\"max_running_requests\":16' DEX="$DEA" PX="$PXA" PEX="$PEA" bash repro/submkep.sh $l $c 3600 $SFX 2>&1 | tail -1 | cut -c1-90
done
