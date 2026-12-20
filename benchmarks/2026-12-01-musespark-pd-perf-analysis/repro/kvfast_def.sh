#!/bin/bash
# kvfast_def.sh <tree> <128k|256k> <suffix> [decode env K=V,K=V]: the fast KV accuracy check (repro/kvfast.sh) on the default cdk cluster with the serving
# environment of the current P/D runs. Prints the job line. Score later with repro/kvfast_score.py.
set -u; export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
export PX='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
export PEX='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
export DEX='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
export PAX='\"hicache_swa_fraction\":0.3'
# VERQ=<n>: verify (draft) tokens of the decode profile (default 4). KVCAP=<n>: decode running cap (default 16).
# KVCC=<job id>: compile archive to restore (default: the AgentX runs' source). Runs through dc_run.sh.
[ -n "${VERQ:-}" ] && export VQ=$VERQ
export DC_RX="COMPILE_CACHE_FROM=${KVCC:-j-a88fe12c-3d6d-4fca-90fb}"
T=$1; [ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean"; exit 1; }
for kv in $(echo "${4:-}" | tr ',' ' '); do DEX="$DEX,"'\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; done; export DEX
KVRUN="bash /mnt/disks/scratch/alisachen/ubench-muse/dc_run.sh kv$2-$3" bash repro/kvfast.sh $T $2 $3 2>&1 | tail -2 | cut -c1-110
