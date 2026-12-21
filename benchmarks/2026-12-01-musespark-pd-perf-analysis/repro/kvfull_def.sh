#!/bin/bash
# kvfull_def.sh <tree> <suffix> <host GB> <offload> [env both K=V,..]: kvstress_def.sh with a load that keeps the decode at its cap: FULLN prompts of FULLPAIRS pairs, all at once, no growth, no fresh prompts, long answers.
# (24 conversations of 128K that grow by about 4K a round, 8 at a time, 4 rounds, 48 fresh short prompts a round),
# with the serving environment of the current P/D runs. Offload = KV offload to decode DRAM (decode pool 96 GB).
set -u; export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
T=$1; sfx=$2; hc=${3:-16}; off=${4:-1}; penv=${5:-}
# VERQ=<n>: verify (draft) tokens of the decode profile (default 4). KVCAP=<n>: decode running cap (default 16).
# KVDEC=K=V,K=V: more decode environment only.
[ -n "${VERQ:-}" ] && export VQ=$VERQ
export MB=3072 DIAG=1 HC=$hc SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
export PX='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"'$off'"'
export PEX='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"'$off'\"'
export DEX='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"'$off'\"'
for kv in $(echo "$penv" | tr ',' ' '); do x=',\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; PEX="$PEX$x"; DEX="$DEX$x"; done; export PEX DEX
for kv in $(echo "${KVDEC:-}" | tr ',' ' '); do DEX="$DEX"',\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; done; export DEX
export PAX='\"hicache_swa_fraction\":0.3'
# KVCC=<job id>: restore the compile archive of that job if its key matches (default: the AgentX runs' source).
# KVSAVE=1: archive this job's compile cache to its outputs (for a tree with an edit under sglang_tpu, whose key misses).
# Runs through dc_run.sh (model volume on a Hyperdisk by default).
export KVCONC=${FULLN:-40} KVROUNDS=4 KVFRESH=0 KVGROW=0 KVN=${FULLN:-40} KVPOOL=${FULLPOOL:-3500000} DC_RX="${KVCC:+COMPILE_CACHE_FROM=$KVCC}${KVSAVE:+ COMPILE_CACHE_SAVE=true}"
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean"; exit 1; }
KVRUN="bash /mnt/disks/scratch/alisachen/ubench-muse/dc_run.sh kv128k-$sfx" bash /mnt/disks/scratch/alisachen/ubench-muse/kvfull_fast.sh $T 128k $sfx 2>&1 | tail -2 | cut -c1-140
