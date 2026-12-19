#!/bin/bash
# kvslots_nap.sh <tree> <name<=20> [transfer limit=3 [long transfer limit [decode env K=V,K=V]]]: accuracy check for the decode's transfer
# slots on the nap ubench queue (RUNNER=<runner script> sends it elsewhere, e.g. dc_run.sh for the default cdk cluster). The static stress test of repro/kvfast.sh (24 conversations of 128K that grow by about 4K a round, 8 at a
# time, 4 rounds, 48 fresh short prompts a round, known answers, temperature 0, real acceptance) with the decode's
# transfer limit set low enough that slots of both kinds fill at 8 requests at a time: round 1 sends cold 128K
# prompts (long transfers), later rounds and the fresh prompts are short transfers.
# With SGLANG_DECODE_SHORT_TRANSFER_TOKENS=1000000 as decode env every prompt is taken for a short transfer, so the
# cold 128K prompts hold short slots while the fresh prompts pass them: the path of transfers that outlast their slot.
# Run the unchanged tree first (the control fixes the pass criterion), then the changed tree, same arguments.
# Score: repro/kvfast_score.py <pairs> <prompts> control=<bench log> change=<bench log>.
set -u; export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
T=$1; name=$2; lim=${3:-3}; long=${4:-}
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
export PX='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
export PEX='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
export DEX='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"'$lim'\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
[ -n "$long" ] && DEX="$DEX"',\"SGLANG_DECODE_MAX_LONG_TRANSFER_REQS\":\"'$long'\"'
for kv in $(echo "${5:-}" | tr ',' ' '); do DEX="$DEX,"'\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; done
export PAX='\"hicache_swa_fraction\":0.3,\"schedule_policy\":\"lpf\"' DAX='\"schedule_policy\":\"lpf\"'
export KVCONC=8 KVROUNDS=4 KVFRESH=48 KVFRESHPAIRS=150 KVGROW=700 KVN=24
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean"; exit 1; }
KVRUN="bash ${RUNNER:-/mnt/disks/scratch/alisachen/ubench-muse/ub_run.sh} $name" bash repro/kvfast.sh $T 128k $name 2>&1 | tail -2 | cut -c1-140
