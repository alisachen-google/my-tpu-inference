#!/bin/bash
# nap_batch2.sh: multi-engine P/D with small decode caps on the nap queue (45-minute timed phase), prefill kept at
# 16 running requests. Refuses to start if a timed phase could cross 00:00 UTC.
set -u
H=$(date -u +%H); if [ "$H" -ge 21 ]; then echo "too close to 00:00 UTC ($H h): not submitting"; exit 1; fi
export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX CDK_CLUSTER KUBECONFIG
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
PXA='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
PEA='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
DEA='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
U=/mnt/disks/scratch/alisachen/ubench-muse/ub_run.sh; T=/mnt/disks/scratch/alisachen/tmp/wt-main-best-offload
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean: not submitting"; exit 1; }
# go <name> <NP> <ND> <lanes> <cap> <seconds> <router: gateway|stickyproxy>
go(){ n=$1; np=$2; nd=$3; l=$4; r=$5; d=$6; k=$7; if [ $(( (np+nd)%2 )) = 1 ]; then idle="IDLE_PODS=1 "; else idle=""; fi
  env NP=$np ND=$nd RX="${idle}ROUTER_KIND=$k ROUTER_PREFILL_POLICY=manual ROUTER_DECODE_POLICY=manual ROUTER_EXTRA=--assignment-mode=min_load,--log-level=warn CLIENT_ENV={\"AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID\":\"1\"}" MKTREE=$T PAX='\"hicache_swa_fraction\":0.3,\"max_running_requests\":16' DEX="$DEA" PX="$PXA" PEX="$PEA" bash $U $n repro/submkep.sh $l $r $d $n 2>&1 | tail -1 | cut -c1-70; }
ALL=("$@")
for spec in "${ALL[@]}"; do read -r n np nd l r d k <<< "$spec"; go "$n" "$np" "$nd" "$l" "$r" "${d:-2700}" "${k:-stickyproxy}"; done
