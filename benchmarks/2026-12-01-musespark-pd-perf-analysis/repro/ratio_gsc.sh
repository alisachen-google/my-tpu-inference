#!/bin/bash
# ratio_gsc.sh "<np>:<nd>:<lanes>:<cap> ...": P/D layouts of any size on gsc (cdk, one-hour timed phase).
# <np> prefills (16 running each) and <nd> decodes capped at <cap> running requests. More than one prefill uses the
# active-session proxy; one prefill with several decodes uses the image's gateway (manual + min_load). An idle pod
# is added when the engine count is odd (gsc slices hold two hosts). Caps above 16 add exact-row plans for 80 and
# 96 rows.
set -u
# LATE_OK=1 skips the 21:00 UTC cut-off; use it only with a guard that deletes a run whose warm-up or timed hour touches 00:00 UTC.
H=$(date -u +%H); if [ "$H" -ge 21 ] && [ "${LATE_OK:-0}" != 1 ]; then echo "too close to 00:00 UTC ($H h): not submitting"; exit 1; fi
export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
# WPOL=write_through sets the prefill cache write policy (default write_back) and adds "wt" to the run name.
WPOL=${WPOL:-}
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
PXA='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
PEA='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
T=${TREE:-/mnt/disks/scratch/alisachen/tmp/wt-main-best-offload}
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean: not submitting"; exit 1; }
for x in $1; do IFS=: read -r np nd l c <<< "$x"
  xr="24,48"; [ "$c" -gt 16 ] && xr="24,48,80,96"
  DEA='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"'$xr'\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
  idle=""; [ $(( (np + nd) % 2 )) = 1 ] && idle="IDLE_PODS=1 "
  # Each engine pod gets its own model volume: 506 GiB of weights plus the compile cache. The regional disk quota
  # is shared by everyone, so ask for what is needed, not the recipe's 1,024 GiB.
  rx="MODEL_STORAGE_SIZE=${MSZ:-704Gi}"; kind=gateway; [ "$np" -gt 1 ] && kind=stickyproxy
  if [ $((np + nd)) -gt 2 ]; then
    rx="$rx ${idle}ROUTER_KIND=$kind ROUTER_PREFILL_POLICY=manual ROUTER_DECODE_POLICY=manual ROUTER_EXTRA=--assignment-mode=min_load,--log-level=warn CLIENT_ENV={\"AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID\":\"1\"}"
  fi
  env NP=$np ND=$nd ${WPOL:+WP=$WPOL} ${rx:+RX="$rx"} MKTREE=$T PAX='\"hicache_swa_fraction\":0.3,\"max_running_requests\":16' DEX="$DEA" PX="$PXA" PEX="$PEA" bash repro/submkep.sh $l $c 3600 "r${np}p${nd}d$([ "$WPOL" = write_through ] && echo wt)" 2>&1 | tail -1 | cut -c1-90 | sed "s/\$/ | prefills $np decodes $nd lanes $l cap $c chips $((4 * (np + nd)))/"
done
