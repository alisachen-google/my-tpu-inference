#!/bin/bash
# hi_intv_gsc.sh "<lanes>:<cap>[:<decodes>[:<verify>[:<decode policy>]]] ...": high-interactivity P/D points on gsc
# (cdk, one-hour timed phase). One prefill (16 running) in front of <decodes> decodes capped at <cap> running
# requests; with more than one decode the image's gateway places requests (decode policy manual + min_load by
# default, or power_of_two). <verify> is the draft verify width (4 default; 8 has the golden acceptance 4.05).
# SPOL=<schedule policy> sets schedule_policy on the prefill and the decode (default: the config's fcfs) and adds it to the run name.
# Env: NPF=<prefills> (default 1; more than one adds "<n>p" to the run name), TREE=<serving tree> (default the base tree), SFX=<text added to the run name, e.g. to mark another tree or a repeat>.
set -u
# LATE_OK=1 skips the 21:00 UTC cut-off; use it only with a watchdog that deletes the job if its timed hour cannot end before 00:00 UTC.
H=$(date -u +%H); if [ "$H" -ge 21 ] && [ "${LATE_OK:-0}" != 1 ]; then echo "too close to 00:00 UTC ($H h): not submitting"; exit 1; fi
export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX DTREE RX WP DRY PAX DEX PX PEX CDK_CLUSTER KUBECONFIG KVCONC KVRUN
# WPOL=write_through sets the prefill cache write policy (default write_back) and adds "wt" to the run name.
WPOL=${WPOL:-}
export MB=3072 DIAG=1 HC=72 SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
PXA='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
PEA='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
DEA='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
# NOTABLE=1 runs the SP+EP prefill without the expert placement table (contiguous expert blocks) and adds "nt" to the run name.
if [ "${NOTABLE:-0}" = 1 ]; then PEA=${PEA/'\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",'/}; fi
# DEXTRA: more decode environment, in the same escaped form as DEA, e.g. DEXTRA='\\"KEY\\":\\"1\\"'.
[ -n "${DEXTRA:-}" ] && DEA="$DEA,$DEXTRA"
T=${TREE:-/mnt/disks/scratch/alisachen/tmp/wt-main-best-offload}
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean: not submitting"; exit 1; }
for x in $1; do IFS=: read -r l c nd vq pol <<< "$x"; nd=${nd:-1}; vq=${vq:-4}; pol=${pol:-manual}; np=${NPF:-1}
  # Each engine pod gets its own model volume: 506 GiB of weights plus the compile cache. The regional disk quota
  # is shared by everyone, so ask for what is needed, not the recipe's 1,024 GiB.
  rx="MODEL_STORAGE_SIZE=${MSZ:-704Gi}"; sfx="hi${nd}d${SFX:-}"; [ "$np" != 1 ] && sfx="${np}p$sfx"; [ "$vq" != 4 ] && sfx="${sfx}v$vq"; [ "$pol" != manual ] && sfx="${sfx}p2"
  if [ $((np + nd)) -gt 2 ]; then
    idle=""; [ $(( (np + nd) % 2 )) = 1 ] && idle="IDLE_PODS=1 "
    rx="$rx ${idle}ROUTER_KIND=gateway ROUTER_PREFILL_POLICY=manual ROUTER_DECODE_POLICY=$pol ROUTER_EXTRA=--assignment-mode=min_load,--log-level=warn CLIENT_ENV={\"AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID\":\"1\"}"
  fi
  [ "$WPOL" = write_through ] && sfx="${sfx}wt"
  [ "${NOTABLE:-0}" = 1 ] && sfx="${sfx}nt"
  pax='\"hicache_swa_fraction\":0.3,\"max_running_requests\":16'; dax=""
  if [ -n "${SPOL:-}" ]; then pax="$pax,"'\"schedule_policy\":\"'"$SPOL"'\"'; dax='\"schedule_policy\":\"'"$SPOL"'\"'; sfx="${sfx}${SPOL}"; fi
  env NP=$np ND=$nd VQ=$vq ${WPOL:+WP=$WPOL} ${rx:+RX="$rx"} MKTREE=$T PAX="$pax" ${dax:+DAX="$dax"} DEX="$DEA" PX="$PXA" PEX="$PEA" bash repro/submkep.sh $l $c 3600 $sfx 2>&1 | tail -1 | cut -c1-90 | sed "s/\$/ | lanes $l cap $c decodes $nd verify $vq policy $pol/"
done
