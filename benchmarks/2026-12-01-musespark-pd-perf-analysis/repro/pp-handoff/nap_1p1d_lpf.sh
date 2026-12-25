#!/bin/bash
# nap_1p1d_lpf.sh "<name> <lanes> <cap> [seconds [transfer limit [decode env K=V,K=V]]]" ...: 1P:1D longest-prompt-first points on the nap ubench queue
# (45-minute timed phase by default). TREE=<serving tree>. PFRUN=<prefill running requests, default 16>. PAXX=<more prefill server arguments, escaped JSON members>.
# PEAX=<more prefill environment, K=V,K=V>. DAXX=<more decode server arguments, escaped JSON members>. HC=<prefill host KV pool, GB per rank, default 80>. Refuses to start at or after 21:00 UTC.
# VERQ=<n>: verify (draft) tokens of the decode profile (default 4; 8 pays at caps 2 and 3 only).
# Host pools default to 80 GB a rank on the prefill and 88 on the decode since 2026-12-20 (+4.6% and +5.4% on same-hour pairs at 64 and 72 lanes;
# 88 is the ceiling of a 900 GiB pod). The earlier sizes: HC=72 DAXX= (an empty DAXX leaves the decode at its own default).
set -u
H=$(date -u +%H); if [ "$H" -ge 21 ]; then echo "too close to 00:00 UTC ($H h): not submitting"; exit 1; fi
export PATH="$HOME/bin:$PATH"; cd ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
unset NP ND SANITY VQ DAX RX WP DRY PAX DEX CDK_CLUSTER KUBECONFIG
# UB_DRY=1 renders and checks without submitting (a plain DRY from the caller is dropped above: it once came from a stray environment).
[ "${UB_DRY:-0}" = 1 ] && export DRY=1
export MB=3072 DIAG=1 HC=${HC:-80} SC=32 DHP=96 IMG=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c
OFF='SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM'
PXA='"SGLANG_SCHED_STAGE_LOG":"1","SGLANG_RECOMPUTE_DIAG_MIN_TOKENS":"4096","SGLANG_CACHE_WAIT_DIAG":"1","SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED":"1","SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES":"1","SGLANG_TIMEOUT_KEEP_ALIVE":"900","SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON":"1","SGLANG_TPU_HICACHE_FREE_AHEAD":"262144","'$OFF'":"1"'
PEA='\"SGLANG_TPU_MUSE_MK_SPEP_PR\":\"1\",\"SGLANG_TPU_MUSE_SP_SIDE_EFFECTS\":\"0\",\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",\"'$OFF'\":\"1\"'
DEA='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"'$OFF'\":\"1\"'
# NOTABLE=1: SP+EP prefill without the expert placement table (contiguous expert blocks), all else equal. The table is not in
# this tree's compile-cache key: never start a NOTABLE run from the compile cache of a run with the table, or the reverse.
if [ "${NOTABLE:-0}" = 1 ]; then PEA=${PEA/'\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\",'/}; fi
# PFPROG=sptp: the prefill runs the SP + TP program (no EP experts, no placement table).
if [ "${PFPROG:-spep}" = sptp ]; then export PFPROG; PXA="$PXA"',"MUSE_PD_PREFILL":"sptp"'; PEA='\"'$OFF'\":\"1\"'; fi
# The prefill fails a request that waits 300 s for the decode's pre-allocation unless told otherwise; the decode's
# environment (submkep.sh) already carries 3600. Runs without it lose long cold prompts in warm-up.
PEA="$PEA,"'\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\"'
for kv in $(echo "${PEAX:-}" | tr ',' ' '); do PEA="$PEA,"'\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; done
# RUNNER=<runner script> sends the run elsewhere (dc_run.sh: the default cdk cluster); the default is the nap ubench queue.
DAXX=${DAXX-'\"hicache_size\":88'}
U=${RUNNER:-/mnt/disks/scratch/alisachen/ubench-muse/ub_run.sh}; T=${TREE:-/mnt/disks/scratch/alisachen/tmp/wt-pd-rec}
[ -z "$(git -C $T status --short)" ] || { echo "tree $T is not clean: not submitting"; exit 1; }
for spec in "$@"; do read -r n l r d mt dx <<< "$spec"; dea=${DEA/MAX_TRANSFER_REQS\\\":\\\"12/MAX_TRANSFER_REQS\\\":\\\"${mt:-12}}
  for kv in $(echo "${dx:-}" | tr ',' ' '); do dea="$dea,"'\"'"${kv%%=*}"'\":\"'"${kv#*=}"'\"'; done
  # NPF / NDC: prefill and decode engines (default 1 each). More than two engines go behind the session-pinning
  # proxy (ROUTER_KIND=stickyproxy: session affinity plus placement of new sessions by prompt prefix).
  np=${NPF:-1}; nd=${NDC:-1}; rx=""
  if [ $((np + nd)) -gt 2 ]; then
    idle=""; [ $(( (np + nd) % 2 )) = 1 ] && [ -z "${NOIDLE:-}" ] && idle="IDLE_PODS=1 "  # NOIDLE=1: single-host nodes need no filler pod
    # SLACK=<n>: the proxy's balance knob (STICKY_PREFIX_BALANCE_SLACK; recipe default 4).
    # SPOL=<policy>: the schedule policy of both engines (default lpf, longest prompt first; fcfs for a control).
    rx="${idle}${SLACK:+STICKY_PREFIX_BALANCE_SLACK=$SLACK }ROUTER_KIND=stickyproxy ROUTER_PREFILL_POLICY=manual ROUTER_DECODE_POLICY=manual ROUTER_EXTRA=--assignment-mode=min_load,--log-level=warn CLIENT_ENV={\"AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID\":\"1\"}"
  fi
  env NP=$np ND=$nd ${VERQ:+VQ=$VERQ} ${rx:+RX="$rx"} ${DTREE:+DTREE=$DTREE} MKTREE=$T PAX='\"hicache_swa_fraction\":0.3,\"max_running_requests\":'"${PFRUN:-16}"',\"schedule_policy\":\"'"${SPOL:-lpf}"'\"'"${PAXX:+,$PAXX}" DAX='\"schedule_policy\":\"'"${SPOL:-lpf}"'\"'"${DAXX:+,$DAXX}" DEX="$dea" PX="$PXA" PEX="$PEA" bash $U $n repro/submkep.sh $l $r ${d:-2700} $n 2>&1 | tail -6 | cut -c1-220
done
