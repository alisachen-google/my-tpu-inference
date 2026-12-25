#!/usr/bin/env bash
# pp8_submit.sh with the decode-DRAM offload on (the recipe default of its tree). OTR=1: event trace; OVER=1: page byte
# check (one push at a time, slow); SGB=<GB>: stage store a decode rank; DHC=<GB>: the decode's own HiCache a rank. DPOOL=<tokens>: cap the decode's chip pool (forces the decode to evict to its host cache and restore). DCA=<tokens>: the decode HiCache copy-ahead window. KVGROW=<pairs>: each check round appends that many pairs (a growing prompt). HSF=<fraction>: window share of the prefill host cache (default 0.3). ECLOSE=1: early close of the pipeline transfer on the prefill. PPBUF=1: buffered stage hand-off on the prefill (instead of the lockstep wave).
# ppoff_submit.sh <lanes> <decode cap> <duration> <suffix>: P/D with a PP8 prefill (MUSE_PD_PREFILL=pp) and TP8 decodes.
# Called through pp8_dc_run.sh, which supplies cdkx. TREE=<serving tree>, NP/ND engines (1/2), HC=<GB> per stage HiCache (60: the last stage adds a draft pool of half of it; 80 ran out of host memory),
# PFRUN=<n> prefill running requests, MT=<n> decode transfer slots, TGT=<ms> chunk target, VQ verify width.
# PEX / DEX="K=V,K=V": more prefill / decode environment (escaped into MUSE_PD_ENV_JSON, ahead of the fixed members).
exj() { local o=; local IFS=,; for kv in $1; do o="$o\\\"${kv%%=*}\\\":\\\"${kv#*=}\\\","; done; printf '%s' "$o"; }
lanes=$1; cap=$2; dur=$3; sfx=$4
T=${TREE:-/mnt/disks/scratch/alisachen/tmp/wt-pd-ppoff}; NP=${NP:-1}; ND=${ND:-2}; prof="$cap:${VQ:-4}:64"
sheet=alisachen-muse-tpu7x-pd-pp8-tp8-agentx-q4-run$cap-$sfx
COMMON='"MUSE_PD_PREFILL_TP8":"1","MUSE_PD_PREFILL":"pp","MUSE_PD_PROFILE":"'$prof'","MUSE_PD_QBLOCK":"256","SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S":"600","SGLANG_RAIDEN_MAX_MODEL_LEN":"1048576","SGLANG_RAIDEN_HOST_POOL_GB":"96","SGLANG_PD_OFFLOAD_TRACE":"'${OTR:-0}'","SGLANG_PD_OFFLOAD_VERIFY_PAGES":"'${OVER:-0}'"'
PA='{\"hicache_size\":'${HC:-62}',\"hicache_swa_fraction\":'${HSF:-0.3}',\"max_running_requests\":'${PFRUN:-32}',\"schedule_policy\":\"lpf\"'"${KVC:+,\\\"max_total_tokens\\\":${KVPOOL:-1000000}}""${PAXA:+,$PAXA}"'}'
PE='{'"$(exj "${PEX:-}")""${LEAD:+\\\"SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS\\\":\\\"$LEAD\\\",}""${PPART:+\\\"SGLANG_PP_LAYER_PARTITION\\\":\\\"$PPART\\\",}""${ECLOSE:+\\\"SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE\\\":\\\"1\\\",}""${PPBUF:+\\\"SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF\\\":\\\"1\\\",}"'\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"3072\",\"SGLANG_TPU_PP_CHUNK_TARGET_MS\":\"'${TGT:-182}'\",\"SGLANG_TPU_DFLASH_FP8_DRAFT\":\"0\"}'
# PAXA=<more prefill server arguments, escaped JSON members, e.g. PAXA='\\"pp_async_batch_depth\\":3'>.
# DNOHC=1: the decode runs without a host cache tier (GLM's pattern; only with the decode-DRAM offload off, which needs it).
DHCP=",\\\"hicache_size\\\":${DHC:-30}"; [ -n "${DNOHC:-}" ] && DHCP=",\\\"enable_hierarchical_cache\\\":false"
DA='{\"schedule_policy\":\"lpf\"'"$DHCP""${DPOOL:+,\\\"max_total_tokens\\\":$DPOOL}"'}'
DE='{'"$(exj "${DEX:-}")""${WPP:+\\\"SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE\\\":\\\"$WPP\\\",}""${DLONG:+\\\"SGLANG_DECODE_MAX_LONG_TRANSFER_REQS\\\":\\\"$DLONG\\\",}""${DSHORT:+\\\"SGLANG_DECODE_SHORT_TRANSFER_TOKENS\\\":\\\"$DSHORT\\\",}""${DCA:+\\\"SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS\\\":\\\"$DCA\\\",}"'\"SGLANG_PD_OFFLOAD_STAGE_STORE_GB\":\"'${SGB:-50}'\",\"SGLANG_TPU_DFLASH_FP8_DRAFT\":\"0\",'"${KVC:+\\\"SGLANG_SIMULATE_ACC_LEN\\\":\\\"-1\\\",}"'\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"'${MT:-24}'\",\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"24,48\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"SGLANG_TPU_SPEC_H2D_NONBLOCKING\":\"1\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"3072\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
RX=(); if [ $((NP + ND)) -gt 2 ]; then RX=(ROUTER_KIND=stickyproxy ROUTER_PREFILL_POLICY=manual ROUTER_DECODE_POLICY=manual ROUTER_EXTRA=--assignment-mode=min_load,--log-level=warn 'CLIENT_ENV={"AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID":"1"}')
  [ $(((NP + ND) % 2)) = 1 ] && [ -z "${NOIDLE:-}" ] && RX+=(IDLE_PODS=1); fi
# KVC=<prompts>x<pairs>: static accuracy rounds (3 rounds, 8 at a time, real acceptance), no AgentX replay.
[ -n "${KVC:-}" ] && RX+=(KV_VALIDATE=true KV_VALIDATE_ONLY=true "CLIENT_ENV={\"KVVAL_PAIRS\":\"${KVC#*x}\",\"KVVAL_PROMPTS\":\"${KVC%x*}\",\"KVVAL_CONC\":\"${KVCONC:-8}\",\"KVVAL_ROUNDS\":\"${KVR:-3}\",\"KVVAL_GSM8K\":\"${KVGSM:-0}\",\"KVVAL_MAX_TOKENS\":\"${KVTOK:-500}\",\"KVVAL_TAIL_SLEEP\":\"75\"${KVGROW:+,\"KVVAL_GROW_PAIRS\":\"$KVGROW\"}}")
cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-pp8-pd,$sheet,conc-$lanes" --pending-timeout-seconds 3600 \
  --map-dir "$T:sglang-server:/workspace/sglang" TPU_TOPOLOGY=2x2x1 NUM_PREFILL=$NP NUM_DECODE=$ND OWNER_LAUNCHER=true \
  SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=0 \
  SERVER_IMAGE=${IMG:-us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c} \
  "${RX[@]}" CLIENT_CONCURRENCIES=$lanes BENCH_NAME=muse-pd-pp8-run$cap-$sfx-c$lanes \
  "PREFILL_ENV={$COMMON,\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\",\"SGLANG_TIMEOUT_KEEP_ALIVE\":\"900\",\"MUSE_PD_ARGS_JSON\":\"$PA\",\"MUSE_PD_ENV_JSON\":\"$PE\"}" \
  "DECODE_ENV={$COMMON,\"MUSE_PD_SAL_DRAFT\":\"1\",\"MUSE_PD_ARGS_JSON\":\"$DA\",\"MUSE_PD_ENV_JSON\":\"$DE\"}"
