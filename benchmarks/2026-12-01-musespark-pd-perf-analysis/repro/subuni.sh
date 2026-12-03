#!/usr/bin/env bash
# subuni.sh <conc> <cap> <duration> <prefill tree: wb|uni> [stage store GB=36] [decode hicache GB=32]
# P/D with the prefill KV offload to decode DRAM ON and the megakernel v2 decode: decode pod on the unified branch
# (musespark-pd-unified: megakernel v2 + write-back + offload + #2234/#2235/#2423/#2461/#2481); prefill pod on the
# write-back tree (wb) or on the unified branch too (uni; the submission tree's PP8 prefill, which stalled before).
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
TMO=${TMO:-600}; conc=$1; run=$2; dur=$3; pf=$4; store=${5:-36}; dhc=${6:-32}; qb=256
U=/mnt/disks/scratch/alisachen/sglang-unified; W=/mnt/disks/scratch/alisachen/sglang-agentx-wb
T='\"TPU_RAIDEN_PREFILL_HANDSHAKE_ACK_READ_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_PREFILL_FINAL_ACK_READ_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_PREFILL_PAYLOAD_READ_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_PREFILL_HANDSHAKE_WRITE_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_PREFILL_PAYLOAD_WRITE_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S\":\"60\",\"TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S\":\"60\"'
OFF='\"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM\":\"1\",\"SGLANG_PD_OFFLOAD_ALLOW_DRAFT\":\"1\"'
DE='{\"SGLANG_RAIDEN_HOST_POOL_GB\":\"80\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"256\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
if [ "$pf" = uni ]; then
  MAPS=(--map-dir "$U:sglang-server:/workspace/sglang"); DC=""
  PA='{\"speculative_num_draft_tokens\":4,\"hicache_size\":60,\"scheduler_recv_interval\":1,\"mem_fraction_static\":0.88}'
  PE='{\"SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS\":\"256:32:768:2\"}'
  PREFILL="{\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"MUSE_PD_ARGS_JSON\":\"$PA\",\"MUSE_PD_ENV_JSON\":\"$PE\",\"SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS\":\"2097152\",$OFF,$T}"
else
  MAPS=(--map-dir "$W:sglang-server:/workspace/sglang" --map-dir "$U:sglang-server:/workspace/sglang-dec"); DC="DECODE_CODE=/workspace/sglang-dec"
  PA='{\"speculative_num_draft_tokens\":4}'
  PREFILL="{\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_ARGS_JSON\":\"$PA\",\"SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS\":\"2097152\",$OFF,$T}"
fi
DECODE="{\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"MUSE_PD_ENV_JSON\":\"$DE\",\"SGLANG_PD_OFFLOAD_STAGE_STORE_GB\":\"$store\",\"SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE\":\"32\",\"MUSE_DECODE_HICACHE_GB\":\"$dhc\",$OFF,$T}"
PREFILL=${PREFILL//\\\"/\"}; DECODE=${DECODE//\\\"/\"}
# the two nested JSON strings must keep their escaped quotes
PREFILL=$(python3 - "$PREFILL" <<'PY'
import sys,re
s=sys.argv[1]
print(re.sub(r'"(MUSE_PD_(?:ARGS|ENV)_JSON)":"(\{.*?\})"(?=[,}])', lambda m: '"%s":"%s"'%(m.group(1), m.group(2).replace('"','\\"')), s))
PY
)
DECODE=$(python3 - "$DECODE" <<'PY'
import sys,re
s=sys.argv[1]
print(re.sub(r'"(MUSE_PD_(?:ARGS|ENV)_JSON)":"(\{.*?\})"(?=[,}])', lambda m: '"%s":"%s"'%(m.group(1), m.group(2).replace('"','\\"')), s))
PY
)
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-unified-mkv2dec-q4-run$run-dram-on-pf$pf
[ -n "$DRY" ] && { echo "PREFILL_ENV=$PREFILL"; echo "DECODE_ENV=$DECODE"; exit 0; }
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-unified,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  "${MAPS[@]}" $DC MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-unified-run$run-dram-on-pf$pf-c$conc \
  "PREFILL_ENV=$PREFILL" "DECODE_ENV=$DECODE" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run unified dram-on pf$pf dur$dur store$store dhc$dhc" | tee -a /dev/shm/gsclog/q4.ids
