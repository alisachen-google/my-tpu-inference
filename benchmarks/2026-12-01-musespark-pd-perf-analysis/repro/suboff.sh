#!/usr/bin/env bash
# suboff.sh <conc> <cap> <duration> <on|off> [stage store GB=36] [decode hicache GB=32]: P/D with the write-back tree on BOTH
# pods (PP8 prefill, TP8 v1 megakernel decode, 4-token verify) and the prefill KV offload to decode DRAM on or off.
# The decode megakernel v2 tree has no offload code, so the decode here is the write-back tree's.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
conc=$1; cap=$2; dur=$3; mode=$4; store=${5:-36}; dhc=${6:-32}; w=4
# PUSHFREE: prefill host-pool free tokens under which pushes start; PPWP: store full pages per window page; SFX: sheet suffix.
PUSHFREE=${PUSHFREE:-2097152}; PPWP=${PPWP:-32}; SFX=${SFX:-}
# PUSHAHEAD: push only the coldest branches adding up to this many tokens (0 = every cold branch).
PUSHAHEAD=${PUSHAHEAD:-0}
rows=$(( (cap*w+7)/8*8 )); [ $rows -lt 64 ] && rows=64
A='{\"speculative_num_draft_tokens\":4,\"torch_compile_max_bs\":16,\"tpu_compile_bs\":[1,2,3,4,5,6,7,8,9,10,11,12,16]}'
E='{\"SGLANG_SIMULATE_ACC_LEN\":\"3.06\",\"SGLANG_TPU_MUSE_MK_MAX_ROWS\":\"'$rows'\"}'
P='{\"speculative_num_draft_tokens\":4}'
T='"TPU_RAIDEN_PREFILL_HANDSHAKE_ACK_READ_TIMEOUT_S":"60","TPU_RAIDEN_PREFILL_FINAL_ACK_READ_TIMEOUT_S":"60","TPU_RAIDEN_PREFILL_PAYLOAD_READ_TIMEOUT_S":"60","TPU_RAIDEN_PREFILL_HANDSHAKE_WRITE_TIMEOUT_S":"60","TPU_RAIDEN_PREFILL_PAYLOAD_WRITE_TIMEOUT_S":"60","TPU_RAIDEN_DECODE_HANDSHAKE_READ_TIMEOUT_S":"60","TPU_RAIDEN_DECODE_PAYLOAD_READ_TIMEOUT_S":"60","TPU_RAIDEN_DECODE_ACK_WRITE_TIMEOUT_S":"60","TPU_RAIDEN_DECODE_PAYLOAD_WRITE_TIMEOUT_S":"60"'
PO=""; DO=""
if [ "$mode" = on ]; then
  PO=',"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM":"1","SGLANG_PD_OFFLOAD_ALLOW_DRAFT":"1","SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS":"'$PUSHFREE'","SGLANG_PD_OFFLOAD_PUSH_AHEAD_TOKENS":"'$PUSHAHEAD'",'$T
  DO=',"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM":"1","SGLANG_PD_OFFLOAD_ALLOW_DRAFT":"1","SGLANG_PD_OFFLOAD_STAGE_STORE_GB":"'$store'","SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE":"'$PPWP'","MUSE_DECODE_HICACHE_GB":"'$dhc'",'$T
fi
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-q4-run$cap-dram-$mode$SFX
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-offload,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "/mnt/disks/scratch/alisachen/sglang-agentx-wb:sglang-server:/workspace/sglang" MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-wb-q4-run$cap-dram-$mode$SFX-c$conc \
  "PREFILL_ENV={\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_ARGS_JSON\":\"$P\"$PO}" \
  "DECODE_ENV={\"MUSE_DECODE_MAX_RUNNING\":\"$cap\",\"MUSE_PD_ARGS_JSON\":\"$A\",\"MUSE_PD_ENV_JSON\":\"$E\"$DO}" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$cap wb-q4 dram-$mode dur$dur store$store dhc$dhc" | tee -a /dev/shm/gsclog/q4.ids
