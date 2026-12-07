#!/usr/bin/env bash
# submix_fill_tree.sh: submix_fill.sh with the prefill tree taken from PFTREE (default: the wb serving tree); RX adds recipe K=V arguments, e.g. RX="SANITY_PROMPTS=true".
# submix_fill.sh <conc> <running> <duration> <sheet-suffix> <prefill hicache GB>: submix_hc.sh plus extra prefill env from PEX, e.g. PEX='\"SGLANG_PREFILL_FILL_DIAG\":\"1\"'; PAX adds prefill server args the same way; DEX adds decode env; DAX adds decode server args (quoted like DEX); DTOP adds top-level decode pod env, e.g. DTOP='\"TPU_VMODULE\":\"\"'.
# submission tree (musesub2-pd: dcc5fd2f60 + local commits, v2 decode megakernel) on the decode pod. One image for both.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
TMO=${TMO:-600}; conc=$1; run=$2; dur=$3; sfx=$4; qb=256; hc=$5; PPA="{\\\"speculative_num_draft_tokens\\\":4,\\\"hicache_size\\\":$hc${PAX:+,$PAX}}"
PA='{\"speculative_num_draft_tokens\":4}'
PE='{'${PEX:+$PEX,}'\"MUSE_PREFILL_BATCH_TRACE\":\"$CDK_OUTPUT_DIR/pftrace\"}'
DE='{'${DEX:+$DEX,}'\"SGLANG_RAIDEN_HOST_POOL_GB\":\"80\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"256\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
DXT="${DTOP:+$DTOP,}"; if [ -n "$DAX" ]; then DXT="$DXT\"MUSE_PD_ARGS_JSON\":\"{$DAX}\","; fi
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-wbpf-mkv2dec-q4-run$run-$sfx
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-mix-mkv2,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "${PFTREE:-/mnt/disks/scratch/alisachen/sglang-agentx-wb}:sglang-server:/workspace/sglang" --map-dir "/mnt/disks/scratch/alisachen/sglang-musesub2:sglang-server:/workspace/sglang-dec" \
  DECODE_CODE=/workspace/sglang-dec MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-mix-mkv2-run$run-$sfx-c$conc ${RX:-} \
  "PREFILL_ENV={\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_ARGS_JSON\":\"$PPA\",\"MUSE_PD_ENV_JSON\":\"$PE\"}" \
  "DECODE_ENV={\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",$DXT\"MUSE_PD_ENV_JSON\":\"$DE\"}" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run mix-mkv2 $sfx dur$dur qb$qb" | tee -a /dev/shm/gsclog/q4.ids
