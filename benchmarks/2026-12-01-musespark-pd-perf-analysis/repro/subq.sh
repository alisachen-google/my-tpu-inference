#!/usr/bin/env bash
# subq.sh <conc> <cap> <duration> [verify width=4] : P/D run on gsc with a narrower verify block at its golden acceptance.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
conc=$1; cap=$2; dur=$3; w=${4:-4}
declare -A AL=([2]=1.85 [3]=2.54 [4]=3.06 [5]=3.44 [6]=3.70 [7]=3.93 [8]=4.05)
rows=$(( (cap*w+7)/8*8 )); [ $rows -lt 64 ] && rows=64
A='{\"speculative_num_draft_tokens\":'$w',\"torch_compile_max_bs\":16,\"tpu_compile_bs\":[1,2,3,4,5,6,7,8,9,10,11,12,16]}'
E='{\"SGLANG_SIMULATE_ACC_LEN\":\"'${AL[$w]}'\",\"SGLANG_TPU_MUSE_MK_MAX_ROWS\":\"'$rows'\"}'
P='{\"speculative_num_draft_tokens\":'$w'}'
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-q$w-run$cap; [ $dur -lt 3600 ] && sheet=q$w-run$cap-short$dur
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-verify4,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "/mnt/disks/scratch/alisachen/sglang-agentx-wb:sglang-server:/workspace/sglang" MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=2 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-q$w-run$cap-c$conc "PREFILL_ENV={\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_ARGS_JSON\":\"$P\"}" "DECODE_ENV={\"MUSE_DECODE_MAX_RUNNING\":\"$cap\",\"MUSE_PD_ARGS_JSON\":\"$A\",\"MUSE_PD_ENV_JSON\":\"$E\"}" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc cap$cap w$w dur$dur" | tee -a /dev/shm/gsclog/q4.ids
nohup bash /mnt/disks/scratch/alisachen/tmp/gsc_fasttail.sh $id > /dev/shm/gsclog/logtail.$id.out 2>&1 &
