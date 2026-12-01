#!/usr/bin/env bash
# subq2.sh <conc> <cap> <duration> <sheet-suffix> <prefill ARGS json (escaped inner quotes)> [prefill extra env json fields]: 4-token P/D run with prefill overrides.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
conc=$1; cap=$2; dur=$3; sfx=$4; PA=$5; PX=${6:-}
A='{\"speculative_num_draft_tokens\":4,\"torch_compile_max_bs\":16,\"tpu_compile_bs\":[1,2,3,4,5,6,7,8,9,10,11,12,16]}'
E='{\"SGLANG_SIMULATE_ACC_LEN\":\"3.06\",\"SGLANG_TPU_MUSE_MK_MAX_ROWS\":\"64\"}'
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-wb-q4-run$cap-$sfx
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-prefill-q4,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "/mnt/disks/scratch/alisachen/sglang-agentx-wb:sglang-server:/workspace/sglang" MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=2 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-q4-run$cap-$sfx-c$conc "PREFILL_ENV={\"MUSE_PREFILL_WRITE_POLICY\":\"write_back\",\"MUSE_PD_ARGS_JSON\":\"$PA\"$PX}" "DECODE_ENV={\"MUSE_DECODE_MAX_RUNNING\":\"$cap\",\"MUSE_PD_ARGS_JSON\":\"$A\",\"MUSE_PD_ENV_JSON\":\"$E\"}" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc cap$cap $sfx dur$dur" | tee -a /dev/shm/gsclog/q4.ids
nohup bash /mnt/disks/scratch/alisachen/tmp/gsc_fasttail.sh $id > /dev/shm/gsclog/logtail.$id.out 2>&1 &
