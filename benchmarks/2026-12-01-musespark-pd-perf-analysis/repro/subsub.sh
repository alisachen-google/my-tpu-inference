#!/usr/bin/env bash
# subsub.sh <conc> <running> <duration> <sheet-suffix>: P/D on the submission tree (dcc5fd2f60 + local knobs, v2 decode megakernel,
# 4-token verify via MUSE_PD_PROFILE) with the write-back tree's prefill role settings ported by config.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
conc=$1; run=$2; dur=$3; sfx=$4
PA='{\"mem_fraction_static\":0.88,\"max_total_tokens\":null,\"scheduler_recv_interval\":1,\"max_running_requests\":32,\"session_coverage_host_only\":false,\"hicache_size\":60,\"hicache_write_policy\":\"write_back\"}'
PE='{\"SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS\":\"256:32:768:2\",\"SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS\":\"128:512\",\"SGLANG_TPU_PP_CHUNK_SLACK\":\"10\",\"SGLANG_HICACHE_SWA_HOST_FRACTION\":\"0.45\",\"SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE\":\"131072\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"80\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"256\",\"SGLANG_TPU_ALLOW_SPEC_RECOMPILE\":\"1\",\"SGLANG_RECOMPUTE_DIAG_MIN_TOKENS\":\"16384\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
DE='{\"SGLANG_RAIDEN_HOST_POOL_GB\":\"80\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"256\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
sheet=alisachen-muse-tpu7x-pd-pp8tp8-agentx-sub-mkv2-q4-run$run-$sfx
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-sub-mkv2,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "/mnt/disks/scratch/alisachen/sglang-musesub2:sglang-server:/workspace/sglang" MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 \
  OWNER_LAUNCHER=true TPU_SYNC_VERSION=none SERVER_CONCURRENCY=32 DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-submission-dcc5fd2f60 \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-sub-mkv2-run$run-$sfx-c$conc \
  "PREFILL_ENV={\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"MUSE_PD_ARGS_JSON\":\"$PA\",\"MUSE_PD_ENV_JSON\":\"$PE\"}" \
  "DECODE_ENV={\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"256\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"MUSE_PD_ENV_JSON\":\"$DE\"}" 2>&1 | tee /dev/shm/gsclog/subsub.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run sub-mkv2 $sfx dur$dur" | tee -a /dev/shm/gsclog/q4.ids
[ -n "$id" ] && nohup bash /mnt/disks/scratch/alisachen/tmp/gsc_fasttail.sh $id > /dev/shm/gsclog/logtail.$id.out 2>&1 &
