#!/usr/bin/env bash
# submktp.sh <conc> <running> <duration> <sheet-suffix>: P/D with the submission tree (musesub2-pd) on BOTH pods:
# prefill = TP8 engine running the SP + TP megakernel prefill program (MUSE_PD_PREFILL_TP8, MUSE_PD_MK_PREFILL),
# decode = TP8 megakernel v2 as in submix.sh. No pipeline producer; plain Raiden transfer.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
TMO=${TMO:-600}; conc=$1; run=$2; dur=$3; sfx=$4; qb=${5:-256}
# Hooks (2026-12-07): HC=<GB> sets the prefill hicache_size; SC=<n> the servers' max running requests (default 32);
# PX adds top-level prefill pod env (plain JSON members, e.g. PX='"SGLANG_MINI_LB_SESSION_HASH_HEADER":"X-Correlation-ID"': pod 0 runs the router, so this is where its session hash is switched on; needed whenever NP or ND is above 1);
# QX=<rows> sets the decode SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS (default 24,48 since 2026-12-08: the tuned 4-token plan's scheduling parts at 5-6 and 9-12 requests, outputs bit-identical; QX= turns it off);
# MB=<pages> sets the decode SGLANG_RAIDEN_MAX_BLOCKS (default 256; a closing pull larger than this fails the request) and DHP=<GB> the decode SGLANG_RAIDEN_HOST_POOL_GB (default 96);
# WP=<policy> sets the prefill hicache_write_policy (default write_back);
# NP=<n> prefill and ND=<n> decode pods behind the router (default 1 each; gsc slices are 2 hosts, so the pod count must be even: the 1P:2D ratio is NP=2 ND=4, 24 chips); DIAG=1 keeps the prefill's launch log complete (MUSE_DIAG_LOG); DEX adds decode runtime env, quoted as in submix_fill.sh, e.g. DEX='\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\"'.
# SANITY=1: fixed-prompt output check that can discriminate: the recipe prints three temperature-0 answers as SANITY_OUT
# (SANITY_PROMPTS=true) AND the decode runs real acceptance (SGLANG_SIMULATE_ACC_LEN=-1). With the benchmark's simulated
# acceptance the decode emits placeholder tokens (" toxxxx...") for any prefill, so the check passes vacuously.
if [ "${SANITY:-0}" = 1 ]; then RX="${RX:+$RX }SANITY_PROMPTS=true"; DEX="${DEX:+$DEX,}"'\"SGLANG_SIMULATE_ACC_LEN\":\"-1\"'; fi
HCX=""; if [ -n "$HC" ]; then HCX='\"hicache_size\":'"$HC,"; fi
PA='{'"$HCX"'\"hicache_write_policy\":\"'"${WP:-write_back}"'\"}'
DE='{'${DEX:+$DEX,}'\"SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS\":\"'${QX-24,48}'\",\"SGLANG_RAIDEN_MAX_BLOCKS\":\"'${MB:-256}'\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
sheet=alisachen-muse-tpu7x-pd-tp8mksptp-tp8-agentx-mkv2dec-q4-run$run-$sfx
T=/mnt/disks/scratch/alisachen/sglang-musesub2
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-mksptp-pd,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "$T:sglang-server:/workspace/sglang" \
  MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 NUM_PREFILL=${NP:-1} NUM_DECODE=${ND:-1} \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=${SC:-32} DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  ${RX:-} CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-mksptp-run$run-$sfx-c$conc \
  "PREFILL_ENV={${PX:+$PX,}\"MUSE_DIAG_LOG\":\"${DIAG:-0}\",\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_TP8\":\"1\",\"MUSE_PD_MK_PREFILL\":\"1\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"96\",\"MUSE_PD_ARGS_JSON\":\"$PA\"}" \
  "DECODE_ENV={\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_TP8\":\"1\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"${DHP:-96}\",\"MUSE_PD_ENV_JSON\":\"$DE\"}" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run mksptp-pd $sfx dur$dur qb$qb" | tee -a /dev/shm/gsclog/q4.ids
