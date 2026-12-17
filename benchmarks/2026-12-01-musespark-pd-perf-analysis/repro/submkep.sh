#!/usr/bin/env bash
# submkep.sh (submktp.sh with EP experts on the prefill: prefill/spep, hooks MKTREE, PAX and PEX; DTREE=<dir> maps a second tree that only the decode pod runs, so MKTREE is then the prefill's tree)
# DAX adds decode server arguments (JSON members merged by the launcher as MUSE_PD_ARGS_JSON; DECODE_ARGS is not read under OWNER_LAUNCHER),
#   e.g. DAX='\"disable_overlap_schedule\":true'.
# RX adds recipe K=V arguments (e.g. RX="SANITY_PROMPTS=true": three fixed prompts at temperature 0 before the replay, printed as SANITY_OUT in the bench log).
# IMG=<image> overrides the server image (default muse-disagg; a main-based tree needs a main image).
# Expert placement table: PEX='\"SGLANG_TPU_MUSE_EP_PLACE_FILE\":\"ep_place_agentx_tp8.json\"' with MKTREE on branch musesub2-spep-pr (db726f8183 or later).
# submktp.sh <conc> <running> <duration> <sheet-suffix>: P/D with the submission tree (musesub2-pd) on BOTH pods:
# prefill = TP8 engine running the SP + TP megakernel prefill program (MUSE_PD_PREFILL_TP8, MUSE_PD_MK_PREFILL),
# decode = TP8 megakernel v2 as in submix.sh. No pipeline producer; plain Raiden transfer.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
TMO=${TMO:-600}; conc=$1; run=$2; dur=$3; sfx=$4; qb=${5:-256}
# Hooks (2026-12-07): HC=<GB> sets the prefill hicache_size; SC=<n> the servers' max running requests (default 32);
# PX adds top-level prefill pod env (plain JSON members, e.g. PX='"SGLANG_MINI_LB_SESSION_HASH_HEADER":"X-Correlation-ID"': pod 0 runs the router, so this is where its session hash is switched on; needed whenever NP or ND is above 1);
# MB=<pages> sets the decode SGLANG_RAIDEN_MAX_BLOCKS (default 256; a closing pull larger than this fails the request) and DHP=<GB> the decode SGLANG_RAIDEN_HOST_POOL_GB (default 96);
# WP=<policy> sets the prefill hicache_write_policy (default write_back);
# NP=<n> prefill and ND=<n> decode pods behind the router (default 1 each; gsc slices are 2 hosts, so the pod count must be even: the 1P:2D ratio is NP=2 ND=4, 24 chips); DIAG=1 keeps the prefill's launch log complete (MUSE_DIAG_LOG); DEX adds decode runtime env, quoted as in submix_fill.sh, e.g. DEX='\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\"'.
# VQ=<n> sets the verify (draft) token count of the profile (default 4).
# SANITY=1: fixed-prompt output check that can discriminate: the recipe prints three temperature-0 answers as SANITY_OUT
# (SANITY_PROMPTS=true) AND the decode runs real acceptance (SGLANG_SIMULATE_ACC_LEN=-1). With the benchmark's simulated
# acceptance the decode emits placeholder tokens (" toxxxx...") for any prefill, so the check passes vacuously.
if [ "${SANITY:-0}" = 1 ]; then RX="${RX:+$RX }SANITY_PROMPTS=true"; DEX="${DEX:+$DEX,}"'\"SGLANG_SIMULATE_ACC_LEN\":\"-1\"'; fi
HCX=""; if [ -n "$HC" ]; then HCX='\"hicache_size\":'"$HC,"; fi
PA='{'"$HCX"${PAX:+$PAX,}'\"ep_size\":8,\"hicache_write_policy\":\"'"${WP:-write_back}"'\"}'
# EP experts on the TP8 megakernel prefill engine: extend runs prefill/spep on the EP weight layout. PEX adds members.
PE='{'${PEX:+$PEX,}'\"SGLANG_TPU_MUSE_MOE_MODE\":\"ep\",\"SGLANG_TPU_MUSE_MK_PREFILL_SP\":\"1\",\"SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT\":\"1\",\"SGLANG_TPU_MUSE_MK_EP_ARM\":\"mixed\",\"SGLANG_TPU_MUSE_MK_PREFILL_FP8_GATHER\":\"0\"}'
# PFPROG=sptp: the prefill runs the SP + TP program (experts sharded over the ranks, as on the decode) instead of
# SP + EP: no ep_size and no EP environment. PEX then carries only members that are not EP-specific.
if [ "${PFPROG:-spep}" = sptp ]; then
  PA='{'"$HCX"${PAX:+$PAX,}'\"hicache_write_policy\":\"'"${WP:-write_back}"'\"}'
  PE='{'${PEX:+$PEX,}'\"SGLANG_TPU_MUSE_MK_PREFILL_SP\":\"1\"}'
fi
DE='{'${DEX:+$DEX,}'\"SGLANG_RAIDEN_MAX_BLOCKS\":\"'${MB:-256}'\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
DA=""; if [ -n "${DAX:-}" ]; then DA=',"MUSE_PD_ARGS_JSON":"{'"$DAX"'}"'; fi
sheet=alisachen-muse-tpu7x-pd-tp8mkspep-tp8-agentx-mkv2dec-q4-run$run-$sfx
T=${MKTREE:-/mnt/disks/scratch/alisachen/sglang-musesub2}
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-mkspep-pd,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "$T:sglang-server:/workspace/sglang" ${DTREE:+--map-dir "$DTREE:sglang-server:/workspace/sglang-dec" DECODE_CODE=/workspace/sglang-dec} \
  MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 NUM_PREFILL=${NP:-1} NUM_DECODE=${ND:-1} \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=${SC:-32} DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=${IMG:-us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg} \
  ${RX:-} CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-mkspep-run$run-$sfx-c$conc \
  "PREFILL_ENV={${PX:+$PX,}\"MUSE_DIAG_LOG\":\"${DIAG:-0}\",\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_TP8\":\"1\",\"MUSE_PD_MK_PREFILL\":\"1\",\"MUSE_PD_PROFILE\":\"$run:${VQ:-4}:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"96\",\"MUSE_PD_ARGS_JSON\":\"$PA\",\"MUSE_PD_ENV_JSON\":\"$PE\"}" \
  "DECODE_ENV={\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_TP8\":\"1\",\"MUSE_PD_PROFILE\":\"$run:${VQ:-4}:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"${DHP:-96}\"$DA,\"MUSE_PD_ENV_JSON\":\"$DE\"}" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run mkspep-pd $sfx dur$dur qb$qb" | tee -a /dev/shm/gsclog/q4.ids
