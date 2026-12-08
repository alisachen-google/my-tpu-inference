# subspep.sh: submktp.sh with the prefill pod on a main-based tree (PFTREE, default the PR 2655 worktree sglang-spep: MUSE_PD_PREFILL_MK=1,
# megakernel prefill, MOE=ep serves prefill/spep, MOE=tp prefill/sptp) and the decode pod on the submission tree (second --map-dir, DECODE_CODE).
# PIP: packages installed in the prefill pod by that tree's launcher (default jax 0.11.2, the image has 0.10.2); PEJ: prefill MUSE_PD_ENV_JSON body, quoted as DEX; RX: recipe K=V.
#!/usr/bin/env bash
# submktp.sh <conc> <running> <duration> <sheet-suffix>: P/D with the submission tree (musesub2-pd) on BOTH pods:
# prefill = TP8 engine running the SP + TP megakernel prefill program (MUSE_PD_PREFILL_TP8, MUSE_PD_MK_PREFILL),
# decode = TP8 megakernel v2 as in submix.sh. No pipeline producer; plain Raiden transfer.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
TMO=${TMO:-600}; conc=$1; run=$2; dur=$3; sfx=$4; qb=${5:-256}
# Hooks (2026-12-07): HC=<GB> sets the prefill hicache_size; SC=<n> the servers' max running requests (default 32);
# PX adds top-level prefill pod env (plain JSON members, e.g. PX='"SGLANG_MINI_LB_SESSION_HASH_HEADER":"X-Correlation-ID"': pod 0 runs the router, so this is where its session hash is switched on; needed whenever NP or ND is above 1);
# MB=<pages> sets the decode SGLANG_RAIDEN_MAX_BLOCKS (default 256; a closing pull larger than this fails the request) and DHP=<GB> the decode SGLANG_RAIDEN_HOST_POOL_GB (default 96);
# NP=<n> prefill and ND=<n> decode pods behind the router (default 1 each; gsc slices are 2 hosts, so the pod count must be even: the 1P:2D ratio is NP=2 ND=4, 24 chips); DIAG=1 keeps the prefill's launch log complete (MUSE_DIAG_LOG); DEX adds decode runtime env, quoted as in submix_fill.sh, e.g. DEX='\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\"'.
HCX=""; if [ -n "$HC" ]; then HCX='\"hicache_size\":'"$HC,"; fi
PA='{'"$HCX"'\"hicache_write_policy\":\"write_back\"}'
DE='{'${DEX:+$DEX,}'\"SGLANG_RAIDEN_MAX_BLOCKS\":\"'${MB:-256}'\",\"SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT\":\"3600\",\"SGLANG_DISAGGREGATION_WAITING_TIMEOUT\":\"3600\"}'
T=${PFTREE:-/mnt/disks/scratch/alisachen/sglang-spep}; DT=/mnt/disks/scratch/alisachen/sglang-musesub2; MOE=${MOE:-ep}
sheet=alisachen-muse-tpu7x-pd-tp8mk${MOE}main-tp8-agentx-mkv2dec-q4-run$run-$sfx
id=$(cdkx job create musespark-pd-agentx-alisachen -t "agent-jobs,alisachen,ws3,muse-mk${MOE}main-pd,$sheet,conc-$conc" --pending-timeout-seconds 3600 --log-mode k8s-sync-log \
  --map-dir "$T:sglang-server:/workspace/sglang" --map-dir "$DT:sglang-server:/workspace/sglang-dec" DECODE_CODE=/workspace/sglang-dec ${RX:-} \
  MODEL_STORAGE_CLASS=dynamic-rwo EPHEMERAL_STORAGE=none TPU_TOPOLOGY=2x2x2 NUM_PREFILL=${NP:-1} NUM_DECODE=${ND:-1} \
  OWNER_LAUNCHER=true SERVER_CONCURRENCY=${SC:-32} DURATION=$dur MAX_RESTARTS=0 SERVER_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:muse-disagg \
  CLIENT_CONCURRENCIES=$conc BENCH_NAME=muse-pd-mk${MOE}main-run$run-$sfx-c$conc \
  "PREFILL_ENV={${PX:+$PX,}\"MUSE_DIAG_LOG\":\"${DIAG:-0}\",\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_MK\":\"1\",\"MUSE_PD_MOE_MODE\":\"$MOE\",\"MUSE_PD_PIP\":\"${PIP-jax==0.11.2 jaxlib==0.11.2}\",${PEJ:+\"MUSE_PD_ENV_JSON\":\"$PEJ\",}\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"96\",\"MUSE_PD_ARGS_JSON\":\"$PA\"}" \
  "DECODE_ENV={\"SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S\":\"$TMO\",\"MUSE_PD_PREFILL_TP8\":\"1\",\"MUSE_PD_PROFILE\":\"$run:4:64\",\"MUSE_PD_QBLOCK\":\"$qb\",\"MUSE_PD_SAL_DRAFT\":\"1\",\"SGLANG_RAIDEN_MAX_MODEL_LEN\":\"1048576\",\"SGLANG_RAIDEN_HOST_POOL_GB\":\"${DHP:-96}\",\"MUSE_PD_ENV_JSON\":\"$DE\"}" 2>&1 | tee /dev/shm/gsclog/submix.last | grep -o "j-[0-9a-f-]*" | head -1)
echo "$id c$conc run$run mk${MOE}main-pd $sfx dur$dur qb$qb" | tee -a /dev/shm/gsclog/q4.ids
