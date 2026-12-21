#!/usr/bin/env bash
# midnight.sh: the wave of 2026-12-22, started once 00:02 UTC has passed (no run may straddle 00:00 UTC).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit
while [ "$(date -u +%H%M)" -ge 2100 ] || [ "$(date -u +%H%M)" -lt 0002 ]; do sleep 20; done
echo "$(date -u +%F' '%H:%M:%S) start"
F="SGLANG_TPU_DFLASH_FP8_DRAFT=0"; F8="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=1,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=1,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=1"
gcloud auth application-default print-access-token >/dev/null 2>&1 || { echo "ADC expired: nothing submitted"; exit 1; }
# 1. second cdk cluster (us-west8), fused draft at caps 24, 20, 32: recorded high-throughput points
DD="$F" bash w8wave.sh w8a w8.plan1 2>&1 | tail -4
# 2. default cdk cluster: fused frontier points for the dash
DD="$F" bash dcwave.sh dc4 dc.plan4 2>&1 | tail -5
# 3. PP8 with the reach changes against the tree before them (1P:1D cap 16, 64 lanes), default cluster
(cd $T; for x in "rag1 wt-pd-ppreach" "rag0 wt-pd-ppoff"; do set -- $x; TREE=$T/$2 OTR=1 NP=1 ND=1 HC=62 timeout 200 bash pp8_dc_run.sh $1 $T/ppoff_submit.sh 64 16 2700 $1 2>&1 | tail -1 | sed "s/^/$1 /"; done)
# 4. second cdk cluster: fused draft at 8 tokens, caps 2 and 1
DD="$F8" bash w8wave.sh w8b w8.plan2 2>&1 | tail -3
echo "$(date -u +%H:%M:%S) midnight wave done"
