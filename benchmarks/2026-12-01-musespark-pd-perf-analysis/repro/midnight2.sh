#!/usr/bin/env bash
# midnight2.sh: nap part of the wave of 2026-12-22: cap 32 and 24 with more lanes and more transfer slots (fused bf16 draft, commit-16 kernel).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit; unset RUNNER DC_RX DC_DRY
while [ "$(date -u +%H%M)" -ge 2100 ] || [ "$(date -u +%H%M)" -lt 0003 ]; do sleep 20; done
F="SGLANG_TPU_DFLASH_FP8_DRAFT=0"
run() { # name lanes cap transfer-limit
  local r; r=$(VERQ=4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/wt-pd-draftbf16 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 $4 $F" 2>&1 </dev/null | tail -1); echo "$(date -u +%H:%M:%S) $1 ${r:0:110}"; }
run n32l64 64 32 12
run n32l72 72 32 12
run n32l80 80 32 12
run n32l64m20 64 32 20
run n32l72m20 72 32 20
run n24l72 72 24 12
echo "nap wave done"
