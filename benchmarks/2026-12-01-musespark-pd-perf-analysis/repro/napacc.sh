#!/usr/bin/env bash
# napacc.sh: accuracy checks resubmitted after the client script fix (2026-12-21)
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit
G="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"
FULLN=64 FULLTOK=16384 GSMRUN=$H/ub_run.sh GSMNAME=nhostgsm2 KVCC= KVDEC=$G bash gsm_def.sh $T/wt-pd-host hostgsm 2>&1 </dev/null | tail -1
for p in "nhostkv2 wt-pd-host" "nforkfix2 wt-pd-fork" "nforkold2 wt-pd-lpfy"; do set -- $p; bash kvfork_nap.sh $T/$2 $1 16 1 2>&1 </dev/null | head -1; done
echo "acc wave done"
