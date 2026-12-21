#!/usr/bin/env bash
# napwave.sh: independent runs on the nap ubench queue, inside its own unused quota (2026-12-21)
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H
D="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"; G=${D#*=0,}
md() { VERQ=$5 NPF=1 NDC=$6 HC=72 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0 TREE=$T/$4 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 12 $D" </dev/null 2>&1 | tail -1; }
echo "$(date -u +%H:%M:%S)"; FULLN=64 FULLTOK=16384 GSMRUN=$H/ub_run.sh GSMNAME=ngsmk16q8 VERQ=8 KVCC= KVDEC=$G bash gsm_def.sh $T/wt-pd-k16 gsmk16 72 1 SGLANG_TPU_DFLASH_FP8_DRAFT=0 </dev/null | head -1
sed -e 's#bash /mnt/disks/scratch/alisachen/ubench-muse/dc_run.sh kv128k-\$sfx#bash '$H'/ub_run.sh nfullq8#' kvfull_def.sh > kvfull_nap.sh; FULLN=40 FULLPAIRS=10950 FULLTOK=1500 VERQ=8 KVCC= KVDEC=$G bash kvfull_nap.sh $T/wt-pd-tp8v3 nfullq8 72 1 SGLANG_TPU_DFLASH_FP8_DRAFT=0 </dev/null | head -1
(cd $T; TREE=$T/wt-pd-pp8 VQ=4 NP=1 ND=2 HC=60 PFRUN=32 MT=24 bash $H/ub_run.sh npp8c8 $T/pp8_submit.sh 84 8 2700 npp8c8 </dev/null 2>&1 | tail -1)
md n1d8sa0 84 8 wt-pd-lpfy 4 2; md n1d4q8 64 4 wt-pd-tp8v3 8 2; md n1d2q8 64 2 wt-pd-tp8v3 8 3; md n1d1q8 40 1 wt-pd-tp8v3 8 3
echo "$(date -u +%H:%M:%S) done"
