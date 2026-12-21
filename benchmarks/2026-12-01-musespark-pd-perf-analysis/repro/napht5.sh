#!/usr/bin/env bash
# napht.sh: the high-throughput wave on nap (1P:1D, 8 chips each), same settings as the window plan; ids by name.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; unset RUNNER DC_RX DC_DRY
D="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"
while read -r n l cap tree; do [ -z "$n" ] && continue
  r=$(VERQ=4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null | tail -1)
  echo "$(date -u +%H:%M:%S) $n ${r:0:120}"
done <<P
h5c16l64 64 16 wt-pd-tpfork
h5c20l64 64 20 wt-pd-tpfork
h5c24l64 64 24 wt-pd-tpfork
h5c32l64 64 32 wt-pd-tpfork
h5c16l72 72 16 wt-pd-tpfork
P
cd $T; for p in "h5pp16 64 16" "h5pp24 80 24"; do set -- $p; OTR=1 NP=1 ND=1 HC=66 bash $H/ub_run.sh $1 $T/ppoff_submit.sh $2 $3 2700 $1 2>&1 </dev/null | tail -1; done
OTR=1 NP=1 ND=2 HC=66 bash $H/ub_run.sh h5ppd8 $T/ppoff_submit.sh 84 8 2700 h5ppd8 2>&1 </dev/null | tail -1
echo "nap wave done"
