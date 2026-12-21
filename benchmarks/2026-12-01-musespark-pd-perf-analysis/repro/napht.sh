#!/usr/bin/env bash
# napht.sh: the high-throughput wave on nap (1P:1D, 8 chips each), same settings as the window plan; ids by name.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; unset RUNNER DC_RX DC_DRY
D="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"
while read -r n l cap tree; do [ -z "$n" ] && continue
  r=$(VERQ=4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null | tail -1)
  echo "$(date -u +%H:%M:%S) $n ${r:0:120}"
done <<P
h2c16a 64 16 wt-pd-tp8v3
h2sa0 64 16 wt-pd-lpfy
h2c20l72 72 20 wt-pd-tp8v3
h2c16ha 64 16 wt-pd-host
h2c16l72 72 16 wt-pd-tp8v3
h2c24l80 80 24 wt-pd-tp8v3
h2c16b 64 16 wt-pd-tp8v3
h2c16hb 64 16 wt-pd-host
h2c20l84 84 20 wt-pd-tp8v3
h2c16l80 80 16 wt-pd-tp8v3
P
echo "nap wave done"
