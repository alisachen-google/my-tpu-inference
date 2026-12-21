#!/usr/bin/env bash
# napdraft.sh: fused draft kernels on the shipped bf16 draft against the unfused draft, same hour, commit-16 decode kernel (nap).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; unset RUNNER DC_RX DC_DRY
U="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"; F="SGLANG_TPU_DFLASH_FP8_DRAFT=0"
run() { # name lanes cap verify tree decode-env prefills decodes
  local r; if [ "$8" = 1 ]; then r=$(VERQ=$4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/$5 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 12 $6" 2>&1 </dev/null | tail -1)
  else r=$(VERQ=$4 NPF=$7 NDC=$8 HC=72 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0 TREE=$T/$5 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 12 $6" 2>&1 </dev/null | tail -1); fi
  echo "$(date -u +%H:%M:%S) $1 ${r:0:110}"; }
run d16fa 64 16 4 wt-pd-draftbf16 "$F" 1 1
run d16u 64 16 4 wt-pd-k16 "$U" 1 1
run d16fb 64 16 4 wt-pd-draftbf16 "$F" 1 1
run d4f 64 4 4 wt-pd-draftbf16 "$F" 1 2
run d4u 64 4 4 wt-pd-k16 "$U" 1 2
run d2f 64 2 4 wt-pd-draftbf16 "$F" 1 3
run d2u8 64 2 8 wt-pd-k16 "$U" 1 3
run d1f 40 1 4 wt-pd-draftbf16 "$F" 1 3
run d1u8 40 1 8 wt-pd-k16 "$U" 1 3
echo "draft wave done"
