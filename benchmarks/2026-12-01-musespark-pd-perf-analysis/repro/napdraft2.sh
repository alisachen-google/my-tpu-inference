#!/usr/bin/env bash
# napdraft.sh: fused draft kernels on the shipped bf16 draft against the unfused draft, same hour, commit-16 decode kernel (nap).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; unset RUNNER DC_RX DC_DRY
U="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"; F="SGLANG_TPU_DFLASH_FP8_DRAFT=0"
run() { # name lanes cap verify tree decode-env prefills decodes
  local r; if [ "$8" = 1 ]; then r=$(VERQ=$4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/$5 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 12 $6" 2>&1 </dev/null | tail -1)
  else r=$(VERQ=$4 NPF=$7 NDC=$8 HC=72 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0 TREE=$T/$5 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 12 $6" 2>&1 </dev/null | tail -1); fi
  echo "$(date -u +%H:%M:%S) $1 ${r:0:110}"; }
run d4fb 64 4 4 wt-pd-draftbf16 "$F" 1 2
run d4ub 64 4 4 wt-pd-k16 "$U" 1 2
run d6f 68 6 4 wt-pd-draftbf16 "$F" 1 2
run d6u 68 6 4 wt-pd-k16 "$U" 1 2
run d12f 56 12 4 wt-pd-draftbf16 "$F" 1 1
run d12u 56 12 4 wt-pd-k16 "$U" 1 1
run d8f 72 8 4 wt-pd-draftbf16 "$F" 1 2
echo "draft wave done"
