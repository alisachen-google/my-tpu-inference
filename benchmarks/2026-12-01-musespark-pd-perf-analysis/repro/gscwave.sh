#!/usr/bin/env bash
# gscwave.sh <booking queue r-xxxxx> <plan file> [latest start HH:MM UTC]: waits until the booking's LocalQueue exists in
# cloud-devkit-jobs, then submits every line of the plan (read at that moment, so it can be edited until then).
Q=$1; PLAN=$2; H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H
K="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-gsc -n cloud-devkit-jobs"; O=$H/gscwave.$Q.ids; : > $O
end=$(( $(date +%s) + ${MAXWAIT:-9000} )); until timeout 30 $K get localqueue $Q >/dev/null 2>&1; do [ $(date +%s) -ge $end ] && { echo "$Q never appeared"; exit 1; }; sleep 20; done
echo "$(date -u +%H:%M:%S) $Q is open"
D="SGLANG_TPU_DFLASH_FP8_DRAFT=0,SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"
export RUNNER=$H/gsc_run.sh; unset DC_DRY
grep -v '^#' $PLAN | while read -r kind n l cap v tree cc px; do [ "$cc" = - ] && cc=;  [ -z "$kind" ] && continue
  export DC_RX="COMPILE_CACHE_SAVE=true${cc:+ COMPILE_CACHE_FROM=$cc}"
  case $kind in
    11) r=$(VERQ=$v PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0${px:+,$px} DAXX='\"hicache_size\":84' TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null);;
    12) r=$(VERQ=$v NPF=1 NDC=2 HC=80 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0${px:+,$px} TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null);;
    13) r=$(VERQ=$v NPF=1 NDC=3 HC=80 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0${px:+,$px} TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null);;
    23) r=$(VERQ=$v NPF=2 NDC=3 HC=80 DAXX= PEAX=SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1,SGLANG_TPU_DFLASH_FP8_DRAFT=0${px:+,$px} TREE=$T/$tree bash nap_1p1d_lpf.sh "$n $l $cap 2700 12 $D" 2>&1 </dev/null);;
    pp) r=$(cd $T; TREE=$T/$tree VQ=$v NP=1 ND=2 HC=60 PFRUN=32 MT=24 bash $H/gsc_run.sh $n $T/pp8_submit.sh $l $cap 2700 $n 2>&1 </dev/null);;
  esac
  id=$(echo "$r" | grep -o 'j-[0-9a-f-]\{20,\}' | tail -1); echo "$(date -u +%H:%M:%S) $n ${id:-FAILED: $(echo "$r" | tail -1 | cut -c1-200)}"; [ -n "$id" ] && echo "$n $id" >> $O
done; echo "wave submitted: $(wc -l < $O) jobs"
