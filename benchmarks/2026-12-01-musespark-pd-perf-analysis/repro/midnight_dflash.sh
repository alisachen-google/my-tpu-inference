#!/bin/bash
# midnight_dflash.sh: after 00:03 UTC, the draft-kernel checks of the merged tree (muse-main-pd-dflash2) on nap:
# the fast KV accuracy check with the kernels on, then cap 8 off/on and cap 16 on.
cd /mnt/disks/scratch/alisachen/ubench-muse
while [ "$(date -u +%H)" != "00" ] || [ "$(date -u +%M)" -lt 3 ]; do sleep 30; done; date -u +"%F %H:%M"
M=/mnt/disks/scratch/alisachen/tmp/wt-pd-dflash2
D="SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=1,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=1,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=1"
bash kvfast_nap.sh $M 128k kvdfon "$D"
TREE=$M bash nap_1p1d_lpf.sh "df8on 42 8 2700 12 $D" "df8off 42 8 2700 12" "df16on 56 16 2700 12 $D"
sleep 60; kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-nap -n ubench-regression-tests get jobsets | cut -c1-90
for n in kvdfon df8on df8off df16on; do echo "$n $(grep -o 'DFLASH_[A-Z_]*MEGAKERNEL\|FUSED_[A-Z_]*' $n.rendered.yaml 2>/dev/null | sort -u | tr '\n' ' ')"; done
