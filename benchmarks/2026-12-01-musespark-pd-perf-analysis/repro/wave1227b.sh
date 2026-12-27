#!/bin/bash
# wave1227b.sh <1|0: dry> "<pairs>": the queue bypass (#3104) alone, nap: b-ctl* off against b-byp* at most 3 skips. One tree
# (muse-main-pd-pp-bypass = pinned ded96a5168 + #3104), both arms compile cold. 1P:2D, 80 lanes, cap 16, 900 s.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM ECLOSE
pp() { M_PEX=$2 DRY=$dry MRUN=$H/ub_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 DRAFT=off TREE=$T/wt-prs CCFROM=none bash matched.sh pp $1 80 16 900; }
[ "$(git -C $T/wt-prs rev-parse --short=10 HEAD)" = 4d8575af88 ] || { echo "wt-prs is not at the bypass branch"; exit 1; }
for i in $2; do pp b-ctl$i ''; pp b-byp$i SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS=3; done
