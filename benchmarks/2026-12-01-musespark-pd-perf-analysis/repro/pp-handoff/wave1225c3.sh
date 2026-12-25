#!/bin/bash
# wave1225c3.sh <1|0: dry> "<pairs>": nap batch 2 of c-ctl* (pinned) vs c-cov* (covered-offer); each tree starts from its own archive of batch 1.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM
pp() { UB_CC_FROM=$2 DRY=$dry MRUN=$H/ub_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 DRAFT=off TREE=$1 CCFROM=none bash matched.sh pp $3 80 16 900; }
for i in $2; do pp $T/wt-pd-pprt c-ctl4 c-ctl$i; pp $T/wt-pd-pprtcov c-cov4 c-cov$i; done
