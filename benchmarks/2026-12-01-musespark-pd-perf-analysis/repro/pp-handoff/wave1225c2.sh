#!/bin/bash
# wave1225c2.sh <1|0: dry> <runner> <compile job of the covered-offer tree> <pairs>: c-ctl* pinned tree, c-cov* covered-offer. cdk clusters.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; run=$2; cc=$3; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM
pp() { DRY=$dry MRUN=$H/$run PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 DRAFT=off TREE=$1 CCFROM=$2 bash matched.sh pp $3 80 16 900; }
for i in $4; do pp $T/wt-pd-pprt j-ea3e63d6-9a63-4ff8-994d c-ctl$i; pp $T/wt-pd-pprtcov $cc c-cov$i; done
