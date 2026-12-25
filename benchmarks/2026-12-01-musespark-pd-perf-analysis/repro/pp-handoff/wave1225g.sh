#!/bin/bash
# wave1225g.sh <1|0: dry>: PP8 against SP+EP prefill on the SAME tree (ded96a5168, covered-offer drop), two pairs, default cluster, 1P:2D, 80 lanes, cap 16, 900 s.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM
export DRAFT=off TREE=$T/wt-pd-pprtcov MRUN=$H/dc_run.sh
for i in 1 2; do
  DRY=$dry NDC=2 bash matched.sh spep g-sp$i 80 16 900
  DRY=$dry PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 CCFROM=j-f50128b3-ea85-432a-b1d2 bash matched.sh pp g-pp$i 80 16 900
done
