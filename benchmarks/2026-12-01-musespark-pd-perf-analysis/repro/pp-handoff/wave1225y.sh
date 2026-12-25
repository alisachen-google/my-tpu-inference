#!/bin/bash
# wave1225y.sh <1|0: dry>: recall time estimate against the pinned tree, three pairs, and one SP+EP reference.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE
export DRAFT=off
pp() { DRY=$dry MRUN=$H/$1 PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 TREE=$T/$2 CCFROM=$4 bash matched.sh pp $3 80 16 900; }
C=j-62adb991-8b8d-49b2-8fbc; R=j-ea3e63d6-9a63-4ff8-994d
pp w8_run.sh wt-pd-ppkb y-ctl1 $C; pp w8_run.sh wt-pd-pprt y-rt1 $R
pp w8_run.sh wt-pd-ppkb y-ctl2 $C; pp w8_run.sh wt-pd-pprt y-rt2 $R
pp dc_run.sh wt-pd-ppkb y-ctl3 $C; pp dc_run.sh wt-pd-pprt y-rt3 $R
DRY=$dry NDC=2 MRUN=$H/dc_run.sh TREE=$T/wt-pd-ppkb CCFROM=j-a08d703b-89d5-4241-aafe bash matched.sh spep y-sp3 80 16 900
