#!/bin/bash
# wave1225c1.sh <1|0: dry>: recall checks of the covered-offer tree, default cluster.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM
export MRUN=$H/dc_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off M_ND=1 TREE=$T/wt-pd-pprtcov
export KVX="KVC=24x21900 KVCONC=8 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=1000000" M_SGB=32 M_DHC=40
DRY=$1 M_HC=12 bash matched.sh pp c-kvcov 8 16 900
DRY=$1 M_HC=24 bash matched.sh pp c-kvcovr 8 16 900
