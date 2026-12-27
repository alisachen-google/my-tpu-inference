#!/bin/bash
# wave1227a.sh <1|0: dry>: recall checks of muse-main-pd-pp-next with early close and the queue bypass on, 1P:1D, 8 chips each.
# h-kvn: 12 GB host pool a rank (the decode's DRAM is read back); h-kvnr: 24 GB (offers and their drops).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM ECLOSE
export MRUN=$H/dc_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off M_ND=1 TREE=$T/wt-prs
export ECLOSE=1 M_PEX=SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS=3
export KVX="KVC=24x21900 KVCONC=8 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=1000000" M_SGB=32 M_DHC=40
DRY=$1 M_HC=12 bash matched.sh pp h-kvn 8 16 900
DRY=$1 M_HC=24 bash matched.sh pp h-kvnr 8 16 900
