#!/bin/bash
# wave1225z.sh <1|0: dry> [pairs, default "1 2 3 4"]: SGLANG_TPU_PP_CHUNK_SPREAD 1 (z-sp*) against the default 2 (z-ct*), nap, pinned tree.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H
unset M_PEX M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM
export DRAFT=off UB_CC_FROM=q-kb80m
pp() { DRY=$dry MRUN=$H/ub_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 M_PEX=$2 TREE=$T/wt-pd-ppkb bash matched.sh pp $1 80 16 900; }
for i in ${2:-1 2 3 4}; do pp z-ct$i ""; pp z-sp$i SGLANG_TPU_PP_CHUNK_SPREAD=1; done
