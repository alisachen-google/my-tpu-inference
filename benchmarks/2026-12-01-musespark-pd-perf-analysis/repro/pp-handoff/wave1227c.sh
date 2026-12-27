#!/bin/bash
# wave1227c.sh <1|0: dry> "<pairs>" <nap|dc|w8>: early close in AgentX, with the queue bypass on in BOTH arms.
#   e-ctl<i>: bypass; e-ec<i>: bypass + early close. Nothing else differs. One tree, muse-main-pd-pp-next at 7f1c394795.
# 1P:2D, 80 lanes, cap 16, 900 s, 16 chips a run (12 counted), so 32 chips a pair. nap: ask napfree.sh first; cdk clusters: 64 chips at most.
# Both arms compile cold in the first wave: both switches are part of the compile key, and an archive of a recall check does not fit AgentX.
# Later waves: FROM_CTL=<run> FROM_EC=<run> (nap: run name; cdk: job id) start each arm from an archive of its own arm.
# TREE=<path> if the tree is not at the place where setup_new_vm.sh puts it. Always look at the dry render first.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H || exit 1
[ $# = 3 ] || { echo 'usage: wave1227c.sh <1|0: dry> "<pairs>" <nap|dc|w8>'; exit 1; }
unset M_PEX M_BYP M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM ECLOSE
tree=${TREE:-$T/wt-pd-ppnext}
[ "$(git -C $tree rev-parse --short=10 HEAD 2>/dev/null)" = 7f1c394795 ] || { echo "$tree is not at 7f1c394795"; exit 1; }
case $3 in nap) run=ub_run.sh;; dc) run=dc_run.sh;; w8) run=w8_run.sh;; *) echo "cluster $3?"; exit 1;; esac
pp() { # <name> <early close: 1 or empty> <archive or empty>
  local cc=(); if [ -n "${3:-}" ]; then [ $run = ub_run.sh ] && cc=(UB_CC_FROM=$3) || cc=(CCFROM=$3); fi
  env "${cc[@]}" ${2:+ECLOSE=$2} M_BYP=3 DRY=$dry MRUN=$H/$run PPBUF=1 PPART=8,8,8,8,8,8,8,6 \
    M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 DRAFT=off TREE=$tree bash matched.sh pp $1 80 16 900; }
for i in $2; do pp e-ctl$i '' "${FROM_CTL:-}"; pp e-ec$i 1 "${FROM_EC:-}"; done
