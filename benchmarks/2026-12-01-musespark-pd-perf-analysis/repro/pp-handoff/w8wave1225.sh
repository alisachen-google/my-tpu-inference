#!/bin/bash
# w8wave1225.sh: first wave of 2026-12-25 on us-west8. DRY=1 renders only. Every arm runs q-kb80m's PP settings.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp
export MRUN=$H/w8_run.sh CCFROM=j-62adb991-8b8d-49b2-8fbc PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off
KVS="KVC=24x21900 KVCONC=8 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=1000000"
kv() { TREE=$1 KVX="$KVS" M_HC=12 M_SGB=32 M_DHC=40 M_ND=1 bash $H/matched.sh pp $2 8 16 900; }
ax() { TREE=$1 M_ND=2 M_COPY_AHEAD=$3 M_PEX=SGLANG_PP_PREFILL_FORM_DIAG=1 bash $H/matched.sh pp $2 80 16 900; }
kv $T/wt-pd-ppkb w-kvctl
kv $T/wt-pd-pprt w-kvrt
kv $T/wt-pd-ppla w-kvla
ax $T/wt-pd-ppfd w-ctl80 32768
ax $T/wt-pd-ppfd w-ca80 1048576
