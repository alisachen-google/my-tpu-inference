#!/bin/bash
# w8wave1225c.sh: recall check that forces host-to-chip prefix loads with a queue: the prefill host pool holds all 24
# prompts (M_HC=80), its chip pool about 15 (KVPOOL 2M), all 24 prompts at a time.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp
export MRUN=$H/w8_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off
KVS="KVC=24x21900 KVCONC=24 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=2000000"
kv() { TREE=$1 CCFROM=$3 KVX="$KVS" M_HC=80 M_SGB=32 M_DHC=40 M_ND=1 bash $H/matched.sh pp $2 24 16 900; }
kv $T/wt-pd-ppkb w-kvctlh j-885b2a5e-d702-45c9-ae44
kv $T/wt-pd-ppla w-kvlah j-1472d03c-35e3-4e05-816f
