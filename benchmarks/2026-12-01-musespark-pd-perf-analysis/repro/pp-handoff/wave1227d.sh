#!/bin/bash
# wave1227d.sh <1|0: dry> "<replicates>|kv" <nap|dc|w8> ["<arms>"]: a larger KV pool on the PP prefill. One tree, muse-main-pd-pp-mem at 2759857869
# (= muse-main-pd-pp-next 7f1c394795 + the pruning part of #3106: the last stage drops 7.70 GiB of draft weights a prefill never runs).
#   ctl<i>  weights kept, static memory share 0.90: today's pool, 2.81M tokens
#   mem<i>  weights dropped, share 0.92: estimated pool 4.15M tokens (poolsize.py). Not higher: at 0.93 the middle stages keep 0.4 GiB beyond
#           the worst case of the hand-off, at 0.92 1.3 GiB; #3102 reports up to 0.9 GiB lost to fragmentation. 0.95 needs its cap on live receives
#   ml<i>   mem at 96 lanes: with today's pool more lanes add nothing in the queueing model, with the larger one +9% to +21%. Not 120: hardly more in the
#           model, and the cache found fewer tokens at 96 lanes already (93.6% in nh2d96 on 2026-12-22, 95.0% at 80 today). Read "found" with the result
#   ec<i>   ctl + early close        em<i>  mem + early close
# Default arms "ctl mem ml" (48 chips a replicate). "ctl mem ec em" (64 chips) answers early close and the pool in one wave, each from both
# halves of the runs: use it if wave1227c.sh has not run yet. The queue bypass is on in every arm.
# "kv": the recall check that must pass first, 1P:1D, 8 chips each: m-kvc weights kept, m-kvm dropped (cdk clusters: dc or w8).
# 1P:2D, 80 lanes (ml: 96), cap 16, 900 s, 16 chips a run (12 counted). nap: ask napfree.sh first; cdk clusters: 64 chips at most. Cold compile in every arm.
# READ THIS FIRST, before the timed phase: every prefill stage logs "max_total_num_tokens=" (mem, ml, em: about 4.15M; ctl, ec: 2.81M) and the last
# stage logs "Dropped unused PP disaggregated-prefill DFlash draft submodules: 7.70 GiB". RESOURCE_EXHAUSTED on a stage: rerun mem with share 0.90 (3.73M).
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H || exit 1
[ $# -ge 3 ] || { echo 'usage: wave1227d.sh <1|0: dry> "<replicates>|kv" <nap|dc|w8> ["ctl mem ml ec em"]'; exit 1; }
unset M_PEX M_BYP M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM ECLOSE PAXA
tree=${TREE:-$T/wt-pd-ppmem}
[ "$(git -C $tree rev-parse --short=10 HEAD 2>/dev/null)" = 2759857869 ] || { echo "$tree is not at 2759857869"; exit 1; }
case $3 in nap) run=ub_run.sh;; dc) run=dc_run.sh;; w8) run=w8_run.sh;; *) echo "cluster $3?"; exit 1;; esac
KEEP=SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS=0; SHARE='\"mem_fraction_static\":0.92'
pp() { # <name> <lanes> <decodes> <K=V ...>
  local n=$1 l=$2 nd=$3; shift 3
  env "$@" M_BYP=3 DRY=$dry MRUN=$H/$run PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=$nd DRAFT=off TREE=$tree bash matched.sh pp $n $l 16 900; }
if [ "$2" = kv ]; then
  [ $run = ub_run.sh ] && { echo "the recall check runs on dc or w8"; exit 1; }
  KVS="KVC=24x21900 KVCONC=24 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=2000000"
  pp m-kvc 24 1 M_PEX=$KEEP KVX="$KVS" M_SGB=32 M_DHC=40; pp m-kvm 24 1 PAXA="$SHARE" KVX="$KVS" M_SGB=32 M_DHC=40; exit; fi
for i in $2; do for a in ${4:-ctl mem ml}; do case $a in
  ctl) pp m-ctl$i 80 2 M_PEX=$KEEP;; mem) pp m-mem$i 80 2 PAXA="$SHARE";;
  ml) pp m-ml$i 96 2 PAXA="$SHARE";;
  ec) pp m-ec$i 80 2 M_PEX=$KEEP ECLOSE=1;; em) pp m-em$i 80 2 PAXA="$SHARE" ECLOSE=1;; *) echo "arm $a?"; exit 1;; esac; done; done
