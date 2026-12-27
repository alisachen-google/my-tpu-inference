#!/bin/bash
# wave1227e.sh <1|0: dry> "<replicates>|kv" <nap|dc|w8> ["<arms>"]: the PP prefill with its KV pool relieved, and with two fixes of its scheduler loop.
# An arm is a set of letters, "ctl" is none of them (today's settings, weights kept, share 0.90, 2.81M tokens of KV):
#   m  larger KV pool: unused draft weights dropped, memory share 0.92, estimated 4.15M tokens
#   v  early close with the early vote: the KV is handed over and freed sooner
#   c  two loop fixes (tree "loop"; every arm without c runs tree "ev"): a stage passes a result on as soon as it has it, not in its next step, and
#      the chunk of a long prompt is cut only for requests that memory admits
#   l  96 lanes instead of 80
# Letters go in the order m v c l. Default arms "ctl c mv mvc", 64 chips a replicate: two questions, each answered by all four runs
# (relieved pool: mv, mvc against ctl, c; loop fixes: c, mvc against ctl, mv). Next: the better of them against itself with 96 lanes ("mvc mvcl").
# To split mv: "ctl m v mv". To split c: TREE_LOOP=<checkout of muse-main-pd-pp-chunk-fit> PIN_LOOP=a2f13ab3a4 runs the chunk cut alone.
# "kv": the recall check that must pass first, 1P:1D, 8 chips a run, dc or w8: v-kvm larger pool only (control), v-kvmvc all three. The vote lets go of
# pages about 1.6 s sooner; a page given out while the decode still reads it is what this check must not find.
# Trees: ev   = muse-main-pd-pp-early-vote at 4bdc541b18 (muse-main-pd-pp-mem 2759857869 + the early vote; without v it runs that tree's code path)
#        loop = muse-main-pd-pp-relay at 327c418677 (ev + chunk cut + relay; sglang_tpu/ is identical, so an archive of one tree fits the other)
# FROM_ctl=<run> FROM_mv=<run> (FROM_m, FROM_v): start from the compile archive of a finished run with the same m and v (nap: run name, cdk: job id).
# 1P:2D, cap 16, 900 s, 16 chips a run (12 counted). nap: ask napfree.sh first; cdk clusters: 64 chips at most.
# READ FIRST, before the timed phase: "max_total_num_tokens=" on every prefill stage (2.81M; with m about 4.15M).
# THEN, after about 100 requests, on the first prefill stage: "PP prefill row released ... result->release": about 1.9 s on average, with v 0.3 to 0.5 s in
# the eight-stage model (votesim.py). Above 1 s with v the votes do not arrive early: stop that arm and read why.
# AFTER: requests/s over 300 to 900 s as well (before 300 s the client limits the load). perreq/stagewait.py over 330 to 900 s: launches after input and
# device were ready cost 200 to 260 ms a batch on stages 1 to 7 today, 37 to 64 on even ones; with c under 60 together. perreq/cutalone.py: launches cut
# for nobody, 11% today, 0 with c. If either stays as it is with c, the fix does not work on TPU: stop that arm and read why.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; cd $H || exit 1
[ $# -ge 3 ] || { echo 'usage: wave1227e.sh <1|0: dry> "<replicates>|kv" <nap|dc|w8> ["ctl c mv mvc"]'; exit 1; }
unset M_PEX M_BYP M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM ECLOSE PAXA
ev=${TREE_EV:-$T/wt-pd-ppev}; loop=${TREE_LOOP:-$T/wt-pd-pprelay}
at() { [ "$(git -C $1 rev-parse --short=10 HEAD 2>/dev/null)" = $2 ] || { echo "$1 is not at $2"; exit 1; }; }
at $ev 4bdc541b18; at $loop ${PIN_LOOP:-327c418677}
case $3 in nap) run=ub_run.sh from=UB_CC_FROM;; dc) run=dc_run.sh from=CCFROM;; w8) run=w8_run.sh from=CCFROM;; *) echo "cluster $3?"; exit 1;; esac
pp() { # <arm> <name> <lanes> <decodes> <K=V ...>
  local a=$1 n=$2 l=$3 nd=$4 t=$ev kv=() k f; shift 4; [ $a = ctl ] && a=
  case $a in *m*) kv=('PAXA=\"mem_fraction_static\":0.92');; *) kv=(M_PEX=SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS=0);; esac
  case $a in *v*) kv+=(ECLOSE=1);; esac; case $a in *c*) t=$loop;; esac
  k=${a//[cl]/}; f=FROM_${k:-ctl}; [ -n "${!f:-}" ] && kv+=($from=${!f})
  env "${kv[@]}" "$@" M_BYP=3 DRY=$dry MRUN=$H/$run PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=$nd DRAFT=off TREE=$t bash matched.sh pp $n $l 16 900; }
if [ "$2" = kv ]; then
  [ $run = ub_run.sh ] && { echo "the recall check runs on dc or w8"; exit 1; }
  for a in ${4:-m mvc}; do pp $a v-kv$a 24 1 KVX="KVC=24x21900 KVCONC=24 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=2000000" M_SGB=32 M_DHC=40; done; exit; fi
arms=${4:-ctl c mv mvc}
for a in $arms; do [[ $a = ctl || $a =~ ^m?v?c?l?$ ]] || { echo "arm $a?"; exit 1; }; done
for i in $2; do for a in $arms; do case $a in *l) [ $a = ctl ] && l=80 || l=96;; *) l=80;; esac; pp $a v-$a$i $l 2; done; done
