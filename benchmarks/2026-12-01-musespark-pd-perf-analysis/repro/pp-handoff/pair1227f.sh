#!/bin/bash
# pair1227f.sh <1|0: dry> <lanes> <dc|w8|nap> [<suffix>=1] [<seconds>=3600] ["<arms>"="sp pp"]: SP+EP against the PP prefill with its three open fixes in one tree.
#   sp   SP+EP prefill, as in f27-spep80-1 (tree ev)
#   pp   PP prefill, tree "all": muse-main-pd-pp-store-ring-hash @ 6d2547def6 = 4bdc541b18 (tree ev) + the store sized by the host's budget (fork draft
#        #15) + twelve batches in the pipeline (#11) + one hash per prompt on the decode (#12). Settings: store 75 GB a rank, 12 pages a window page, loop depth 5
#   old  PP prefill as in f27-pp80-1 (tree ev, store 72 GB, 16 pages a window page, depth 1): only to split the three, if the counters below do not
# 1P:2D, decode cap 16, 16 chips a run (12 counted), offload trace off everywhere, so 32 chips a pair. Both arms of a pair in the same hour, not over 00:00 UTC.
# The tree is new: one cold compile, about 50 minutes to the start of the client instead of 28. FROM_pp=<run> / FROM_sp=<run>: start from the archive of a finished run.
# NOT BEFORE: #15's store at 75 GB (s27-hwide-7, or 92 GB on the old tree: s27-pmore-9) and #11 at depth 5 have passed the fixed-input recall check.
# READ FIRST, in the log of each server:
#   decode   "[dram-offload] stage store ready ... 59424 pages, 619 windows of 8 pages; ... 600 GiB on the fullest host". Above 640 GiB: stop, the pod would overrun
#   prefill  "max_total_num_tokens=4119040" on every stage as before; the sliding-window pool is about 160K tokens smaller (estimate; 80K at depth 3, measured)
# EACH FIX HAS ITS OWN COUNTER, so one pair judges all three (run e-/f27 values in brackets):
#   store    decode, "[dram-offload] stage landing": miss_no_window in the last quarter hour under 3% of the offers, used_windows below windows [399 of 400 from minute 12]
#   loop     perreq/satstage.py: ten or more batches in the pipeline while three or more requests queue [8]; launches a second at least 10% up
#   hash     perreq/offer_cost.py: under 4 ms per 114K prompt [10 without trace]
# EXPECTED (estimates): 80 lanes 3.4 to 3.8 requests/s [PP 3.16, SP+EP 3.37], mean TTFT 6 to 8 s [9.4, 7.4]; 96 lanes 3.5 to 4.0 [3.03, 3.02]. P90 within 3% of SP+EP
# at 80 lanes. FAILS if requests/s of the last quarter hour at 80 lanes stay under 2.55 [2.33, SP+EP 2.80].
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; dry=$1; L=$2; cd $H || exit 1
[ $# -ge 3 ] || { echo 'usage: pair1227f.sh <1|0: dry> <lanes> <dc|w8|nap> [<suffix>] [<seconds>] ["sp pp"]'; exit 1; }
unset M_PEX M_BYP M_DEX M_COPY_AHEAD M_HC M_SGB M_DHC M_DDRAM M_WPP KVX KV LEAD DC_DRY DC_RX BEST NOTABLE NOIDLE CCFROM UB_CC_FROM ECLOSE PAXA
ev=${TREE_EV:-$T/wt-pd-ppev}; all=${TREE_ALL:-$T/wt-pd-ppfit}; S=${5:-3600}
at() { [ "$(git -C $1 rev-parse --short=10 HEAD 2>/dev/null)" = $2 ] || { echo "$1 is not at $2"; exit 1; }; }
at $ev 4bdc541b18; at $all 6d2547def6
case $3 in nap) run=ub_run.sh from=UB_CC_FROM;; dc) run=dc_run.sh from=CCFROM;; w8) run=w8_run.sh from=CCFROM;; *) echo "cluster $3?"; exit 1;; esac
PP=('PAXA=\"mem_fraction_static\":0.92' ECLOSE=1 PPBUF=1 PPART=8,8,8,8,8,8,8,6 DRAFT=off)
for a in ${6:-sp pp}; do
  case $a in
    sp)  k=spep x=(TREE=$ev NDC=2);;      # matched.sh takes the number of decodes from NDC in this arm, from M_ND in the PP arm
    old) k=pp x=("${PP[@]}" TREE=$ev);;
    pp)  k=pp x=("${PP[@]}" TREE=$all M_WPP=12 M_SGB=75); x[0]+=',\"pp_async_batch_depth\":5';;
    *) echo "arm $a?"; exit 1;;
  esac
  f=FROM_$a; [ -n "${!f:-}" ] && x+=($from=${!f})
  env "${x[@]}" M_OTR=0 M_BYP=3 DRY=$dry MRUN=$H/$run M_MT=0 M_PFRUN=32 M_COPY_MIB=32 M_ND=2 bash ${MATCHED:-matched.sh} $k h-$a$L-${4:-1} $L 16 $S
done
