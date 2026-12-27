#!/bin/bash
# matched.sh <arm> <name> <lanes> <cap> <seconds>: one knob set for both prefill kernels (2026-12-22: "only keep the prefill
# kernel different"). us-west8, 1P:1D. Arms:
#   spep  the SP+EP reference (megakernel prefill), the values every shared knob takes below;
#   pp    the PP8 prefill with every shared knob at the SP+EP value;
#   ppt   pp with the three values the PP recipe tuned for the pipeline (32 running requests on the prefill, 24 transfer
#         slots, 1,048,576 tokens of copy-ahead).
# TREE=<serving tree for both pods> (default the combined tree: write_back on the PP prefill, the decode frees a finished
# request behind either prefill, bounded landing, fused draft kernels). DRAFT=off (default: the three fused draft kernels
# off on both, as the reference ran) or on (the tree's default, on both). M_SGB / M_DHC: the PP decode's stage store and
# its own HiCache, GB a rank (the SP+EP decode has one pool, M_DDRAM, default 84). KV=1 appends the check arguments in KVX.
# What stays different is what the prefill program needs: tp/ep/pp sizes, MoE backend, compile sizes, receive interval 1,
# overlap schedule off, static memory 0.9, chunk target (TGT), bf16 draft KV, the pipeline transfer, and the stage push
# path of the PP offload (LEAD, WPP, the store).
set -u; arm=$1; n=$2; l=$3; cap=$4; secs=$5
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp
# The tree: TREE=<path>, else the one pinned in $H/BEST_TREE (path and commit). The launch prints the tree's branch and
# commit, refuses a tree with uncommitted changes (the job stages the directory as it is; ALLOW_DIRTY=1 overrides), and
# refuses the pinned path at another commit. On the pinned tree the pp arm takes the best PP settings unless they are
# given: buffered hand-off with partition 8,8,8,8,8,8,8,6, no transfer-slot limit, 32 running requests on the prefill,
# 32 MiB landing copies (run q-kb80m). BEST=0 turns those defaults off (the old matched values).
read -r BT_PATH BT_SHA < <(grep -v '^#' $H/BEST_TREE | head -1)
TREE=${TREE:-$BT_PATH}
T_SHA=$(git -C "$TREE" rev-parse --short=10 HEAD 2>/dev/null) || { echo "matched.sh: $TREE is not a git tree"; exit 1; }
T_BR=$(git -C "$TREE" rev-parse --abbrev-ref HEAD); T_DIRTY=$(git -C "$TREE" status --porcelain | wc -l)
[ "$T_DIRTY" != 0 ] && [ "${ALLOW_DIRTY:-0}" != 1 ] && { echo "matched.sh: $TREE has $T_DIRTY uncommitted changes: not launching"; exit 1; }
[ "$TREE" = "$BT_PATH" ] && [ "$T_SHA" != "$BT_SHA" ] && { echo "matched.sh: pinned tree $TREE is at $T_SHA, BEST_TREE says $BT_SHA: not launching"; exit 1; }
if [ "$TREE" = "$BT_PATH" ] && [ "${BEST:-1}" = 1 ] && [ "$arm" != spep ]; then
  export PPBUF=${PPBUF-1} PPART=${PPART-8,8,8,8,8,8,8,6}; M_MT=${M_MT:-0}; M_PFRUN=${M_PFRUN:-32}; M_COPY_MIB=${M_COPY_MIB:-32}
fi
echo "matched.sh: tree $TREE branch $T_BR commit $T_SHA$([ "$TREE" = "$BT_PATH" ] && echo ' (pinned best tree)')"
M_HC=${M_HC:-80}; M_HSF=0.3; M_PFRUN=${M_PFRUN:-16}; M_MT=${M_MT:-12}; M_DDRAM=${M_DDRAM:-84}; M_SGB=${M_SGB:-72}; M_DHC=${M_DHC:-6}
M_FREE_AHEAD=262144; M_COPY_AHEAD=${M_COPY_AHEAD:-32768}
OFFD="SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL=0,SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK=0,SGLANG_TPU_DFLASH_FUSED_KV_WRITER=0"
D="SGLANG_TPU_DFLASH_FP8_DRAFT=0"; [ "${DRAFT:-off}" = off ] && D="$D,$OFFD"
# M_BYP=<skips>: the queue bypass (#3104) on the prefill of EITHER arm: at most <skips> smaller requests may pass a queue head that does not fit
# into memory (3 = the setting measured on 2026-12-27). Needs a tree that has it; refused otherwise, because the engine would ignore it silently.
BYP=${M_BYP:+,SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS=$M_BYP}
[ -n "$BYP" ] && ! grep -q SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS "$TREE/sglang_tpu/envs.py" && { echo "matched.sh: $TREE has no queue bypass, M_BYP would do nothing: not launching"; exit 1; }
# MRUN=<runner> (default w8_run.sh: us-west8 cdk). A booking on the phx cluster: MRUN=$H/ub_run.sh UB_CLUSTER=phx UB_NS=r-xxxxx.
MRUN=${MRUN:-$H/w8_run.sh}
export DC_RX="COMPILE_CACHE_SAVE=true${CCFROM:+ COMPILE_CACHE_FROM=$CCFROM}" UB_RX="COMPILE_CACHE_SAVE=true"; [ "${DRY:-0}" = 1 ] && export DC_DRY=1 UB_DRY=1 DRY=1 || unset DC_DRY UB_DRY DRY
case $arm in
  spep) cd $H; r=$(VERQ=4 HC=$M_HC PFRUN=$M_PFRUN PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0$BYP DAXX='\"hicache_size\":'$M_DDRAM TREE=$TREE RUNNER=$MRUN \
          bash nap_1p1d_lpf.sh "$n $l $cap $secs $M_MT $D" 2>&1 </dev/null);;
  pp|ppt) pf=$M_PFRUN; mt=$M_MT; ca=$M_COPY_AHEAD; [ $arm = ppt ] && { pf=32; mt=24; ca=1048576; }
        PEX="SGLANG_RECOMPUTE_DIAG_MIN_TOKENS=4096,SGLANG_CACHE_WAIT_DIAG=1,SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1,SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1,SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON=1,SGLANG_TPU_HICACHE_FREE_AHEAD=$M_FREE_AHEAD,SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS=$ca"
        dex=${D#SGLANG_TPU_DFLASH_FP8_DRAFT=0}; dex=${dex#,}
        # M_ND=<n>: decode engines behind the one PP prefill (default 1; 3 fills a 16-chip slice).
        # M_WPP=<n>: Full pages the PP decode's stage store holds per page of sliding window (default 16 = one window per 128
        # pages; empty = the tree's own default). 16 runs out of windows after 12 minutes at 80 lanes. Use M_WPP=12 with
        # M_SGB=92, and with M_SGB=75 on trees that have fork draft #15 (92 would overrun the pod there).
        # M_OTR=0: no offload event trace. The SP+EP arm never traces, so a matched pair needs 0 (default 1).
        # M_COPY_MIB=<n>: MiB of one copy onto a decode rank's chips (trees from bc6f2c1067; unset = the tree's 256).
        # M_PEX=<K=V>: one more setting for the PP prefill engine only (e.g. SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1).
        [ -n "${M_PEX:-}" ] && PEX="$PEX,$M_PEX"
        PEX="$PEX$BYP"
        # M_DEX=<K=V>: one more setting for the decode engines only (e.g. SGLANG_RAIDEN_PIPELINE_COORD_WORKERS=6). M_MT=<n>: decode transfer slots.
        [ -n "${M_DEX:-}" ] && dex="${dex:+$dex,}$M_DEX"
        [ -n "${M_COPY_MIB:-}" ] && { PEX="$PEX,SGLANG_RAIDEN_DECODE_COPY_MIB=$M_COPY_MIB"; dex="${dex:+$dex,}SGLANG_RAIDEN_DECODE_COPY_MIB=$M_COPY_MIB"; }
        cd $T; r=$(env ${KVX:-} LEAD=${LEAD:-1600000} WPP=${M_WPP-16} TGT=300 HC=$M_HC HSF=$M_HSF PFRUN=$pf MT=$mt SGB=$M_SGB DHC=$M_DHC OTR=${M_OTR-1} NP=1 ND=${M_ND:-1} TREE=$TREE \
          PEX="$PEX" ${dex:+DEX="$dex"} bash $MRUN $n $T/ppoff_submit_x.sh $l $cap $secs $n 2>&1 </dev/null);;
  *) echo "arm $arm?"; exit 1;;
esac
id=$(echo "$r" | grep -o 'j-[0-9a-f]\{8\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}\|ub:[a-z0-9-]*' | tail -1)
echo "$(date -u +%H:%M:%S) $n $arm ${id:-$(echo "$r" | tail -2 | cut -c1-260)}"; [ -n "$id" ] && [ "${DRY:-0}" != 1 ] && echo "$n $id w8 $T_BR $T_SHA" >> $H/jobs22.txt
