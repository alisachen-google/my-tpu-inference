#!/bin/bash
# wave1225k.sh <step>: Junyan's PP kernel update against the pinned tree, on the us-west8 cdk cluster.
#   pinned tree   tmp/wt-pd-ppkb  muse-main-pd-pp-keep-buf    4936a4b42f
#   kernel branch tmp/wt-pd-ppk   muse-main-pd-pp-kernel-1224 615a2a5885  (pinned + the 9 newer kernel commits of PR #3010)
# Steps, one per call:
#   kv         recall check pair, 8 chips each: render both, check the renders, then submit both together
#   kvcollect  collect both recall checks into <name>.collect.txt
#   kv2        a second recall check pair (replicate), the kernel branch starting from the compile cache of the first
#   kv2collect collect the replicate pair
#   ax         AgentX pair, 16 chips each (1P:2D, 80 lanes, cap 16, 900 s). Only after the recall check passed
#   axcollect  collect both AgentX runs into <name>.collect.txt
#   status     free 4-chip nodes and my active jobs
# Run by the owner in a terminal (it uses the owner's login). Prepared by the Cloudtop agent session, which submits nothing itself.
set -u
step=${1:-}
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" CDK_CLUSTER=cloud-tpu-shared-capacity-cdk
# Settings left over in the calling shell would silently change a run (DC_DRY or DC_RX even turn a render into a submit).
unset M_PEX M_DEX M_COPY_AHEAD M_ND M_HC M_SGB M_DHC M_DDRAM KVX KV LEAD TREE CCFROM DRY DC_DRY DC_RX DC_STORAGE DC_TOPOLOGY UB_DRY UB_RX ALLOW_DIRTY BEST
# The best PP settings (run q-kb80m). They are defaults only on the pinned tree, so every arm gets them explicitly.
export MRUN=$H/w8_run.sh PPBUF=1 PPART=8,8,8,8,8,8,8,6 M_MT=0 M_PFRUN=32 M_COPY_MIB=32 DRAFT=off
# The recall check of w-kvctl (2026-12-25): 24 growing 130K prompts, 8 at a time, 6 rounds, chip pool 1M tokens.
KVS="KVC=24x21900 KVCONC=8 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=1000000"
PIN=$T/wt-pd-ppkb; KER=$T/wt-pd-ppk
PIN_SHA=4936a4b42f; KER_SHA=615a2a5885
PIN_CC_KV=j-885b2a5e-d702-45c9-ae44      # compile cache of the pinned tree (run w-kvctl)
PIN_CC_AX=j-62adb991-8b8d-49b2-8fbc      # compile cache of the pinned tree (AgentX)
N_KVC=x-kvctl; N_KVK=x-kvk; N_AXC=x-ctl80; N_AXK=x-k80; N_KVC2=x-kvctl2; N_KVK2=x-kvk2

die() { echo "wave1225k: $*" >&2; exit 1; }
sha() { git -C "$1" rev-parse --short=10 HEAD; }
jobid() { awk -v n="$1" '$1==n{print $2}' $H/jobs22.txt | tail -1; }

# gsutil's own login fails on this Cloudtop while gcloud storage works. The collectors call gsutil, so if it fails,
# put a small stand-in first on PATH that passes ls, cat and cp on to gcloud storage.
need_storage() {
  if gsutil ls gs://cloud-devkit/tools/ >/dev/null 2>&1; then echo "gsutil: ok"; return; fi
  gcloud storage ls gs://cloud-devkit/tools/ >/dev/null 2>&1 || die "neither gsutil nor gcloud storage can read gs://cloud-devkit: run gcloud auth login"
  mkdir -p $H/shim
  printf '%s\n' '#!/bin/bash' '# Stand-in for gsutil on this Cloudtop: ls, cat and cp go to gcloud storage.' '[ "${1:-}" = -q ] && shift' 'exec gcloud storage "$@"' > $H/shim/gsutil
  chmod +x $H/shim/gsutil; export PATH="$H/shim:$PATH"
  echo "gsutil: fails here, using gcloud storage through $H/shim/gsutil"
}

check_trees() {
  [ "$(sha $PIN)" = $PIN_SHA ] || die "$PIN is at $(sha $PIN), expected $PIN_SHA"
  [ "$(sha $KER)" = $KER_SHA ] || die "$KER is at $(sha $KER), expected $KER_SHA"
  [ -z "$(git -C $PIN status --porcelain)" ] || die "$PIN has uncommitted changes"
  [ -z "$(git -C $KER status --porcelain)" ] || die "$KER has uncommitted changes"
}

kv() { DRY=$DRYRUN TREE=$1 CCFROM=$3 KVX="$KVS" M_HC=12 M_SGB=32 M_DHC=40 M_ND=1 bash $H/matched.sh pp $2 8 16 900; }
ax() { DRY=$DRYRUN TREE=$1 CCFROM=$3 M_ND=2 bash $H/matched.sh pp $2 80 16 900; }

# Render one arm, then require "chips <n> ... bad 0" from checkrender.py.
render_ok() { # <kv|ax> <tree> <name> <cache> <chips>
  rm -f $H/$3.dc.rendered.yaml
  # matched.sh returns 1 after a dry render (it has no job id to record), so the render is judged by its file, not by the exit code.
  DRYRUN=1 $1 $2 $3 "$4"
  [ -s $H/$3.dc.rendered.yaml ] || die "render of $3 produced no file. See $H/$3.dc.render.err"
  out=$(python3 $H/checkrender.py $H/$3.dc.rendered.yaml 2>&1 | tail -1); echo "  $out"
  echo "$out" | grep -q "chips $5 .*bad 0" || die "render of $3 is not clean (want: chips $5, bad 0). See $H/$3.dc.render.err"
}

case "$step" in
  status)
    bash $H/w8free.sh;;
  kv)
    check_trees; need_storage; bash $H/w8free.sh
    [ -n "$(jobid $N_KVC)$(jobid $N_KVK)" ] && die "$N_KVC or $N_KVK is already in jobs22.txt: not submitting twice"
    echo "== render"
    render_ok kv $PIN $N_KVC $PIN_CC_KV 8
    render_ok kv $KER $N_KVK "" 8
    echo "== submit (2 jobs, 8 chips each; the kernel branch boots cold)"
    DRYRUN=0 kv $PIN $N_KVC $PIN_CC_KV
    [ -n "$(jobid $N_KVC)" ] || die "$N_KVC got no job id: not submitting $N_KVK. Read the lines above"
    DRYRUN=0 kv $KER $N_KVK ""
    [ -n "$(jobid $N_KVK)" ] || die "$N_KVK got no job id, but $N_KVC ($(jobid $N_KVC)) is submitted. Tell the agent before doing anything else"
    echo "== submitted"; grep -E "^($N_KVC|$N_KVK) " $H/jobs22.txt
    echo "Watch (optional, exits when a job ends):  bash $H/w8watch.sh /tmp/wave1225k.done $(jobid $N_KVC) $(jobid $N_KVK)"
    echo "When both ended:                          bash $H/wave1225k.sh kvcollect";;
  kvcollect)
    need_storage; cd $H
    for n in $N_KVC $N_KVK; do id=$(jobid $n); [ -n "$id" ] || die "$n has no job id in jobs22.txt"
      echo "== $n $id"; bash kvcollect_cdk.sh $n $id 2>&1 | tee $n.collect.txt; done
    echo "Collected: $H/$N_KVC.collect.txt $H/$N_KVK.collect.txt. Tell the agent; do not delete the jobs before it has read them.";;
  kv2)
    check_trees; need_storage; bash $H/w8free.sh
    [ -n "$(jobid $N_KVC2)$(jobid $N_KVK2)" ] && die "$N_KVC2 or $N_KVK2 is already in jobs22.txt: not submitting twice"
    kcc=$(jobid $N_KVK); [ -n "$kcc" ] || die "no first recall check of the kernel branch in jobs22.txt: run 'kv' first"
    echo "== render"
    render_ok kv $PIN $N_KVC2 $PIN_CC_KV 8
    render_ok kv $KER $N_KVK2 $kcc 8
    echo "== submit (2 jobs, 8 chips each; kernel branch compile cache from $kcc)"
    DRYRUN=0 kv $PIN $N_KVC2 $PIN_CC_KV
    [ -n "$(jobid $N_KVC2)" ] || die "$N_KVC2 got no job id: not submitting $N_KVK2. Read the lines above"
    DRYRUN=0 kv $KER $N_KVK2 $kcc
    [ -n "$(jobid $N_KVK2)" ] || die "$N_KVK2 got no job id, but $N_KVC2 ($(jobid $N_KVC2)) is submitted. Tell the agent before doing anything else"
    echo "== submitted"; grep -E "^($N_KVC2|$N_KVK2) " $H/jobs22.txt
    echo "When both ended:  bash $H/wave1225k.sh kv2collect";;
  kv2collect)
    need_storage; cd $H
    for n in $N_KVC2 $N_KVK2; do id=$(jobid $n); [ -n "$id" ] || die "$n has no job id in jobs22.txt"
      echo "== $n $id"; bash kvcollect_cdk.sh $n $id 2>&1 | tee $n.collect.txt; done
    echo "Collected: $H/$N_KVC2.collect.txt $H/$N_KVK2.collect.txt. Tell the agent.";;
  ax)
    check_trees; need_storage; bash $H/w8free.sh
    [ -n "$(jobid $N_AXC)$(jobid $N_AXK)" ] && die "$N_AXC or $N_AXK is already in jobs22.txt: not submitting twice"
    kcc=$(jobid $N_KVK); [ -n "$kcc" ] || die "no recall check of the kernel branch in jobs22.txt: run 'kv' first"
    echo "== render"
    render_ok ax $PIN $N_AXC $PIN_CC_AX 16
    render_ok ax $KER $N_AXK $kcc 16
    echo "== submit (2 jobs, 16 chips each; kernel branch compile cache from $kcc)"
    DRYRUN=0 ax $PIN $N_AXC $PIN_CC_AX
    [ -n "$(jobid $N_AXC)" ] || die "$N_AXC got no job id: not submitting $N_AXK. Read the lines above"
    DRYRUN=0 ax $KER $N_AXK $kcc
    [ -n "$(jobid $N_AXK)" ] || die "$N_AXK got no job id, but $N_AXC ($(jobid $N_AXC)) is submitted. Tell the agent before doing anything else"
    echo "== submitted"; grep -E "^($N_AXC|$N_AXK) " $H/jobs22.txt
    echo "When both ended:  bash $H/wave1225k.sh axcollect";;
  axcollect)
    need_storage; cd $H
    for n in $N_AXC $N_AXK; do id=$(jobid $n); [ -n "$id" ] || die "$n has no job id in jobs22.txt"
      echo "== $n $id"; CH=12 bash dccollect.sh $n $id 80 16 2>&1 | tee $n.collect.txt; done
    echo "Collected: $H/$N_AXC.collect.txt $H/$N_AXK.collect.txt. Tell the agent.";;
  *) sed -n '2,12p' "$0"; exit 1;;
esac
