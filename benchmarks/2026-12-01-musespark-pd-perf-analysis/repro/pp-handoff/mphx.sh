#!/bin/bash
# mphx.sh <booking namespace r-xxxxx> <plan file>: waits until the booking's queue is open on the phx cluster
# (bodaborg-tpu7x-gsc-phx), then submits every plan line through matched.sh (one knob table for both prefill kernels).
# The plan is read at that moment, so it can be edited until then. Plan lines (# comments):
#   <arm spep|pp|ppt> <name<=20> <lanes> <cap> <seconds> <draft off|on> <tree dir under tmp/> <form agentx|kv130|kv256> [compile cache from <run name> | -] [K=V,K=V for matched.sh]
# GOBY=<HHMM>: see below. kv130 / kv256: the forced-recall checks in their reference forms (PP arms only). Ids in mphx.<queue>.ids.
Q=$1; PLAN=$2; H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H
K="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-gscphx -n $Q"; O=$H/mphx.$Q.ids; : > $O
end=$(( $(date +%s) + ${MAXWAIT:-9000} ))
until timeout 30 $K get localqueue multislice-queue >/dev/null 2>&1; do [ $(date +%s) -ge $end ] && { echo "$Q never appeared"; exit 1; }; sleep 20; done
until [ "$(timeout 30 $K auth can-i create jobsets.jobset.x-k8s.io 2>/dev/null)" = yes ] && [ "$(timeout 30 $K auth can-i create configmaps 2>/dev/null)" = yes ]; do [ $(date +%s) -ge $end ] && { echo "no create rights in $Q"; exit 1; }; sleep 10; done
echo "$(date -u +%H:%M:%S) $Q is open"
# GOBY=<HHMM UTC>: hold the submission until the file <plan>.go exists or that time has come (the plan can be edited until then).
if [ -n "${GOBY:-}" ]; then until [ -e $PLAN.go ] || { n=$(date -u +%H%M); [ "$n" -ge "$GOBY" ] && [ "$n" -lt 1200 ]; }; do sleep 15; done; echo "$(date -u +%H:%M:%S) plan released"; fi
export MRUN=$H/ub_run.sh UB_CLUSTER=phx UB_NS=$Q
grep -v '^#' $PLAN | while read -r arm n l cap secs draft tree form cc extra; do [ -z "$arm" ] && continue; [ "${cc:--}" = - ] && cc=
  case $form in
    kv130) X=(KVX="KVC=24x21900 KVCONC=1 KVR=6 KVGROW=100 KVTOK=500 KVPOOL=1000000" M_HC=12 M_SGB=32 M_DHC=40);;
    kv256) X=(KVX="KVC=12x43800 KVR=4 KVTOK=500 KVPOOL=1000000" M_HC=12 M_SGB=32 M_DHC=40);;
    *) X=(M_NONE=1);;
  esac
  for kv in ${extra//,/ }; do X+=("$kv"); done   # 10th column: K=V,K=V for matched.sh (M_COPY_MIB=64, M_SGB=76, ...)
  r=$(env "${X[@]}" ${cc:+UB_CC_FROM=$cc} DRAFT=$draft TREE=$T/$tree bash $H/matched.sh $arm $n $l $cap $secs 2>&1 </dev/null | tail -1)
  id=$(timeout 30 $K get jobset $n -o name 2>/dev/null); echo "$(date -u +%H:%M:%S) $n ${id:-FAILED: $r}" | cut -c1-300; [ -n "$id" ] && echo "$n $id $arm $form $tree" >> $O
done; echo "$(date -u +%H:%M:%S) wave submitted: $(wc -l < $O) jobs"
