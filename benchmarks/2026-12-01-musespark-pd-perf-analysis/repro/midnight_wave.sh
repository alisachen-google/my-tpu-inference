#!/bin/bash
# midnight_wave.sh <plan file> [tree] [suffix]: just after 00:00 UTC, once the gsc JobSet webhook has been ready for
# three minutes, submit the plan's 1P:1D runs with hi_intv_gsc.sh and wait for their results (gscwait.sh).
# Plan lines: "<schedule policy or fcfs> <lanes>:<cap>:<decodes>"; the file is read when the wave fires, so it can be
# edited or emptied until then. Gives up three hours after midnight if the webhook never stays ready.
set -u; export PATH="$HOME/bin:$PATH"
PLAN=$1; T=${2:-/mnt/disks/scratch/alisachen/tmp/wt-decode-keep}; SF=${3:-pb}
L=/mnt/disks/scratch/alisachen/tmp/lad; U=/mnt/disks/scratch/alisachen/ubench-muse; IDS=$L/wmid.ids
while [ "$(date -u +%H)" -ge 12 ]; do /bin/sleep 20; done; /bin/sleep 30
ready() { KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc timeout 40 kubectl get endpointslices -n slice-controller-system -l kubernetes.io/service-name=slice-controller-webhook-service -o jsonpath='{range .items[*].endpoints[*]}{.conditions.ready}{"\n"}{end}' 2>/dev/null | grep -q true; }
streak=0; tries=0
while [ $streak -lt 6 ]; do
  if ready; then streak=$((streak+1)); else streak=0; fi
  tries=$((tries+1)); [ $tries -gt 360 ] && { echo "$(date -u +%H:%M) webhook never stayed ready: giving up"; exit 1; }
  /bin/sleep 30
done
echo "$(date -u +%H:%M) webhook ready for 3 minutes; tree $(git -C $T branch --show-current) $(git -C $T rev-parse --short HEAD)"
[ -s "$PLAN" ] || { echo "plan is empty: nothing to submit"; exit 0; }
: > $IDS; cd $U
while read -r pol spec; do
  [ -z "${pol:-}" ] && continue
  if [ "$pol" = fcfs ]; then out=$(TREE=$T SFX=$SF bash hi_intv_gsc.sh "$spec" 2>&1 | tail -1); else out=$(TREE=$T SFX=$SF SPOL=$pol bash hi_intv_gsc.sh "$spec" 2>&1 | tail -1); fi
  id=$(echo "$out" | grep -o 'j-[0-9a-f]\{8\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}' | head -1)
  IFS=: read -r l c nd <<< "$spec"
  if [ -n "$id" ]; then echo "$id | 1P:${nd}D lanes $l cap $c $pol chips $((4 * (1 + nd)))" | tee -a $IDS; else echo "not submitted: $pol $spec: $out"; fi
done < "$PLAN"
[ -s $IDS ] && bash $U/gscwait.sh $IDS 90 180
