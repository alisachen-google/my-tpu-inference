#!/bin/bash
# waitany.sh <job ids...>: return when any job is Succeeded/Failed/Deleted or its workload is deactivated.
export PATH="$HOME/bin:$PATH" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
err=0
while :; do
  st=$(cdkx job list -n 300 -o json 2>/dev/null | python3 -c '
import json,sys
try:
    d={j["id"]:j.get("job_status") for j in json.load(sys.stdin)}
    print(" ".join("%s=%s"%(a,d.get(a)) for a in sys.argv[1:]))
except Exception: print("ERR")' "$@")
  wl=$(kubectl get workloads -n cloud-devkit-jobs -o json 2>/dev/null | python3 /mnt/disks/scratch/alisachen/tmp/wl_state.py "$@" | tr ' ' '\n' | grep "active=False" | tr '\n' ' ')
  case "$st" in ERR*) err=$((err+1)); [ $err -ge 4 ] && { echo "$(date -u +%H:%M) CRED"; break; };; *) err=0;; esac
  done_=$(echo "$st" | tr ' ' '\n' | grep "Succeeded\|Failed\|Deleted" | tr '\n' ' ')
  [ -n "$done_" ] && { echo "$(date -u +%H:%M) TERMINAL: $done_"; break; }
  [ -n "$wl" ] && { echo "$(date -u +%H:%M) DEACTIVATED: $wl"; break; }
  /bin/sleep 180
done
