#!/bin/bash
# w8watch.sh <done-file> <job ids...>: exit when a job not yet in <done-file> ends, when a pod is not Running 20 min after start, or when the token fails.
D=$1; shift; touch $D; t0=$(date +%s)
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" CDK_CLUSTER=cloud-tpu-shared-capacity-cdk
miss=0
while true; do
  out=$(timeout 90 cdkx job list -n 60 -o json 2>/dev/null | python3 -c '
import json,sys
ids=sys.argv[2:]; done=set(open(sys.argv[1]).read().split())
for j in json.load(sys.stdin):
    if j["id"] in ids: print(j["id"],j.get("job_status"),j.get("state"),"NEW" if j["id"] not in done and j.get("job_status") in ("Succeeded","Failed","Deleted") else "-")' $D "$@" 2>/dev/null)
  if [ -z "$out" ]; then miss=$((miss+1)); [ $miss -ge 5 ] && { echo "$(date -u +%H:%M) cdk unreadable 5 times"; exit 1; }; else miss=0; fi
  if echo "$out" | grep -q " NEW$"; then date -u +%H:%M; echo "$out"; echo "$out" | awk '$4=="NEW"{print $1}' >> $D; exit 0; fi
  if [ $(( $(date +%s)-t0 )) -gt 1200 ] && [ ! -e $D.podwarn ]; then
    p=$(timeout 60 kubectl get pods -n cloud-devkit-jobs --no-headers 2>/dev/null | grep -F "$(printf '%s\n' "$@")" | grep -v "Running\|Completed")
    q=$(echo "$out" | grep -i "InQueue\|InitFailed")
    [ -n "$p$q" ] && { touch $D.podwarn; date -u +%H:%M; echo "not running after 20 min:"; echo "$p"; echo "$q"; exit 0; }
  fi
  sleep 120
done
