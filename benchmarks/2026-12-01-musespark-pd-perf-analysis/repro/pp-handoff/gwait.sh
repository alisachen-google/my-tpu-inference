#!/bin/bash
# gwait.sh <name prefixes, comma> <count> [secs]: wait until the cdk runs of that prefix in jobs22.txt ended; early return on Failed/Deleted.
export PATH=$HOME/bin:$PATH KUBECONFIG=$HOME/.config/cdk/kubeconfig CDK_ROOT_DIR=$HOME/cloud-devkit; end=$((SECONDS+${3:-14400})); last=
while [ $SECONDS -lt $end ]; do
  s=$(cdkx job list -n 200 -o json 2>/dev/null | python3 -c '
import json,sys
w={l.split()[1]:l.split()[0] for l in open("/mnt/disks/scratch/alisachen/ubench-muse/jobs22.txt") if l.startswith(tuple(sys.argv[1].split(","))) and " j-" in l}
print(" ".join(sorted(w[r["id"]]+"="+str(r["job_status"]) for r in json.load(sys.stdin) if r["id"] in w)))' "$1" 2>/dev/null)
  [ -n "$s" ] && [ "$s" != "$last" ] && { echo "$(date -u +%H:%M:%S) $s"; last=$s; }
  case "$s" in *Failed*|*Deleted*) echo "a run failed"; exit 0;; esac
  [ "$(echo "$s" | grep -o Succeeded | wc -l)" = "$2" ] && { echo done; exit 0; }
  sleep 90
done; echo "timeout: $last"
