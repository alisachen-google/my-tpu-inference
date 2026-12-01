#!/usr/bin/env bash
# gsc_logtail.sh <job-id>: on gsc the archived server log keeps only its tail (k8s-sync-log), so the scheduler lines
# have to be collected while the job runs. Every 60 s appends the filtered lines of the last 75 s of each server pod
# to /dev/shm/gsclog/<job-id>/<role>.txt (role p = pod index 0, d = pod index 1); duplicates are removed on exit.
id=$1; N=cloud-devkit-jobs; D=/dev/shm/gsclog/$id; mkdir -p $D
export PATH="$HOME/bin:$PATH" KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_ROOT_DIR=$HOME/cloud-devkit CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
PAT='Prefill batch|Decode batch|ecompute|Auto profiling|Traceback|Error:|Allocating .* host pool|KV Cache is allocated|max_total_num_tokens=|prefill program built|megakernel prepared'
seen=0
while true; do
  pods=$(kubectl get pods -n $N -o name 2>/dev/null | grep "${id:2:8}" | grep server | sed 's#pod/##')
  for p in $pods; do r=p; case $p in *server-0-1-*) r=d;; esac
    kubectl logs -n $N $p -c sglang-server --since=75s 2>/dev/null | grep -a -E "$PAT" | grep -a -v '^+' >> $D/$r.txt
  done
  [ -n "$pods" ] && seen=1
  st=$(cdkx job list -n 30 -o json 2>/dev/null | python3 -c 'import json,sys
for j in json.load(sys.stdin):
    if j["id"]==sys.argv[1]: print(j.get("job_status"))' $id)
  case "$st" in Succeeded|Failed|Deleted) break;; esac
  [ $seen = 1 ] && [ -z "$pods" ] && [ "$st" != Pending ] && [ "$st" != InQueue ] && [ "$st" != Running ] && break
  /bin/sleep 60
done
for f in $D/*.txt; do sort -u $f -o $f; done; date -u; echo "$id $st"; wc -l $D/*.txt
