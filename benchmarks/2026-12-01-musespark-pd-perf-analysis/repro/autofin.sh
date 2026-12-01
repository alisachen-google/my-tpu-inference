#!/usr/bin/env bash
# autofin.sh <id>...: runs fin.sh on each job as it succeeds (output appended to /dev/shm/gsclog/results.txt);
# exits when a job fails (prints which) or when all are done.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
left="$*"
while [ -n "$left" ]; do
  out=$(cdkx job list -o json 2>/dev/null | python3 -c 'import json,sys
ids=sys.argv[1].split()
for j in json.load(sys.stdin):
    if j["id"] in ids: print(j["id"], j.get("job_status"), j.get("state"))' "$left")
  for id in $left; do
    if echo "$out" | grep -q "^$id Succeeded Complete"; then bash /mnt/disks/scratch/alisachen/tmp/fin.sh $id >> /dev/shm/gsclog/results.txt 2>&1; echo "DONE $id $(date -u +%H:%M)"; left=$(echo $left | tr ' ' '\n' | grep -v $id | tr '\n' ' ')
    elif echo "$out" | grep -q "^$id Failed Complete"; then echo "FAILED $id $(date -u +%H:%M)"; echo "left: $left"; exit 1; fi
  done
  [ -n "$(echo $left | tr -d ' ')" ] || break
  /bin/sleep 120
done
echo ALL_DONE
