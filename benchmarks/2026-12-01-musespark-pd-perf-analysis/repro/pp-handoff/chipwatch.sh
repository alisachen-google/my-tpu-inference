#!/usr/bin/env bash
# chipwatch.sh <stop HHMM>: exit when a 16-chip Muse run can start somewhere: the nap ubench queue has 16 chips of its own
# quota free, or the default cdk cluster has 4 free single-host nodes and 2,560 GB of SSD quota. Read-only.
stop=$1; export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit"
while true; do
  now=$(date -u +%H%M)
  nap=$(bash /mnt/disks/scratch/alisachen/ubench-muse/napfree.sh 2>/dev/null | tail -1)
  nf=${nap%% *}
  dn=$(KUBECONFIG=$HOME/.config/cdk/kubeconfig timeout 90 cdkx usage -o json 2>/dev/null | python3 -c '
import json,sys
f=0
for x in json.load(sys.stdin):
    t=x.get("tpu") or {}
    if t and int(t.get("allocatable") or 0)==4 and int(t.get("requests") or 0)==0: f+=1
print(f)' 2>/dev/null)
  TOK=$(gcloud auth application-default print-access-token 2>/dev/null)
  ssd=$(curl -s -H "Authorization: Bearer $TOK" "https://compute.googleapis.com/compute/v1/projects/cloud-tpu-inference-test/regions/us-central1?fields=quotas" | python3 -c "
import json,sys
print(next((int(q['limit']-q['usage']) for q in json.load(sys.stdin).get('quotas',[]) if q['metric']=='SSD_TOTAL_GB'),0))" 2>/dev/null)
  [ -z "$TOK" ] && { echo "$now ADC token missing"; break; }
  [ "${nf:-0}" -ge 16 ] 2>/dev/null && { echo "$now nap free: $nap"; break; }
  [ "${dn:-0}" -ge 4 ] && [ "${ssd:-0}" -ge 2560 ] && { echo "$now default cluster: free nodes $dn, SSD free $ssd GB"; break; }
  [ "$now" -ge "$stop" ] && [ "$now" -lt 2300 ] && { echo "$now stop time; nap [$nap] default free nodes $dn ssd $ssd"; break; }
  sleep 300
done
