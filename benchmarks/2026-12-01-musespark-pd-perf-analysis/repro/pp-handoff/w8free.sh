#!/bin/bash
# w8free.sh: us-west8 cdk cluster: free 4-chip single-host nodes (what a 2x2x1 Muse run uses) and my active jobs there. Read-only.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" CDK_CLUSTER=cloud-tpu-shared-capacity-cdk
cdkx usage -o json | python3 -c '
import json,sys
n=sum(1 for x in json.load(sys.stdin) if (x.get("tpu") or {}) and "2x2x1" in str(x.get("topology")) and int(x["tpu"].get("requests") or 0)==0)
print("free 4-chip nodes:",n,"=",4*n,"chips")'
echo "my active jobs (all cdk clusters):"
cdkx job list -n 60 -o json | python3 -c '
import json,sys
for j in json.load(sys.stdin):
    if j.get("job_status") not in ("Deleted","Succeeded","Failed"): print(" ",j["id"],j.get("job_status"),j.get("state"))'
