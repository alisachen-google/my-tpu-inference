#!/usr/bin/env bash
# waitend.sh <id>...: exits when any listed job is Succeeded/Failed.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
while true; do out=$(cdkx job list -o json 2>/dev/null | python3 -c 'import json,sys
ids=sys.argv[1:]
for j in json.load(sys.stdin):
    if j["id"] in ids: print(j["id"], j.get("job_status"), j.get("state"))' "$@")
 if echo "$out" | grep -qE " (Succeeded|Failed) Complete"; then date -u; echo "$out"; exit 0; fi; /bin/sleep 120; done
