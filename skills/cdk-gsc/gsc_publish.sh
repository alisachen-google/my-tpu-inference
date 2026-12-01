#!/usr/bin/env bash
# gsc_publish.sh <job-id>: bench pods on gsc cannot reach the cdk database (result-updater gets PermissionDenied on the
# Mongo secret). Replays, from this VM, the result-updater payloads the job's archived bench log shows.
set -euo pipefail
id=$1; RU=$HOME/bin/result-updater
[ -x $RU ] || { gsutil -q cp gs://cloud-devkit/tools/result-updater $RU; chmod +x $RU; }
gsutil cat "gs://cloud-devkit/jobs/$id/logs/*bench-0/*/bench.log.gz" | zcat | grep -a "^+ result-updater -a '" | sed -E "s/^\+ result-updater -a '(.*)'$/\1/" > /dev/shm/tools/$id.payloads
n=$(wc -l < /dev/shm/tools/$id.payloads); echo "$n payload(s)"
while IFS= read -r p; do
  python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("exit", d["exit_code"], d["bench"], d["metrics"].get("token_throughput_per_chip"), d["metrics"].get("p90_interactivity_tok_s"))' "$p"
  CDK_JOB_ID=$id $RU -a "$p" 2>&1 | tail -1
done < /dev/shm/tools/$id.payloads
