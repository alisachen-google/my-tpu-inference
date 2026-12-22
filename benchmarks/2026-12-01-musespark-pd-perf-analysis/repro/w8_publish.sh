#!/usr/bin/env bash
# w8_publish.sh <job-id>...: bench pods on bodaborg-tpu7x-cdk (like gsc) cannot read the cdk database secret, so
# result-updater fails in the job. Replays, from this VM, the payload(s) the job's archived bench log shows, in the
# same form the job used (plain call replaces the result, -a appends). Same method as skills/cdk-gsc/gsc_publish.sh.
set -uo pipefail; RU=$HOME/bin/result-updater; mkdir -p /dev/shm/tools
[ -x $RU ] || { gsutil -q cp gs://cloud-devkit/tools/result-updater $RU; chmod +x $RU; }
for id in "$@"; do
  timeout 300 gsutil cat "gs://cloud-devkit/jobs/$id/logs/*bench-0/*/bench.log.gz" | zcat | grep -a "^+ result-updater \(-a \)\?'" > /dev/shm/tools/$id.calls
  n=$(wc -l < /dev/shm/tools/$id.calls); echo "$id: $n payload(s)"
  while IFS= read -r l; do
    a=""; case "$l" in "+ result-updater -a '"*) a="-a";; esac
    p=$(printf '%s' "$l" | sed -E "s/^\+ result-updater (-a )?'(.*)'$/\2/")
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); m=d["metrics"]; print("  exit", d["exit_code"], d["bench"], m.get("token_throughput_per_chip"), m.get("p90_interactivity_tok_s"))' "$p" || { echo "  payload does not parse: skipped"; continue; }
    CDK_JOB_ID=$id $RU $a "$p" 2>&1 | tail -1 | sed 's/^/  /'
  done < /dev/shm/tools/$id.calls
done
