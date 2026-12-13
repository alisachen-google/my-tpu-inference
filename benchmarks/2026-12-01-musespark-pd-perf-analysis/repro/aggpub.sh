#!/bin/bash
# aggpub.sh <job id> ...: publish the result of an aggregated run (recipe muse-agg-agentx) on gsc into its job record.
# The bench pod cannot reach the cdk database from gsc; its log carries the payload on a "Publishing: " line, which
# is replayed here with result-updater from this VM. Own jobs only.
set -u; export PATH="$HOME/bin:$PATH"
RU=$HOME/bin/result-updater; [ -x $RU ] || { gsutil -q cp gs://cloud-devkit/tools/result-updater $RU; chmod +x $RU; }
for id in "$@"; do
  # A job can have several pod logs (a pod replaced before serving leaves a short one): read them all, oldest first.
  fs=$(gsutil ls -l "gs://cloud-devkit/jobs/$id/logs/**" 2>/dev/null | grep "agentx.log.gz" | sort -k2 | awk '{print $3}')
  [ -n "$fs" ] || { echo "$id: no archived log"; continue; }
  p=$(for f in $fs; do gsutil cat "$f" | zcat; done | grep -a "^Publishing: " | tail -1 | sed 's/^Publishing: //')
  [ -n "$p" ] || { echo "$id: no payload in the log"; continue; }
  python3 -c 'import json,sys; d=json.loads(sys.argv[1]); m=d.get("metrics",{}); print(sys.argv[2], "exit", d.get("exit_code"), d.get("bench"), m.get("token_throughput_per_chip"), m.get("p90_interactivity_tok_s"))' "$p" "$id" || { echo "$id: payload is not JSON"; continue; }
  CDK_JOB_ID=$id $RU "$p" 2>&1 | tail -1 | cut -c1-120
done
