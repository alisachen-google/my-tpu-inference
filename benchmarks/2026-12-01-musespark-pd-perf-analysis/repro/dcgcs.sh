#!/bin/bash
# dcgcs.sh <name>=<cdk job id> ...: follow runs on the default cdk cluster from their GCS folders only (works when
# the user credentials have expired and cdk / kubectl are blocked; gsutil reads with the VM's own account).
# State per job: queued (no pod marker) | boot (a pod started) | warmup | timed | done (export written) |
# ended (steady ended, export not there yet). Every three minutes; prints and exits when any state changes from
# the first reading. STATE_ONLY=1 prints the states once and exits. Gives up after 6 hours.
state() {
  f=$(timeout 120 gsutil ls "gs://cloud-devkit/jobs/$1/logs/_markers/**" "gs://cloud-devkit/jobs/$1/outputs/**" 2>/dev/null)
  if echo "$f" | grep -q 'profile_export.jsonl$'; then echo done
  # Every pod that started has finished and no export exists: the job stopped (failed, lost its nodes, or is a
  # static check that writes no export). Read `cdkx job desc` for which.
  elif [ "$(echo "$f" | grep -c '\.finished$')" -gt 0 ] && [ "$(echo "$f" | grep -c '\.finished$')" -ge "$(echo "$f" | grep -c '\.started$')" ]; then echo "stopped($(echo "$f" | grep -c '\.finished$'))"
  elif echo "$f" | grep -q '/\.steady_ended$'; then echo ended
  elif echo "$f" | grep -q '/\.steady_started$'; then echo timed
  elif echo "$f" | grep -q '/\.warmup_started$'; then echo warmup
  elif echo "$f" | grep -q '\.started$'; then echo "boot($(echo "$f" | grep -c '\.started$'))"
  else echo queued; fi
}
read_all() { s=""; for kv in "$@"; do s="$s ${kv%%=*}=$(state ${kv#*=})"; done; echo "$s"; }
first=$(read_all "$@")
if [ "${STATE_ONLY:-0}" = 1 ]; then echo "$(date -u +%H:%M:%S)$first"; exit 0; fi
for i in $(seq 1 120); do
  sleep 180
  now=$(read_all "$@")
  if [ "$now" != "$first" ]; then echo "$(date -u +%H:%M:%S) was:$first"; echo "$(date -u +%H:%M:%S) now:$now"; exit 0; fi
done
echo "$(date -u +%H:%M:%S) unchanged:$first"
