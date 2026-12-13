#!/bin/bash
# midnight_guard.sh <cutoff HHMM> <job id> ...: for own gsc jobs submitted late in the UTC day. Deletes a job whose
# timed hour cannot end before 00:00 UTC: no .steady_started marker by the cutoff, or a marker newer than the cutoff
# (a restart). A timed phase that crosses 00:00 UTC loses every cached prefix, so such a run is worthless.
set -u; export PATH="$HOME/bin:$PATH" KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
CUT=$1; shift; cd ~/cloud-devkit
latest() { gsutil ls -l "gs://cloud-devkit/jobs/$1/outputs/**" 2>/dev/null | grep "/\.steady_started$" | awk '{print $2}' | sort | tail -1; }
while [ "$(date -u +%H)" -ge 12 ] && [ "$(date -u +%H%M)" -lt "$CUT" ]; do /bin/sleep 30; done
alive="$*"
while [ "$(date -u +%H)" -ge 12 ] && [ -n "$alive" ]; do
  keep=""
  for J in $alive; do
    S=$(latest "$J")
    if [ -z "$S" ] || [ "$(date -u -d "$S" +%H%M)" -gt "$CUT" ]; then
      echo "$(date -u +%H:%M) $J: timed hour ${S:-not started} cannot end before 00:00 UTC; deleting"; cdkx job delete "$J" 2>&1 | tail -1
    else keep="$keep $J"; fi
  done
  alive=$keep; /bin/sleep 120
done
echo "$(date -u +%H:%M) guard done; kept: ${alive:-none}"
