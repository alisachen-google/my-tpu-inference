#!/bin/bash
# warmup_guard.sh <ids file>: for gsc runs submitted shortly before 00:00 UTC so that their warm-up starts after it.
# Waits until 00:01 UTC, then deletes (own jobs) every run whose .warmup_started marker is dated before midnight:
# its cache was built before 00:00 UTC and is lost at midnight, so the timed hour would start cold.
set -u; export PATH="$HOME/bin:$PATH" KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
F=$1; cd ~/cloud-devkit
while [ "$(date -u +%H)" -ge 12 ]; do /bin/sleep 20; done; /bin/sleep 60
TODAY=$(date -u +%Y-%m-%d)
while read -r J REST; do
  [ -n "$J" ] || continue
  W=$(gsutil ls -l "gs://cloud-devkit/jobs/$J/outputs/**" 2>/dev/null | grep "/\.warmup_started$" | awk '{print $2}' | sort | tail -1)
  if [ -n "$W" ] && [ "${W%%T*}" != "$TODAY" ]; then
    echo "$(date -u +%H:%M) $J: warm-up started $W, before midnight; deleting"; cdkx job delete "$J" 2>&1 | tail -1
  else echo "$(date -u +%H:%M) $J: ok (warm-up ${W:-not started yet})"; fi
done < "$F"
