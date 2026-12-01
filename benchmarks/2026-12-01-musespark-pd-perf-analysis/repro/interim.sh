#!/usr/bin/env bash
# interim.sh <job-id> <minutes>: prints diag.py for the job's measured window once it is <minutes> in (and whenever the job ends).
id=$1; mins=${2:-25}; N=cloud-devkit-jobs; D=~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
for i in $(seq 1 200); do
  b=$(kubectl get pods -n $N -o name 2>/dev/null | grep ${id:2:8} | grep bench | sed 's#pod/##')
  s=$(kubectl logs -n $N $b -c bench --tail=200000 2>/dev/null | grep -a -v '^+' | grep -a "Phase profiling (profiling) started" | tail -1 | cut -c1-8)
  st=$(cdkx job list -n 20 -o json 2>/dev/null | python3 -c 'import json,sys
for j in json.load(sys.stdin):
    if j["id"]==sys.argv[1]: print(j.get("job_status"))' $id)
  if [ -n "$s" ]; then now=$(date -u +%s); t=$(date -u -d "$(date -u +%F) $s" +%s); [ $((now-t)) -ge $((mins*60)) ] && break; fi
  case "$st" in Succeeded|Failed) break;; esac
  /bin/sleep 60
done
date -u; echo "$id status=$st measured window starts ${s:-not yet}"; python3 $D/diag.py /dev/shm/gsclog/$id/p.txt ${s:-00:00:00} 99:99:99
