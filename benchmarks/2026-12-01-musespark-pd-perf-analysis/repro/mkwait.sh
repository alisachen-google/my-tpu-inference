#!/usr/bin/env bash
# mkwait.sh <job-id>: waits for a microbenchmark job and prints its MK_BENCH lines as a table.
id=$1; export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
N=cloud-devkit-jobs; L=/dev/shm/gsclog/$id; mkdir -p $L
for i in $(seq 1 120); do p=$(kubectl get pods -n $N -o name 2>/dev/null | grep ${id:2:8} | sed 's#pod/##' | head -1); [ -n "$p" ] && kubectl logs -n $N $p -c bench --tail=600 2>/dev/null | grep -a -v "^I1201\|^W1201" > $L/tail.tmp && [ -s $L/tail.tmp ] && mv $L/tail.tmp $L/tail.txt
  st=$(cdkx job list -n 20 -o json 2>/dev/null | python3 -c 'import json,sys
for j in json.load(sys.stdin):
    if j["id"]==sys.argv[1]: print(j.get("job_status"))' $id); case "$st" in Succeeded|Failed) break;; esac; /bin/sleep 30; done
date -u; echo "$id $st"; gsutil cat "gs://cloud-devkit/jobs/$id/outputs/**/mk_bench.txt" 2>/dev/null > $L/mk_bench.txt; [ -s $L/mk_bench.txt ] || grep -a "MK_BENCH" $L/tail.txt > $L/mk_bench.txt
python3 - $L/mk_bench.txt <<'PY'
import json,sys
import re
base=None
for l in open(sys.argv[1], errors="ignore"):
    m=re.search(r"MK_BENCH (\{.*?\}\})", l)
    if m:
        d=json.loads(m[1]); c=d["cfg"]
        if base is None: base=c
        diff={k:v for k,v in c.items() if base.get(k)!=v}
        print(f"{d['case']:28s} rows={d['rows']:4d} layers={d['layers']:2d} step={d['step_ms_median']:8.3f} ms (min {d['step_ms_min']:.3f})  cfg-diff={diff if c is not base else 'BASE '+str(c)}")
    elif "MK_BENCH_FAIL" in l or "Error" in l or "Traceback" in l: print(l.strip()[:300])
PY
