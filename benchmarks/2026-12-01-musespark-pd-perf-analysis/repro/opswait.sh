#!/usr/bin/env bash
# opswait.sh <job-id>: waits for an RPA microbenchmark job, prints a per-context table (median over ranks), deletes the job.
id=$1; export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
N=cloud-devkit-jobs; L=/dev/shm/gsclog/$id; mkdir -p $L
for i in $(seq 1 150); do p=$(kubectl get pods -n $N -o name 2>/dev/null | grep ${id:2:8} | sed 's#pod/##' | head -1); [ -n "$p" ] && kubectl logs -n $N $p -c bench --tail=400 2>/dev/null | grep -a -v "^I12\|^W12" > $L/tail.tmp && [ -s $L/tail.tmp ] && mv $L/tail.tmp $L/tail.txt
  st=$(cdkx job list -n 20 -o json 2>/dev/null | python3 -c 'import json,sys
for j in json.load(sys.stdin):
    if j["id"]==sys.argv[1]: print(j.get("job_status"))' $id); case "$st" in Succeeded|Failed) break;; esac; /bin/sleep 30; done
date -u; echo "$id $st"; gsutil cat "gs://cloud-devkit/jobs/$id/outputs/**/rpa_bench.txt" 2>/dev/null > $L/rpa_bench.txt; [ -s $L/rpa_bench.txt ] || grep -a "RPA_BENCH\|Error\|Traceback" $L/tail.txt > $L/rpa_bench.txt
python3 - $L/rpa_bench.txt <<'PY'
import sys,re,collections,statistics
# ranks can interleave on one line, so fields are picked by pattern, not by parsing whole JSON lines
s=open(sys.argv[1], errors="ignore").read(); by=collections.defaultdict(list); k=set()
for m in re.finditer(r'"ctx": (\d+), "rows": (\d+), "kernels": \[([^\]]*)\], "ms_median": ([\d.]+)', s):
    by[(int(m[2]), int(m[1]))].append(float(m[4])); k.add(m[3])
for l in s.splitlines():
    if ("RPA_BENCH_FAIL" in l or "Error" in l or "RPA_BENCH_NOTE" in l) and "RPA_BENCH {" not in l: print(l.strip()[:400])
print("blocks", re.findall(r'"blocks": "([^"]*)"', s)[:1], "swa", re.findall(r'"swa_blocks": "([^"]*)"', s)[:1], "kernels", sorted(k))
for c in sorted(by):
    v=by[c]; print(f"rows {c[0]:6d} ctx {c[1]:7d}: ranks {len(v)} median {statistics.median(v):8.2f} ms  min {min(v):8.2f}  max {max(v):8.2f}")
PY
cdkx job delete $id 2>&1 | tail -1
