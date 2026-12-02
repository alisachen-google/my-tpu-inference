#!/usr/bin/env bash
# gmmwait.sh <job-id>: waits for a gmm microbenchmark job, prints a table (median over ranks), deletes the job.
id=$1; export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
N=cloud-devkit-jobs; L=/dev/shm/gsclog/$id; mkdir -p $L
for i in $(seq 1 150); do p=$(kubectl get pods -n $N -o name 2>/dev/null | grep ${id:2:8} | sed 's#pod/##' | head -1); [ -n "$p" ] && kubectl logs -n $N $p -c bench --tail=600 2>/dev/null | grep -a -v "^I12\|^W12" > $L/tail.tmp && [ -s $L/tail.tmp ] && mv $L/tail.tmp $L/tail.txt
  st=$(cdkx job list -n 30 -o json 2>/dev/null | python3 -c 'import json,sys
for j in json.load(sys.stdin):
    if j["id"]==sys.argv[1]: print(j.get("job_status"))' $id); case "$st" in Succeeded|Failed) break;; esac; /bin/sleep 30; done
date -u; echo "$id $st"; gsutil cat "gs://cloud-devkit/jobs/$id/outputs/**/gmm_bench.txt" 2>/dev/null > $L/gmm_bench.txt; [ -s $L/gmm_bench.txt ] || grep -a "GMM_BENCH\|Error\|Traceback" $L/tail.txt > $L/gmm_bench.txt
python3 - $L/gmm_bench.txt <<'PY'
import sys,re,collections,statistics
# ranks can interleave on one line, so fields are picked by pattern, not by parsing whole JSON lines
s=open(sys.argv[1], errors="ignore").read(); by=collections.defaultdict(list); names=collections.defaultdict(set)
for m in re.finditer(r'"ms_median": ([\d.]+), "ms_min": [\d.]+, "ms_p90": [\d.]+, "rank": \d+, "tokens": (\d+), "routing": "([^"]*)", "call": "(\w+)", "kernels": \[([^\]]*)\], "rows_max": (\d+)', s):
    key=(int(m[2]),m[3],m[4]); by[key].append(float(m[1])); names[m[4]].add(m[5]); by[key+("max",)]=m[6]
for l in s.splitlines():
    if ("GMM_BENCH_FAIL" in l or "Error" in l or "GMM_BENCH_SETUP" in l) and "GMM_BENCH {" not in l: print(l.strip()[:500])
for c in sorted(names): print("kernel", c, sorted(names[c]))
for k in sorted(x for x in by if len(x)==3):
    v=by[k]; print(f"tokens {k[0]:5d} {k[1]:8s} {k[2]}: ranks {len(v)} median {statistics.median(v):7.3f} ms  min {min(v):7.3f}  max {max(v):7.3f}  rows_max {by[k+('max',)]}")
PY
cdkx job delete $id 2>&1 | tail -1
