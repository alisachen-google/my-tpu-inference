#!/bin/bash
# dcpart.sh <name>=<cdk job id> ...: for runs on the default cdk cluster that are still going, fetch the engine
# diag logs written so far (stall/wu/<name>.{decode,prefill}.gz), find the start of the timed phase from the
# client's realtime lines, and print the decode per 2 minutes from there (perreq/decmin.py).
export KUBECONFIG="$HOME/.config/cdk/kubeconfig"
U=/mnt/disks/scratch/alisachen/ubench-muse; W=$U/stall/wu; mkdir -p $W
for nv in "$@"; do n=${nv%%=*}; j=${nv#*=}
  p=$(kubectl -n cloud-devkit-jobs get pods -o name 2>/dev/null | grep "$j-bench")
  start=$(kubectl -n cloud-devkit-jobs logs $p -c bench --since=80m --timestamps 2>/dev/null | python3 -c '
import re, sys, datetime
for line in sys.stdin:
    m = re.search(r"\[realtime (\d+):(\d+) profiling\]", line)
    if m:
        ts = datetime.datetime.strptime(line[:19], "%Y-%m-%dT%H:%M:%S")
        print((ts - datetime.timedelta(seconds=int(m.group(1)) * 60 + int(m.group(2)))).strftime("%H:%M:%S")); break')
  [ -z "$start" ] && { echo "== $n: timed phase not started"; continue; }
  files=$(timeout 200 gsutil ls "gs://cloud-devkit/jobs/$j/outputs/**" 2>/dev/null | grep 'diag-')
  for r in prefill decode; do f=$(echo "$files" | grep "diag-$r.txt.gz" | tail -1); [ -n "$f" ] && timeout 300 gsutil -q cp "$f" $W/$n.$r.gz; done
  echo "== $n ($j) timed phase from $start UTC"; echo "$start" > $W/$n.start
  python3 $U/perreq/decmin.py $W/$n.decode.gz $start 2 2>&1 | tail -30
done
