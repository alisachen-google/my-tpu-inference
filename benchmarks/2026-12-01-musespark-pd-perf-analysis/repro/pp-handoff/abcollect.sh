#!/bin/bash
# abcollect.sh <name> <lanes> <cap> [transfer limit]: collect a nap 1P:1D run from the bucket (result, per-request
# export, engine logs) and print every table used to judge a run: result line, equal-minute figures, interactivity,
# completion gaps, first-token waits by kind, decode states and transfer slots by kind.
set -u; n=$1; L=$2; cap=$3; lim=${4:-12}
U=/mnt/disks/scratch/alisachen/ubench-muse; P=$U/perreq; S=$U/stall; B=gs://ubench-logs/alisachen-tpu7x/muse-pd/$n/outputs
cd $U && timeout 300 bash ubres.sh $n 8 2>&1 | tail -2
timeout 300 gsutil -q cp "$B/$n-bench-*/bench/conc_$L/aiperf_artifacts/profile_export.jsonl" $P/$n.jsonl || { echo "no export yet"; exit 1; }
for r in prefill decode; do timeout 600 gsutil -q cp "$B/*/sglang-server/diag-$r.txt.gz" $S/$n.$r.gz; done
cd $P
read a b mins <<< $(python3 - $n.jsonl <<'PY'
import json, sys, datetime
s = e = None
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except ValueError: continue
    m = r["metadata"]
    if m.get("benchmark_phase") != "profiling": continue
    s = m["request_start_ns"] if s is None else min(s, m["request_start_ns"]); e = m["request_end_ns"] if e is None else max(e, m["request_end_ns"])
f = lambda ns: datetime.datetime.utcfromtimestamp(ns / 1e9).strftime("%H:%M:%S")
print(f(s), f(e), "%.1f" % ((e - s) / 6e10))
PY
)
echo "timed window $a to $b UTC ($mins min)"
python3 window.py 8:$n.jsonl --at 30,35,40,40.5,45 | tail -1
python3 intv.py $n.jsonl; python3 intv.py $n.jsonl 40.5
python3 lanes.py $L:$n.jsonl | tail -1
python3 stalls.py $n.jsonl | tail -1
python3 shortwait.py $L:$n.jsonl | tail -2
python3 decstate.py $S/$n.decode.gz $a $b $cap $L
python3 slotkinds.py $S/$n.decode.gz $a $b $cap $lim
