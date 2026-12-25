#!/bin/bash
# dccollect.sh <name> <cdk job id> <lanes> <cap> [transfer limit [long transfer limit]]: abcollect.sh for a run on
# the default cdk cluster (dc_run.sh): result, per-request export and engine logs come from the job's output
# folder gs://cloud-devkit/jobs/<id>/outputs. Prints the same tables.
# CH=<chips counted> for runs with more than two engines (default 8; 1P:2D is 12, 2P:3D is 20: the filler pod is not counted).
set -u; n=$1; id=$2; L=$3; cap=$4; lim=${5:-12}; long=${6:-$lim}
U=/mnt/disks/scratch/alisachen/ubench-muse; P=$U/perreq; S=$U/stall; B=gs://cloud-devkit/jobs/$id/outputs
# Oldest first, so that every "tail -1" below takes the newest attempt of a job that was restarted.
files=$(timeout 300 gsutil ls -l "$B/**" 2>/dev/null | grep -v '^TOTAL' | sort -k2,2 | awk 'NF>=3{print $3}')
res=$(echo "$files" | grep 'muse_spark_tpu_v7x_sglang_pd_ix_conc_.*json' | tail -1)
if [ -n "$res" ]; then gsutil cat $res | python3 -c "
import json,sys
c=json.load(sys.stdin); r=c['request_metrics']; l=r['latency']; ch=${CH:-8}
print('RESULT $n $id','ok=%d'%c['num_requests_successful'],'dur=%.0f'%r['throughput']['duration_seconds'],'tok/s/chip=%.0f'%(r['throughput']['total']['tokens_per_second']/ch),'rps=%.3f'%(c['num_requests_successful']/r['throughput']['duration_seconds']))"; else echo "$n $id: no result file yet"; fi
exp=$(echo "$files" | grep "conc_$L/aiperf_artifacts/profile_export.jsonl" | tail -1)
[ -z "$exp" ] && { echo "no export yet"; echo "$files" | head -20; exit 1; }
timeout 600 gsutil -q cp "$exp" $P/$n.jsonl
# The newest file of each role: a job re-queued after a spot preemption keeps the lost attempt's logs under the
# old pod names, and the last by name can be the lost attempt's (2026-12-20: a prefill log that ended before the run).
for r in prefill decode; do f=$(timeout 300 gsutil ls -l "$B/**/diag-$r.txt.gz" 2>/dev/null | grep -v '^TOTAL' | sort -k2,2 | tail -1 | awk '{print $3}'); [ -n "$f" ] && timeout 600 gsutil -q cp "$f" $S/$n.$r.gz; done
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
python3 slotkinds.py $S/$n.decode.gz $a $b $cap $lim $long
python3 whowaits.py $n.jsonl $S/$n.decode.gz $a $b $cap | tail -4
python3 decout.py $S/$n.decode.gz $a $b $cap 2>/dev/null | tail -6
