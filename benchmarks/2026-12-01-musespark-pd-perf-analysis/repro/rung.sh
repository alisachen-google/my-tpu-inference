#!/bin/bash
# rung.sh <job id> [chips=8]: result line, then prefill and decode device breakdown over the timed phase.
J=$1; CH=${2:-8}; R=$HOME/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro; W=/mnt/disks/scratch/alisachen/tmp/lad; cd $W
LS=$(gsutil ls -l "gs://cloud-devkit/jobs/$J/outputs/**" 2>/dev/null | grep -v "/$" | sort -k2 | awk '{print $3}')
RES=$(echo "$LS" | grep "muse_spark_tpu_v7x_sglang_pd_ix_conc_.*json" | tail -1)
[ -n "$RES" ] && gsutil cat $RES > res.$J.json && python3 - $J $CH <<'PY'
import json,sys
J,ch=sys.argv[1],int(sys.argv[2]); c=json.load(open("res.%s.json"%J)); r=c["request_metrics"]; l=r["latency"]
print("RESULT",J,"ok=%d"%c["num_requests_successful"],"dur=%.0f"%r["throughput"]["duration_seconds"],"tok/s/chip=%.0f"%(r["throughput"]["total"]["tokens_per_second"]/ch),"rps=%.3f"%(c["num_requests_successful"]/r["throughput"]["duration_seconds"]),"intvty p90/p50=%.1f/%.1f"%(l["intvty"]["p90"],l["intvty"]["p50"]),"ttft mean/p50/p90=%.1f/%.1f/%.1f"%(l["ttft"]["mean"],l["ttft"]["p50"],l["ttft"]["p90"]),"in/out=%.0f/%.0f"%(r["tokens"]["input"]["mean"],r["tokens"]["output_actual"]["mean"]),"errors=%s"%c["request_accounting"].get("records_error_dropped"))
PY
B=$(echo "$LS" | grep "benchmark.log" | tail -1)
T=$(gsutil cat $B 2>/dev/null | grep -a "Phase warmup (warmup) complete\|Phase profiling (profiling) complete\|Phase profiling.*sending complete" | sed -E 's/^([0-9]{2}):([0-9]{2}):([0-9]{2}).*Phase (warmup|profiling).*/\1 \2 \3 \4/' | awk '{print $1*3600+$2*60+$3, $4}')
T0=$(echo "$T" | awk '$2=="warmup"{print $1+30}' | tail -1); T1=$(echo "$T" | awk '$2=="profiling"{print $1-30}' | tail -1)
[ -z "$T0" ] && { echo "no warm-up end in the bench log"; exit 0; }
[ -z "$T1" ] && T1=$(( $(date -u +%H)*3600 + $(date -u +%M)*60 - 300 ))
echo "window $T0..$T1 ($(( (T1-T0)/60 )) min)"
P=$(echo "$LS" | grep "diag-prefill.txt.gz" | tail -1)
gsutil cat $P 2>/dev/null | zcat 2>/dev/null | python3 $R/pfidle.py $T0 $T1 2>&1 | grep -v "KV FREE\|small programs by name"
gsutil cat $P 2>/dev/null | zcat 2>/dev/null | grep -a "TP0" | grep -a "Recompute diag" | python3 -c "
import sys,re
t0,t1=$T0,$T1; win=unc=n=0
for l in sys.stdin:
    m=re.search(r' (\d\d):(\d\d):(\d\d) TP0.*full_kv_hit=(\d+).*prefix=(\d+) uncached=(\d+)',l)
    if not m: continue
    t=int(m[1])*3600+int(m[2])*60+int(m[3])
    if t0<=t<=t1: win+=max(int(m[4])-int(m[5]),0); unc+=int(m[6]); n+=1
print('RECOMPUTE lines %d: uncached %.1fM, window slice missing at the boundary %.1fM (%.0f%%)'%(n,unc/1e6,win/1e6,100*win/max(unc,1)))"
ND=${3:-1}; for D in $(echo "$LS" | grep "diag-decode.txt.gz" | tail -$ND); do
  echo "-- decode $(echo $D | sed 's#.*server-[0-9]*-[0-9]*-##;s#/.*##')"
  gsutil cat $D 2>/dev/null | zcat 2>/dev/null | python3 $R/dechour.py $T0 $T1 2>&1 | head -14 | grep -v "stage/diag"
done
