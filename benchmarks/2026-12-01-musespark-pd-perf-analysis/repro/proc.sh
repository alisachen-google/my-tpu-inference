#!/bin/bash
# proc.sh: for every finished job: AgentX result line (P/D or aggregated), or the fast check's score, or the failure's first clue.
export PATH="$HOME/bin:$PATH" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
cd /mnt/disks/scratch/alisachen/tmp/lad; SC=$HOME/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/kvfast_score.py
cdkx job list -n 300 -o json > jl.json
python3 - <<'PY' > fin.txt
import json
for j in sorted(json.load(open("jl.json")), key=lambda j:j.get("create_time","")):
    s=j.get("job_status")
    if s not in("Succeeded","Failed"): continue
    tag=([t.split("run16-")[-1] for t in j.get("tags",[]) if "run16-" in t] or [t for t in j.get("tags",[]) if "muse-agg" in t] or ["?"])[-1]
    cc=([t[5:] for t in j.get("tags",[]) if t.startswith("conc-")] or ["?"])[-1]
    nd=2 if "1p2d" in tag else 1
    print(j["id"],s,tag,cc,j.get("recipe"),nd)
PY
while read J S TAG C RECIPE ND; do
  echo "=== $J $S $TAG c$C"
  LS=$(gsutil ls "gs://cloud-devkit/jobs/$J/outputs/**" 2>/dev/null)
  case "$TAG" in
    kv*) bash kvget.sh $J >/dev/null; sz=21900; n=8; ctl=kv.j-5c959b06-b7fa-4071-a1bb.txt; case "$TAG" in kv256k*) sz=43800; n=6; ctl=kv.j-5aeffecc-305c-4ce0-a6e2.txt;; esac
         python3 $SC $sz $n control=$ctl this=kv.$J.txt | tail -4 | cut -c1-175; cp kv.$J.txt $HOME/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/data/kvfast/ 2>/dev/null;;
    *) if [ "$RECIPE" = muse-agg-agentx-alisachen ]; then cdkx job log $J --no-color < /dev/null 2>/dev/null | grep -a "^conc \|Publishing:" | tail -2 | cut -c1-600
       else R=$(echo "$LS" | grep "muse_spark_tpu_v7x_sglang_pd_ix_conc_.*json" | tail -1); if [ -n "$R" ]; then gsutil cat $R > res.$J.json; cp res.$J.json /mnt/disks/scratch/alisachen/tmp/ab.$J.res.json; python3 - $J $(( 4 + 4*ND )) <<'PY'
import json,sys
J,ch=sys.argv[1],int(sys.argv[2]); c=json.load(open("res.%s.json"%J)); r=c["request_metrics"]; l=r["latency"]
print("RESULT chips=%d ok=%d dur=%.0f tok/s/chip=%.0f rps=%.3f intvty p90/p50=%.1f/%.1f ttft mean/p50/p90=%.1f/%.1f/%.1f in/out=%.0f/%.0f errors=%s"%(ch,c["num_requests_successful"],r["throughput"]["duration_seconds"],r["throughput"]["total"]["tokens_per_second"]/ch,c["num_requests_successful"]/r["throughput"]["duration_seconds"],l["intvty"]["p90"],l["intvty"]["p50"],l["ttft"]["mean"],l["ttft"]["p50"],l["ttft"]["p90"],r["tokens"]["input"]["mean"],r["tokens"]["output_actual"]["mean"],c["request_accounting"].get("records_error_dropped")))
PY
       fi; fi;;
  esac
  if [ "$S" = Failed ]; then
    B=$(echo "$LS" | grep "benchmark.log" | tail -1); [ -n "$B" ] && gsutil cat $B 2>/dev/null | grep -a "progress\|Phase .* complete\|Reason\|aiohttp request" | tail -3 | cut -c1-200
    for D in $(echo "$LS" | grep "diag-.*gz"); do gsutil cat $D 2>/dev/null | zcat 2>/dev/null | grep -a "Scheduler hit\|halted unexpectedly\|START_SESSION\|Error: \|NameError\|ValueError\|NotImplementedError\|AssertionError" | grep -av "OpenAI" | tail -2 | cut -c1-260; done
    cdkx job desc $J --no-color 2>/dev/null | grep -a "preemption detected\|EvictionBy\|BackoffLimit" | tail -2 | cut -c1-160
    for f in tb/tb.$J*; do [ -s "$f" ] && { echo "live traceback $f:"; grep -a "Error\|assert\|raise \|File \"/workspace" $f | tail -6 | cut -c1-240; }; done
  fi
done < fin.txt
python3 -c "
import json,collections
c=collections.Counter(j.get('job_status') for j in json.load(open('jl.json')) if j.get('job_status')!='Deleted'); print(dict(c))"
