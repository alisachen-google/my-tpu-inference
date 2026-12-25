#!/bin/bash
# kvcollect.sh <name> [pairs=21900] [prompts=24]: collect a forced-recall check from nap. The bench KVVAL lines are
# scored; the engines' offload lines are the UNION of the live capture (livecap.sh, stall/<name>.{p,d}.live.txt) and
# of the bucket's diag files, which end at the last upload before the pods went: neither is ever truncated here.
set -u; n=$1; pairs=${2:-21900}; np=${3:-24}
U=/mnt/disks/scratch/alisachen/ubench-muse; S=$U/stall; cd $U
K="--kubeconfig $HOME/.config/cdk/kubeconfig-nap -n ubench-regression-tests"
pod=$(kubectl $K get pods --no-headers 2>/dev/null | awk -v n="$n-bench-" 'index($1,n)==1 {print $1}' | head -1)
[ -n "$pod" ] && kubectl $K logs $pod -c bench 2>/dev/null | grep -a KVVAL > $S/$n.bench.log.new && [ -s $S/$n.bench.log.new ] && mv $S/$n.bench.log.new $S/$n.bench.log
python3 ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/kvfast_score.py $pairs $np $n=$S/$n.bench.log 2>&1 | grep -a 'round\|^| ' | cut -c1-190
L=$(gsutil ls -l "gs://ubench-logs/alisachen-tpu7x/muse-pd/$n/outputs/**" 2>/dev/null)
for r in prefill decode; do f=$(echo "$L" | grep "diag-$r.txt.gz" | awk '{print $3}' | tail -1); [ -n "$f" ] && gsutil -q cp "$f" $S/$n.$r.gz; done
touch $S/$n.p.live.txt $S/$n.d.live.txt
zcat $S/$n.prefill.gz 2>/dev/null | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception\|Prefill batch' | grep -a 'PP0 ' | sort -u - $S/$n.p.live.txt -o $S/$n.p.live.txt
zcat $S/$n.decode.gz 2>/dev/null | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception' | grep -a 'TP0 ' | sort -u - $S/$n.d.live.txt -o $S/$n.d.live.txt
a=$(grep -a 'dram-offload-trace' $S/$n.p.live.txt | grep -o '[0-9][0-9]:[0-9][0-9]:[0-9][0-9]' | sort | head -1); b=$(grep -o ' [0-9][0-9]:[0-9][0-9]:[0-9][0-9] ' $S/$n.p.live.txt | sort | tail -1 | tr -d ' ')
echo "engine lines: prefill $(wc -l < $S/$n.p.live.txt) (to $b), decode $(wc -l < $S/$n.d.live.txt); bucket logs end $(zcat $S/$n.prefill.gz 2>/dev/null | grep -a 'PP0 ' | tail -1 | cut -c13-20)"
python3 perreq/offaudit.py $n $a $b 2>&1 | grep -v 'e\.g\.' | grep -a 'proposed\|Host evictions\|stored copy\|never pushed\|evicted from the store  \|what the store answered\|pulls completed\|Admissions in\|decision=' | cut -c1-200
grep -a 'dram-offload\] stage' $S/$n.p.live.txt | tail -1 | sed 's/.*\] stage/prefill counters:/' | cut -c1-420
grep -a 'dram-offload\]' $S/$n.d.live.txt | tail -1 | sed 's/.*dram-offload\]/decode counters:/' | cut -c1-520
for f in prefill decode; do echo "$f (bucket log): tracebacks $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'Traceback'), exceptions $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'hit an exception'), registration_failed $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'registration_failed')"; done
echo "live capture: exceptions prefill $(grep -a -c 'hit an exception' $S/$n.p.live.txt) decode $(grep -a -c 'hit an exception' $S/$n.d.live.txt)"
