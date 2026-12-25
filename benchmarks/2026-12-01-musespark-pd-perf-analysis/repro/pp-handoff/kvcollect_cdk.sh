#!/bin/bash
# kvcollect_cdk.sh <name> <cdk job id> [pairs=21900] [prompts=24]: kvcollect.sh for a forced-recall check run as a cdk job
# (us-west8 or the default cluster). Set KUBECONFIG/CDK_CLUSTER for the job's cluster before calling: the KVVAL lines are read
# with `cdkx job log` of the bench container while the pod exists, else from the archived bench log under the job's outputs.
set -u; n=$1; id=$2; pairs=${3:-21900}; np=${4:-24}
U=/mnt/disks/scratch/alisachen/ubench-muse; S=$U/stall; B=gs://cloud-devkit/jobs/$id; cd $U
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="${CDK_ROOT_DIR:-$HOME/cloud-devkit}"
pc=$(cdkx job log $id --no-color < /dev/null 2>&1 | grep -a -- '-p .*bench' | head -1)
[ -n "$pc" ] && cdkx job log $id $pc --no-color < /dev/null 2>/dev/null | grep -a KVVAL > $S/$n.bench.log.new
if [ ! -s $S/$n.bench.log.new ]; then
  for f in $(timeout 300 gsutil ls "$B/**" 2>/dev/null | grep -i 'bench.*\.log\|bench.*\.gz\|aiperf.*log'); do case $f in *.gz) gsutil cat $f | zcat;; *) gsutil cat $f;; esac 2>/dev/null | grep -a KVVAL >> $S/$n.bench.log.new; done
fi
[ -s $S/$n.bench.log.new ] && mv $S/$n.bench.log.new $S/$n.bench.log
echo "KVVAL lines: $(wc -l < $S/$n.bench.log 2>/dev/null)"
python3 ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/kvfast_score.py $pairs $np $n=$S/$n.bench.log 2>&1 | grep -a 'round\|^| ' | cut -c1-190
for r in prefill decode; do f=$(timeout 300 gsutil ls -l "$B/outputs/**/diag-$r.txt.gz" 2>/dev/null | grep -v '^TOTAL' | sort -k2,2 | tail -1 | awk '{print $3}'); [ -n "$f" ] && timeout 900 gsutil -q cp "$f" $S/$n.$r.gz; done
touch $S/$n.p.live.txt $S/$n.d.live.txt
zcat $S/$n.prefill.gz 2>/dev/null | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception\|Prefill batch' | grep -a 'PP0 ' | sort -u - $S/$n.p.live.txt -o $S/$n.p.live.txt
zcat $S/$n.decode.gz 2>/dev/null | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception' | grep -a 'TP0 ' | sort -u - $S/$n.d.live.txt -o $S/$n.d.live.txt
a=$(grep -a 'dram-offload-trace' $S/$n.p.live.txt | grep -o '[0-9][0-9]:[0-9][0-9]:[0-9][0-9]' | sort | head -1); b=$(grep -o ' [0-9][0-9]:[0-9][0-9]:[0-9][0-9] ' $S/$n.p.live.txt | sort | tail -1 | tr -d ' ')
echo "engine lines: prefill $(wc -l < $S/$n.p.live.txt) (to $b), decode $(wc -l < $S/$n.d.live.txt)"
python3 perreq/offaudit.py $n $a $b 2>&1 | grep -v 'e\.g\.' | grep -a 'proposed\|Host evictions\|stored copy\|never pushed\|evicted from the store  \|what the store answered\|pulls completed\|Admissions in\|decision=' | cut -c1-200
grep -a 'dram-offload\] stage' $S/$n.p.live.txt | tail -1 | sed 's/.*\] stage/prefill counters:/' | cut -c1-420
grep -a 'dram-offload\]' $S/$n.d.live.txt | tail -1 | sed 's/.*dram-offload\]/decode counters:/' | cut -c1-520
for f in prefill decode; do echo "$f log: tracebacks $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'Traceback'), exceptions $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'hit an exception'), registration_failed $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'registration_failed'), tree assertions $(zcat $S/$n.$f.gz 2>/dev/null | grep -a -c 'has write .* in flight\|still reads its device slots\|diverged across PP/TP ranks\|lock receipt anchored')"; done
zcat $S/$n.prefill.gz 2>/dev/null | grep -a 'HiCache copy-ahead over' | grep -a 'PP0 ' | tail -2 | cut -c1-420
