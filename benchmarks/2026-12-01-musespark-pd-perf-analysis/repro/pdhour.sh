#!/bin/bash
# pdhour.sh <ubench run> [parallel=3]: per-engine timed-phase summary of a P/D run on the nap queue, read from the
# results bucket only: device busy on 0x0x0_TC0, program families, prefill batch lines, decode batch lines
# (repro/enghour.py). The window is the bench's steady phase (.steady_started to .steady_ended markers, UTC).
# Output: /mnt/disks/scratch/alisachen/tmp/lad/pdan/<run>.<pod index>.<role>.txt, then one line per engine.
set -u; N=$1; PAR=${2:-3}; B="gs://ubench-logs/alisachen-tpu7x/muse-pd/$N/outputs"
R=~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro; O=/mnt/disks/scratch/alisachen/tmp/lad/pdan; mkdir -p $O
L=$(gsutil ls -l "$B/**" 2>/dev/null)
ts(){ echo "$L" | grep "/\.$1\$" | awk '{print $2}' | sort | tail -1; }
S=$(ts steady_started); E=$(ts steady_ended)
[ -n "$S" ] && [ -n "$E" ] || { echo "$N: steady markers not found"; exit 1; }
sod(){ python3 -c "import sys,datetime; t=datetime.datetime.strptime(sys.argv[1],'%Y-%m-%dT%H:%M:%SZ'); print(t.hour*3600+t.minute*60+t.second)" "$1"; }
T0=$(( $(sod $S) + 30 )); T1=$(( $(sod $E) - 15 ))
echo "$N steady $S .. $E -> window $T0..$T1 s of day"
i=0
for f in $(echo "$L" | awk '{print $3}' | grep "diag-.*\.txt\.gz$" | sort); do
  role=$(basename $f | sed 's/diag-\(.*\)\.txt\.gz/\1/'); pod=$(echo $f | sed 's#.*/outputs/\([^/]*\)/.*#\1#')
  ( gsutil cat "$f" | zcat 2>/dev/null | python3 $R/enghour.py $T0 $T1 > "$O/$N.$i.$role.txt" 2>&1; echo "$pod" >> "$O/$N.$i.$role.txt" ) &
  i=$((i+1)); [ $((i % PAR)) = 0 ] && wait
done; wait
for f in $(ls $O/$N.*.txt | sort -t. -k2 -n); do echo "== $(basename $f .txt)"; grep -a "DEVICE busy\|^PREFILL\|^DECODE\|Traceback\|Error" $f | cut -c1-330; done
