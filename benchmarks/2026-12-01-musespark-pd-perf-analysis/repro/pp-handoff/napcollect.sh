#!/bin/bash
# napcollect.sh <name> [cap=16] [chips=8]: collect a nap AgentX screen from the results bucket: result line, engine
# logs to stall/<name>.{prefill,decode}.gz, offload trace lines, then the offload audit and the engine summaries over
# the timed phase. The engine logs are the last upload before the pods ended (up to about three minutes short).
# Every decode engine's log is fetched: the last one listed is stall/<name>.decode.gz (what the decode summaries
# read), the others stall/<name>.decode2.gz, decode3.gz, ...; the offload audit reads the trace lines of all of them
# (stall/<name>.d.live.txt, d2.live.txt, ...), since a push or an offer is in the log of the decode it went to.
# PT: rank zero of the prefill, a pipeline's stage zero (PP0) or a tensor-parallel SP+EP engine's (TP0 EP0).
set -u; n=$1; cap=${2:-16}; ch=${3:-8}; PT='PP0 \|TP0 EP0 '
U=/mnt/disks/scratch/alisachen/ubench-muse; S=$U/stall; B=gs://ubench-logs/alisachen-tpu7x/muse-pd/$n/outputs
cd $U
L=$(gsutil ls -l "$B/**" 2>/dev/null | grep -v ^TOTAL | sort -k2,2)
bash ubres.sh $n $ch 2>&1 | head -2 | cut -c1-320
f=$(echo "$L" | grep "diag-prefill.txt.gz" | awk '{print $3}' | tail -1); [ -n "$f" ] && timeout 900 gsutil -q cp "$f" $S/$n.prefill.gz
i=0; for f in $(echo "$L" | grep "diag-decode.txt.gz" | awk '{print $3}' | tail -${ND:-2} | tac); do i=$((i + 1)); x=$i; [ $i = 1 ] && x=; timeout 900 gsutil -q cp "$f" $S/$n.decode$x.gz; done
t() { echo "$L" | grep "/\.$1\$" | awk '{print substr($2,12,8)}' | tail -1; }
t0=$(t steady_started); t1=$(t steady_ended)
last=$(zcat $S/$n.prefill.gz 2>/dev/null | grep -a "$PT" | tail -1 | cut -c13-20)
[ -z "$t1" ] && t1=$last
[ -n "$last" ] && [ "$last" \< "$t1" ] && t1=$last
echo "timed phase $t0 to $t1 UTC (engine log ends $last)"
zcat $S/$n.prefill.gz | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception\|Prefill batch' | grep -a "$PT" > $S/$n.p.live.txt
for g in $S/$n.decode*.gz; do x=${g#$S/$n.decode}; x=${x%.gz}; zcat $g | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception' | grep -a 'TP0 ' > $S/$n.d$x.live.txt; done
python3 perreq/offaudit.py $n $t0 $t1 2>&1 | grep -v 'e\.g\.' | grep -a 'counters\|trace lines\|proposed\|decodes saw\|store capacity\|pages written\|Host evictions\|stored copy \|evicted from the store  \|what the store answered\|pulls completed\|Admissions in\|pushed and stored\|new: \|window_missing)\|never pushed  \|store offered it\|pushed; store \|another decode' | cut -c1-200
python3 perreq/ppbusy.py $S/$n.prefill.gz $t0 $t1 2>&1 | grep -a 'mean over 8 devices\|batch lines\|admission queue' | cut -c1-250
python3 perreq/decrate.py $S/$n.decode.gz $t0 $t1 2>&1 | cut -c1-120
python3 perreq/decslow.py $n $t0 $t1 $cap 2>&1 | sed -n '1,2p;7p' | cut -c1-230
python3 - $n $t0 $t1 <<'PY'
import gzip, re, sys, statistics
n, a, b = sys.argv[1:4]
pat = re.compile(r'(\d\d:\d\d:\d\d) TP0 .*#running-req: (\d+),.*pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), #transfer-req: (\d+)')
R = []
for l in gzip.open('stall/%s.decode.gz' % n, 'rt', errors='replace'):
    if 'Decode batch' in l and ' TP0 ' in l[:60]:
        m = pat.search(l)
        if m and a <= m.group(1) <= b: R.append((int(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5))))
if R: print('decode lines %d: rows running mean %.1f, pool held by pre-allocations mean %.2f p90 %.2f, waiting for pre-allocation mean %.1f, in transfer mean %.1f' % (
    len(R), statistics.mean(r[0] for r in R), statistics.mean(r[1] for r in R), sorted(r[1] for r in R)[int(len(R) * .9)], statistics.mean(r[2] for r in R), statistics.mean(r[3] for r in R)))
PY
zcat $S/$n.prefill.gz | grep -a 'max_total_num_tokens=' | grep -a 'PP[07] \|TP[07] EP[07] ' | sed 's/.*\(PP[0-9]\|TP[0-9] EP[0-9]\).*max_total_num_tokens=\([0-9]*\).*available_gpu_mem=\([0-9.]* GB\).*/\1 chip pool \2 tokens, free \3/' | sort -u | tr '\n' ';'; echo
