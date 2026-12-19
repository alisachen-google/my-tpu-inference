#!/bin/bash
# dclive.sh <name>=<cdk job id> ...: while runs on the default cdk cluster are in their timed phase, read the client's
# 30-second realtime lines from the bench container and print cumulative tok/s per chip (8 chips) at each 5-minute
# mark, so two runs compare at equal elapsed time before they finish.
export KUBECONFIG="$HOME/.config/cdk/kubeconfig"
for nv in "$@"; do n=${nv%%=*}; j=${nv#*=}
  p=$(kubectl -n cloud-devkit-jobs get pods -o name 2>/dev/null | grep "$j-bench")
  kubectl -n cloud-devkit-jobs logs $p -c bench --since=60m 2>/dev/null | python3 -c '
import re, sys
name = sys.argv[1]; t = None; rows = {}; errs = hit = None
for line in sys.stdin:
    m = re.search(r"\[realtime (\d+):(\d+) profiling\]", line)
    if m: t = int(m.group(1)) * 60 + int(m.group(2)); continue
    m = re.search(r"tot\s+in=([\d,]+)\s+out=([\d,]+)", line)
    if m and t is not None:
        rows[t] = (int(m.group(1).replace(",", "")), int(m.group(2).replace(",", "")))
    m = re.search(r"theoretical_prefix_cache_hit=([\d.]+)%", line)
    if m: hit = m.group(1)
out = [name]
for mark in range(300, 2701, 300):
    c = [s for s in rows if abs(s - mark) <= 20]
    if not c: continue
    s = min(c, key=lambda x: abs(x - mark)); i, o = rows[s]
    out.append("%d min %.0f (out %.0f/s)" % (mark // 60, (i + o) / s / 8, o / s))
if rows:
    s = max(rows); i, o = rows[s]; out.append("now %d:%02d %.0f" % (s // 60, s % 60, (i + o) / s / 8))
print(" | ".join(out), "| trace hit", hit)' $n
done
