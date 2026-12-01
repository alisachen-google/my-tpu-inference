#!/usr/bin/env python3
"""diag.py <prefill log lines> [hh:mm:ss hh:mm:ss] [rank-tag]: prefix-cache hit rate and the kinds of large recomputes.

Input: a file holding the prefill pod's `Prefill batch` and `Recompute diag` lines (gsc_logtail.sh's p.txt, or an
archived prefill log filtered with grep). Only one rank's lines are counted (default PP0). The optional times
restrict to the measured window."""
import re, sys
path = sys.argv[1]
t0, t1 = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("00:00:00", "99:99:99")
rank = sys.argv[4] if len(sys.argv) > 4 else "PP0"
dx = re.compile(r"\[\d+-\d+-\d+ (\d+:\d+:\d+) %s\] Recompute diag: rid=(\w+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) "
                r"swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)" % rank)
bx = re.compile(r"\[\d+-\d+-\d+ (\d+:\d+:\d+) %s\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
                r"#hbm-hit-token: (\d+), #host-hit-token: (\d+)" % rank)
seen, new, cached, host, nb = {}, 0, 0, 0, 0
for line in open(path, errors="ignore"):
    m = dx.search(line)
    if m and t0 <= m[1] <= t1:
        seen[m[2]] = (int(m[3]), int(m[5]), int(m[9]), int(m[10]), float(m[4]))
        continue
    m = bx.search(line)
    if m and t0 <= m[1] <= t1:
        nb += 1; new += int(m[3]); cached += int(m[4]); host += int(m[6])
R = list(seen.values())
nomatch = [r for r in R if r[1] == 0]                       # no cached prefix at all
window = [r for r in R if r[1] > 0 and r[1] - r[2] >= 2048]  # full KV matched deeper than the usable prefix
tail = [r for r in R if r[1] > 0 and r[1] - r[2] < 2048]     # hit used in full, long new tail
tot = sum(r[3] for r in R) or 1
print(f"batches {nb}  computed {new:,}  cached {cached:,}  hit rate {cached / max(new + cached, 1):.4f}  "
      f"host share of hits {host / max(cached, 1):.2f}")
print(f"requests computing 16,384+ tokens: {len(R)}, {tot:,} tokens")
print(f"  no cached prefix:           {len(nomatch):4d} requests  {sum(r[3] for r in nomatch):>12,} tokens  ({sum(r[3] for r in nomatch) / tot:.0%})")
print(f"  prefix matched, window lost:{len(window):4d} requests  {sum(r[1] - r[2] for r in window):>12,} matched tokens unusable")
print(f"  hit used, long new tail:    {len(tail):4d} requests  {sum(r[3] for r in tail):>12,} tokens")
