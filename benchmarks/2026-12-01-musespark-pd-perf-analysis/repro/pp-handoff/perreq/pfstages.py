"""pfstages.py <diag-prefill.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [rank=EP0]: where the prefill scheduler's time
goes over the timed phase, from its per-minute 'Cache wait diag over 60s' lines: the loop's stages (ms a minute)
and, inside them, the waits on host-memory work (evict, sync, ack, backup, load-back) with their counts."""
import gzip, re, sys, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; rank = sys.argv[4] if len(sys.argv) > 4 else "EP0"
def sec(t): h, m, s = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
A, B = sec(a), sec(b)
rl = re.compile(r"^\[\d+-\d+-\d+ (\d\d:\d\d:\d\d) \S+ " + rank + r" PID\d+\] Cache wait diag over 60s: (.*?); tokens: (.*?); stages ms: (.*?); sync backups")
st = collections.Counter(); wt = collections.Counter(); wn = collections.Counter(); n = 0
for l in gzip.open(f, "rt", errors="replace"):
    if "Cache wait diag" not in l: continue
    m = rl.match(l)
    if not m: continue
    t = sec(m.group(1))
    if not (A + 60 <= t <= B): continue
    n += 1
    for k, c, ms in re.findall(r"(\w+) (\d+) / (\d+) ms", m.group(2)): wt[k] += int(ms); wn[k] += int(c)
    for k, ms in re.findall(r"(\w+) (\d+)", m.group(4)): st[k] += int(ms)
tot = sum(st.values())
print(f"{n} minutes of rank {rank}; stages sum to {tot / n / 1000:.1f} s a minute")
print("| Stage of the scheduler loop | Seconds a minute | Share |"); print("|---|---|---|")
for k, v in st.most_common(): print(f"| {k} | {v / n / 1000:.1f} | {100 * v / tot:.1f}% |")
print("| Wait inside the loop | Seconds a minute | Count a minute | Mean (ms) |"); print("|---|---|---|---|")
for k, v in wt.most_common(): print(f"| {k} | {v / n / 1000:.1f} | {wn[k] / n:.0f} | {v / max(wn[k], 1):.1f} |")
