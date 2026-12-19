"""cachewait.py <diag-prefill.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [rank tag=TP0 EP0]: sums the prefill's
"Cache wait diag" lines over a window: each wait's count and milliseconds, the scheduler-stage milliseconds, and
the tokens backed up, as shares of the window."""
import gzip, re, sys, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; tag = sys.argv[4] if len(sys.argv) > 4 else "TP0 EP0"
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) ' + re.escape(tag) + r'[^\]]*\] Cache wait diag over (\d+)s: (.*)$')
waits = collections.defaultdict(lambda: [0, 0.0]); stages = collections.Counter(); toks = collections.Counter(); cover = 0
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = sec(m.group(1))
    if not (A <= t - int(m.group(2)) and t <= B): continue
    cover += int(m.group(2)); parts = m.group(3).split("; ")
    for item in parts[0].split(", "):
        mm = re.match(r'(\w+) (\d+) / (\d+) ms', item)
        if mm: waits[mm.group(1)][0] += int(mm.group(2)); waits[mm.group(1)][1] += int(mm.group(3))
    for p in parts[1:]:
        if p.startswith("tokens: "):
            for mm in re.finditer(r'(\w+) (\d+)', p[8:]): toks[mm.group(1)] += int(mm.group(2))
        elif p.startswith("stages ms: "):
            for mm in re.finditer(r'(\w+) (\d+)', p[11:]): stages[mm.group(1)] += int(mm.group(2))
print(f"covered {cover} s of {B-A} s")
print("| Wait | Count | Seconds | Share of the covered time |"); print("|---|---|---|---|")
for k, (n, ms) in sorted(waits.items(), key=lambda x: -x[1][1]):
    if ms >= 1000: print(f"| {k} | {n} | {ms/1e3:.0f} | {ms/1e3/cover*100:.1f}% |")
print("| Scheduler stage | Seconds | Share |"); print("|---|---|---|")
for k, ms in stages.most_common(): print(f"| {k} | {ms/1e3:.0f} | {ms/1e3/cover*100:.1f}% |")
print("tokens:", ", ".join(f"{k} {v/1e6:.1f}M" for k, v in toks.most_common()))
