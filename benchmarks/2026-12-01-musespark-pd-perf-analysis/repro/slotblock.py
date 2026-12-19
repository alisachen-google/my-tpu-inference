"""slotblock.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> <transfer limit>: from the decode's
batch lines, the time during which every transfer slot is held, requests wait for a slot, and the decode runs
below its cap; and the running slots left empty in that time."""
import gzip, re, sys
f, a, b, cap, lim = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)')
ev = []
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if m and A <= sec(m.group(1)) <= B: ev.append((sec(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
# per second: the mean of that second's lines; a second without a line carries the last one forward for up to
# 5 s (lines come every 40 steps), after that it counts as no step running
by = {}
for t, r, p, x in ev: by.setdefault(t, []).append((r, p, x))
tot = blocked = 0.0; empty_all = empty_blocked = 0.0; idle = 0.0; lim_time = 0.0; wait_time = 0.0
last = None; last_t = None
for t in range(A, B + 1):
    if t in by:
        v = by[t]; last = (sum(q[0] for q in v) / len(v), max(q[1] for q in v), max(q[2] for q in v)); last_t = t
    if last is None: continue
    r, p, x = last
    if t - last_t > 5: idle += 1; r = 0
    tot += 1; empty_all += cap - min(r, cap)
    if x >= lim: lim_time += 1
    if p > 0: wait_time += 1
    if x >= lim and p > 0 and r < cap:
        blocked += 1; empty_blocked += cap - r
print(f"window {tot:.0f} s; decode running mean {cap - empty_all/tot:.1f} of {cap}; gaps over 5 s without a step {idle:.0f} s")
print(f"all {lim} transfer slots held: {lim_time:.0f} s ({lim_time/tot*100:.1f}%); requests waiting for a slot: {wait_time:.0f} s ({wait_time/tot*100:.1f}%)")
print(f"slots all held + requests waiting + decode below cap: {blocked:.0f} s ({blocked/tot*100:.1f}%); running slots empty in that time: {empty_blocked:.0f} sequence-seconds = {empty_blocked/(cap*tot)*100:.1f}% of capacity, {empty_blocked/max(empty_all,1)*100:.0f}% of all empty slot time")
