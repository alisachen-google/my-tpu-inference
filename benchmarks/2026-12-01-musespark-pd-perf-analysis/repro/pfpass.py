"""pfpass.py <diag-prefill.txt.gz> <HH:MM:SS start> [minutes per row=2] [rank tag=TP0]: the prefill's "Prefill batch"
lines from a start time. Per interval: passes, new tokens, sequences per pass, passes with one cold sequence only,
warm sequences admitted (sequences in passes with cached tokens), cached tokens from device and from host, mean
waiting queue and bootstrap queue."""
import gzip, re, sys
f, a = sys.argv[1], sys.argv[2]; per = float(sys.argv[3]) if len(sys.argv) > 3 else 2; tag = sys.argv[4] if len(sys.argv) > 4 else "TP0"
A = int(a[:2]) * 3600 + int(a[3:5]) * 60 + int(a[6:8])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) ' + re.escape(tag) + r'[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+),.*?#queue-req: (\d+),.*?#bootstrap-req: (\d+), #inflight-req: (\d+)')
rows = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) - A
    if t < 0: continue
    rows.setdefault(int(t // (per * 60)), []).append(tuple(int(x) for x in m.groups()[3:]))
print("| Minutes | Passes | New tokens (K) | Sequences per pass | Passes with one cold sequence | Sequences with a cached prefix | Cached from device (M) | Cached from host (M) | Waiting queue | Bootstrap queue | In flight |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for b in sorted(rows):
    w = rows[b]; n = len(w)
    cold1 = sum(1 for r in w if r[0] == 1 and r[2] == 0)
    warm = sum(r[0] - (1 if r[1] / max(r[0], 1) > 4096 and r[0] > 1 else 0) for r in w if r[2] > 0)
    print(f"| {b*per:g}-{(b+1)*per:g} | {n} | {sum(r[1] for r in w)/1e3:.0f} | {sum(r[0] for r in w)/n:.2f} | {cold1} | {warm} | {sum(r[3] for r in w)/1e6:.1f} | {sum(r[4] for r in w)/1e6:.1f} | {sum(r[5] for r in w)/n:.1f} | {sum(r[6] for r in w)/n:.1f} | {sum(r[7] for r in w)/n:.1f} |")
