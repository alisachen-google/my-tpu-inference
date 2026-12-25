"""slotsec.py <diag-prefill.txt.gz> <HH:MM:SS start> [share bound=7168] [short bound=16384] [rank tag=TP0 EP0]:
who holds the decode's transfer slots while waiting in the prefill's queue. From the first "Recompute diag" line of
each request (logged from 4,096 computed tokens): requests, and the seconds they waited in the prefill's waiting
queue (a decode slot is held all that time), by the tokens the prefill computed for them: what fits beside a
chunked prompt (up to the share bound), a medium request (above it, up to the short bound), a long one; and for
long ones whether the full KV was cached (lost window) or the request waited over 20 s and then found its prefix
(a twin computed it)."""
import gzip, re, sys
f, a = sys.argv[1], sys.argv[2]; share = int(sys.argv[3]) if len(sys.argv) > 3 else 7168; short = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
tag = sys.argv[5] if len(sys.argv) > 5 else "TP0 EP0"
A = int(a[:2]) * 3600 + int(a[3:5]) * 60 + int(a[6:8])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) ' + re.escape(tag) + r'[^\]]*\] Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) .*?host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)')
first = {}; last = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) - A
    if t < 0: continue
    row = (t, float(m.group(6)), int(m.group(5)), int(m.group(7)), int(m.group(10)), int(m.group(11)))
    first.setdefault(m.group(4), row); last[m.group(4)] = row
mins = (max(r[0] for r in first.values()) + 1) / 60
cls = {}
for rid, r in first.items():
    t, waited, isl, hit, prefix, unc = r
    if unc <= share: k = f"1. fits beside a chunk (4,096 to {share:,})"
    elif unc <= short: k = f"2. medium ({share:,} to {short:,})"
    elif hit - prefix > 4096: k = "3. long: full KV cached, prefix not usable"
    else: k = "4. long: nothing cached or a long new part"
    c = cls.setdefault(k, [0, 0.0, 0, 0]); c[0] += 1; c[1] += waited; c[2] += unc; c[3] += waited > 20
tw = sum(c[1] for c in cls.values())
print(f"{mins:.0f} min; slot-seconds waited in the prefill's queue by logged requests: {tw:.0f} ({tw/mins/60:.1f} slots on average)")
print("| Tokens the prefill computed | Requests | Per minute | Seconds waited in the prefill queue | Share | Slots held on average | Waited over 20 s |")
print("|---|---|---|---|---|---|---|")
for k in sorted(cls):
    c = cls[k]
    print(f"| {k[3:]} | {c[0]} | {c[0]/mins:.1f} | {c[1]:.0f} | {c[1]/max(tw,1)*100:.0f}% | {c[1]/mins/60:.2f} | {c[3]} |")
