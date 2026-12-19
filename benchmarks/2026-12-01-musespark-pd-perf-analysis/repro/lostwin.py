"""lostwin.py <diag-prefill.txt.gz> <HH:MM:SS start> [rank tag=TP0 EP0]: from the prefill's "Recompute diag" lines
(first line of each request), the tokens it computed although their full KV was cached (full_kv_hit - prefix): the
prefix could not be used because no sliding-window boundary was left to end the match at. Against all the tokens
those requests computed."""
import gzip, re, sys
f, a = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else "TP0 EP0"
A = int(a[:2]) * 3600 + int(a[3:5]) * 60 + int(a[6:8])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) ' + re.escape(tag) + r'[^\]]*\] Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) .*?host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)')
seen = set(); rows = []
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) - A
    if t < 0 or m.group(4) in seen: continue
    seen.add(m.group(4))
    rows.append((t, int(m.group(5)), int(m.group(7)), int(m.group(10)), int(m.group(11))))
mins = (max(r[0] for r in rows) + 1) / 60
tot = sum(r[4] for r in rows)
lost = [(r[2] - r[3], r) for r in rows if r[2] - r[3] > 4096]
cold = [r for r in rows if r[2] == 0 and r[4] > 16384]
part = [r for r in rows if r[2] > 0 and r[2] - r[3] <= 4096 and r[4] > 16384]
print(f"{mins:.0f} min, logged requests {len(rows)}, tokens to compute {tot/1e6:.1f}M")
print("| Kind of request (first admission) | Requests | Tokens computed (M) | Share of logged work | Of which full KV was cached (M) |")
print("|---|---|---|---|---|")
print(f"| Full KV cached, prefix not usable (lost window) | {len(lost)} | {sum(r[4] for _, r in lost)/1e6:.1f} | {sum(r[4] for _, r in lost)/tot*100:.0f}% | {sum(d for d, _ in lost)/1e6:.1f} |")
print(f"| No full KV at all, over 16,384 tokens | {len(cold)} | {sum(r[4] for r in cold)/1e6:.1f} | {sum(r[4] for r in cold)/tot*100:.0f}% | 0 |")
print(f"| Prefix used, more than 16,384 new tokens | {len(part)} | {sum(r[4] for r in part)/1e6:.1f} | {sum(r[4] for r in part)/tot*100:.0f}% | 0 |")
rest = [r for r in rows if r[4] <= 16384 and r[2] - r[3] <= 4096]
print(f"| 4,096 to 16,384 new tokens | {len(rest)} | {sum(r[4] for r in rest)/1e6:.1f} | {sum(r[4] for r in rest)/tot*100:.0f}% | 0 |")
big = sorted(lost, reverse=True)[:6]
print("largest lost windows (minute, prompt, full KV hit, prefix used, computed):", [(round(r[0] / 60, 1), r[1], r[2], r[3], r[4]) for _, r in big])
