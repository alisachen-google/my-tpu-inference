"""curve.py <label>=<name> ...: one row per run from stall/<name>.collect.txt (saved output of dccollect.sh):
tok/s per chip, p90 and p50 interactivity, first-token wait, decode at cap and rows, and the run against the
aggregated target line at its own p90 (the four devjain-tp-best jobs, linear between points; beyond the last
point the last value)."""
import re, sys, os
AGG = [(113.1, 41528), (221.9, 29601), (252.8, 25462), (342.6, 17915)]
# The capped aggregated line (4 chips, 32 lanes, running cap / verify / interval tuned; my runs of 2026-12-13) and the
# best of the other aggregated sheets read on 2026-12-20 (devjain-tp-best, the submission TP sweep, running cap 4 / 8).
AGG2 = [(129.9, 42140), (167.0, 39511), (233.0, 33100), (250.0, 32222), (283.0, 30955), (313.0, 28538), (388.5, 25020), (488.0, 21263), (575.0, 14565)]
AGG3 = [(108.2, 42621), (139.0, 36091), (180.1, 36984), (221.9, 29601), (264.4, 27441), (342.6, 17915), (380.7, 14623), (429.5, 8259), (529.1, 7064)]
# The sheet made from the recipe exos-muse-spark-agg-knobs (kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c on dash
# d-98daa381-510e-4d1f-8641; six jobs of 2026-12-16, aggregated, 4 chips, 32 / 32 / 16 / 8 / 4 / 1 lanes), read 2026-12-20.
AGGK = [(106.6, 42507), (155.9, 39173), (260.9, 26791), (451.9, 15213), (554.9, 9140), (561.0, 7366)]
def line(p90, pts=None):
    pts = pts or AGG
    if p90 <= pts[0][0]: return pts[0][1]
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if p90 <= b: return va + (vb - va) * (p90 - a) / (b - a)
    return pts[-1][1]
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stall")
print("| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | `devjain-tp-best` line at this p90 | Against it | Other aggregated sheets | Against them | Capped aggregated line | Against it | `exos-muse-spark-agg-knobs` sheet | Against it |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for a in sys.argv[1:]:
    label, name = a.split("=") if "=" in a else (a, a)
    t = open(os.path.join(S, name + ".collect.txt"), errors="replace").read()
    g = lambda rx: re.search(rx, t, re.M)
    r = g(r"^RESULT (\S+) (\S+) ok=(\d+) dur=\d+ tok/s/chip=(\d+)"); i = g(r"interactivity p90/p50 ([\d.]+)/([\d.]+); TTFT mean/p90 ([\d.]+)/([\d.]+) s")
    c = g(r"^\| at cap, requests waiting \| ([\d.]+)%"); c2 = g(r"^\| at cap, none waiting \| ([\d.]+)%"); rows = g(r"decode running mean ([\d.]+) of (\d+)")
    if not (r and i): print(f"| {label} | not collected |"); continue
    tok, p90 = int(r.group(4)), float(i.group(1)); ln = line(p90)
    print(f"| {label} `{r.group(2)}` | {tok:,} | {p90:.1f} | {float(i.group(2)):.1f} | {i.group(3)} / {i.group(4)} | {int(r.group(3)):,} | {(float(c.group(1)) + (float(c2.group(1)) if c2 else 0.0)) if c else float('nan'):.1f}% | {rows.group(1) if rows else '?'} of {rows.group(2) if rows else '?'} | {ln:,.0f}{' (last point)' if p90 < AGG[0][0] else ''} | {100*(tok/ln-1):+.1f}% | {line(p90, AGG3):,.0f} | {100*(tok/line(p90, AGG3)-1):+.1f}% | {line(p90, AGG2):,.0f} | {100*(tok/line(p90, AGG2)-1):+.1f}% | {line(p90, AGGK):,.0f} | {100*(tok/line(p90, AGGK)-1):+.1f}% |")
