"""curve.py <label>=<name> ...: one row per run from stall/<name>.collect.txt (saved output of dccollect.sh):
tok/s per chip, p90 and p50 interactivity, first-token wait, decode at cap and rows, and the run against the
aggregated target line at its own p90 (the four devjain-tp-best jobs, linear between points; beyond the last
point the last value)."""
import re, sys, os
AGG = [(113.1, 41528), (221.9, 29601), (252.8, 25462), (342.6, 17915)]
def line(p90):
    if p90 <= AGG[0][0]: return AGG[0][1]
    for (a, va), (b, vb) in zip(AGG, AGG[1:]):
        if p90 <= b: return va + (vb - va) * (p90 - a) / (b - a)
    return AGG[-1][1]
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stall")
print("| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in sys.argv[1:]:
    label, name = a.split("=") if "=" in a else (a, a)
    t = open(os.path.join(S, name + ".collect.txt"), errors="replace").read()
    g = lambda rx: re.search(rx, t, re.M)
    r = g(r"^RESULT (\S+) (\S+) ok=(\d+) dur=\d+ tok/s/chip=(\d+)"); i = g(r"interactivity p90/p50 ([\d.]+)/([\d.]+); TTFT mean/p90 ([\d.]+)/([\d.]+) s")
    c = g(r"^\| at cap, requests waiting \| ([\d.]+)%"); rows = g(r"decode running mean ([\d.]+) of (\d+)")
    if not (r and i): print(f"| {label} | not collected |"); continue
    tok, p90 = int(r.group(4)), float(i.group(1)); ln = line(p90)
    print(f"| {label} `{r.group(2)}` | {tok:,} | {p90:.1f} | {float(i.group(2)):.1f} | {i.group(3)} / {i.group(4)} | {int(r.group(3)):,} | {c.group(1) if c else '?'}% | {rows.group(1) if rows else '?'} of {rows.group(2) if rows else '?'} | {ln:,.0f}{' (last point)' if p90 < AGG[0][0] else ''} | {100*(tok/ln-1):+.1f}% |")
