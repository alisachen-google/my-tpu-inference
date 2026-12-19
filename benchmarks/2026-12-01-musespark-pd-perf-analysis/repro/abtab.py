"""abtab.py <control>.collect.txt <run>.collect.txt ...: one table of several runs from the saved output of
dccollect.sh (abcollect.sh), every run against the first with a gain column per metric. Percent gains for rates,
counts and times; points for shares of the phase."""
import re, sys

def read(path):
    t = open(path, errors="replace").read(); d = {}
    def f(rx, *names, cast=float):
        m = re.search(rx, t, re.M)
        if m:
            for n, g in zip(names, m.groups()): d[n] = cast(g.replace(",", ""))
    f(r"^RESULT (\S+) (\S+) ok=(\d+) dur=\d+ tok/s/chip=(\d+) rps=([\d.]+)", "name", "job", "ok", "tok", "rps", cast=str)
    f(r"interactivity p90/p50 ([\d.]+)/([\d.]+); TTFT mean/p90 ([\d.]+)/([\d.]+) s", "i90", "i50", "ttft", "ttft90")
    f(r"^\| \S+ \| \d+ \| \d+ \| [\d.]+ \| ([\d.]+)K \| \d+K \|", "tokreq")
    f(r"^\| \S+ \| \d+ \| \d+ \| (\d+) s \| ([\d.]+)% \|", "gap_s", "gap_share")
    f(r"^\| \S+ \| short \| (\d+) \| ([\d.]+) s \| ([\d.]+) s \| ([\d.]+) s \|", "sn", "s50", "smean", "s90")
    f(r"^\| \S+ \| long \| (\d+) \| ([\d.]+) s \| ([\d.]+) s \| ([\d.]+) s \|", "ln", "l50", "lmean", "l90")
    f(r"^\| at cap, requests waiting \| ([\d.]+)%", "atcap")
    f(r"^\| below cap, requests waiting for pre-allocation \| ([\d.]+)% \| ([\d.]+)%", "below", "below_empty")
    f(r"^\| below cap, transfers in flight, none waiting \| ([\d.]+)%", "inflight")
    f(r"decode running mean ([\d.]+) of \d+; waiting for pre-allocation mean ([\d.]+); in transfer mean ([\d.]+) \(long ([\d.]+), (?:outlasted ([\d.]+), )?short ([\d.]+)\)",
      "run", "wait", "xfer", "xlong", "xout", "xshort", cast=lambda s: float(s) if s else 0.0)
    for k in ("ok", "tok", "rps"):
        if k in d: d[k] = float(d[k])
    return d

rows = [("tok/s per chip (result file)", "tok", "%", "{:,.0f}"), ("Requests completed", "ok", "%", "{:,.0f}"),
        ("Requests per second", "rps", "%", "{:.3f}"), ("Tokens per request (K)", "tokreq", "%", "{:.1f}"),
        ("Interactivity p90 (tok/s)", "i90", "%", "{:.1f}"), ("Interactivity p50 (tok/s)", "i50", "%", "{:.1f}"),
        ("First-token wait, mean (s)", "ttft", "%", "{:.1f}"), ("First-token wait, p90 (s)", "ttft90", "%", "{:.1f}"),
        ("Short requests: first-token wait median (s)", "s50", "%", "{:.1f}"), ("Short requests: p90 (s)", "s90", "%", "{:.1f}"),
        ("Long requests: first-token wait median (s)", "l50", "%", "{:.1f}"), ("Long requests: p90 (s)", "l90", "%", "{:.1f}"),
        ("Decode at cap (share of the phase)", "atcap", "pt", "{:.1f}%"),
        ("Decode below cap with requests waiting for a slot", "below", "pt", "{:.1f}%"),
        ("Decode below cap, transfers in flight, none waiting", "inflight", "pt", "{:.1f}%"),
        ("Decode rows running (mean)", "run", "%", "{:.1f}"), ("Waiting for pre-allocation (mean)", "wait", "%", "{:.1f}"),
        ("In transfer (mean)", "xfer", "%", "{:.1f}"), ("  of which outlasted their slot", "xout", "abs", "{:.1f}"),
        ("Completion gaps of 10 s or more (s)", "gap_s", "%", "{:.0f}")]
runs = [read(p) for p in sys.argv[1:]]
c = runs[0]
head = ["Metric", f"`{c.get('name','?')}` (control)"]
for r in runs[1:]: head += [f"`{r.get('name','?')}`", "Gain"]
print("| " + " | ".join(head) + " |"); print("|" + "---|" * len(head))
for label, key, kind, fmt in rows:
    if key not in c: continue
    line = [label, fmt.format(c[key])]
    for r in runs[1:]:
        if key not in r: line += ["n.a.", ""]; continue
        v = r[key]
        if kind == "%": g = "%+.1f%%" % ((v / c[key] - 1) * 100) if c[key] else "n.a."
        elif kind == "pt": g = "%+.1f pt" % (v - c[key])
        else: g = "%+.1f" % (v - c[key])
        line += [fmt.format(v), g]
    print("| " + " | ".join(line) + " |")
print("jobs: " + ", ".join(f"`{r.get('name','?')}` = `{r.get('job','?')}`" for r in runs))
