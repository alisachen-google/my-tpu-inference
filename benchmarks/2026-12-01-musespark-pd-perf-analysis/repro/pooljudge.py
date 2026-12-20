"""pooljudge.py <YYYY-MM-DD> <control> <run> [<run> ...]: one table for a cache-pool comparison, every run against
the first with a gain column per metric. Reads what dccollect.sh saved (stall/<name>.collect.txt,
perreq/<name>.jsonl, stall/<name>.prefill.gz, stall/<name>.decode.gz) through cacheread.py, wrongkinds.py and
offloadflow.py. Run from the ubench-muse folder."""
import re, subprocess, sys, os
P = os.path.dirname(os.path.abspath(__file__)); U = os.path.dirname(P)
day, names = sys.argv[1], sys.argv[2:]
def sh(*a):
    return subprocess.run([sys.executable] + list(a), cwd=U, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout
def num(rx, t, cast=float, default=None):
    m = re.search(rx, t, re.M)
    return cast(m.group(1).replace(",", "")) if m else default
def read(n):
    d = {}
    c = open(os.path.join(U, "stall", n + ".collect.txt"), errors="replace").read()
    d["tok"] = num(r"^RESULT \S+ \S+ ok=\d+ dur=\d+ tok/s/chip=(\d+)", c)
    d["rps"] = num(r"^RESULT .* rps=([\d.]+)", c)
    d["long"] = num(r"^\| \S+ \| long \| (\d+) \|", c)
    t = sh(os.path.join(P, "cacheread.py"), n)
    d["read"] = num(r"cache read ([\d.]+)%", t); d["uncached"] = num(r"uncached total ([\d.]+)M", t)
    t = sh(os.path.join(P, "wrongkinds.py"), os.path.join(P, n + ".jsonl"), os.path.join(U, "stall", n + ".prefill.gz"), day)
    d["gone"] = num(r"^\| full KV gone[^|]*\| \d+ \| ([\d.]+) \|", t); d["gone_n"] = num(r"^\| full KV gone[^|]*\| (\d+) \|", t)
    t = sh(os.path.join(P, "offloadflow.py"), n)
    d["pulled"] = num(r"pulled ([\d.]+)M", t); d["recovered"] = num(r"recovered ([\d.]+)M", t)
    d["landed"] = num(r"landed new ([\d.]+)M", t); d["held"] = num(r"already held ([\d.]+)M", t)
    d["pushes"] = num(r"pushes started (\d+)", t)
    return d
rows = [("tok", "Tokens/s per chip", "{:,.0f}", "pct"), ("rps", "Requests/s", "{:.3f}", "pct"), ("read", "Cache read (%)", "{:.2f}", "pts"),
        ("uncached", "Uncached prompt tokens (M)", "{:.1f}", "pct"), ("gone", "Recomputed, full KV gone (M)", "{:.2f}", "pct"),
        ("gone_n", "Requests with full KV gone", "{:.0f}", "pct"), ("pulled", "Recalled from the decode (M)", "{:.1f}", "pct"),
        ("recovered", "of which not on the prefill's chips (M)", "{:.1f}", "pct"), ("pushes", "Pushes started", "{:.0f}", "pct"),
        ("landed", "Pushed, new to the decode (M)", "{:.1f}", "pct"), ("held", "Pushed, already on the decode (M)", "{:.1f}", "pct"),
        ("long", "Long transfers (requests)", "{:.0f}", "pct")]
data = [read(n) for n in names]
head = "| Timed phase | " + names[0] + " | " + " | ".join(f"{n} | gain" for n in names[1:]) + " |"
print(head); print("|" + "---|" * (2 * len(names)))
for key, label, fmt, kind in rows:
    c = data[0].get(key); cells = [fmt.format(c) if c is not None else "n/a"]
    for d in data[1:]:
        v = d.get(key)
        if v is None or c is None: cells += ["n/a" if v is None else fmt.format(v), "n/a"]; continue
        gain = f"{v - c:+.2f} pts" if kind == "pts" else (f"{100 * (v / c - 1):+.1f}%" if c else "n/a")
        cells += [fmt.format(v), gain]
    print(f"| {label} | " + " | ".join(cells) + " |")
