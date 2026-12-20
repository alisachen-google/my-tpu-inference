"""kvdraft.py <control> <change>: the decode's draft acceptance and generation rate in two static checks, from the
`Decode batch` lines of stall/<name>.decode.gz (real acceptance in these checks): accepted tokens a step, accept
rate, output tok/s a running request, by number of running requests; with the gain of the change."""
import gzip, re, sys, os, collections
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stall")
rx = re.compile(r'Decode batch, #running-req: (\d+).*?accept len: ([\d.]+), accept rate: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+)')
def read(name):
    d = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for line in gzip.open(os.path.join(S, name + ".decode.gz"), "rt", errors="replace"):
        if "Decode batch" not in line or " TP0 " not in line: continue
        m = rx.search(line)
        if not m: continue
        r = int(m.group(1))
        for k in (r, 0):
            x = d[k]; x[0] += 1; x[1] += float(m.group(2)); x[2] += float(m.group(3)); x[3] += float(m.group(4)) / max(r, 1)
    return d
a, b = sys.argv[1], sys.argv[2]; A, B = read(a), read(b)
g = lambda x, y: f"{100 * (y / x - 1):+.1f}%" if x else ""
print(f"| Running requests | Lines `{a}` / `{b}` | Accepted tokens a step | Gain | Accept rate | Output tok/s a request | Gain |"); print("|---|---|---|---|---|---|---|")
for k in sorted(set(A) | set(B)):
    x, y = A.get(k), B.get(k)
    if not x or not y or min(x[0], y[0]) < 20: continue
    xa, ya, xr, yr, xt, yt = x[1] / x[0], y[1] / y[0], x[2] / x[0], y[2] / y[0], x[3] / x[0], y[3] / y[0]
    print(f"| {'all' if k == 0 else k} | {x[0]:,} / {y[0]:,} | {xa:.2f} / {ya:.2f} | {g(xa, ya)} | {xr:.2f} / {yr:.2f} | {xt:.0f} / {yt:.0f} | {g(xt, yt)} |")
