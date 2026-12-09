r"""dev_busy.py <one-device Executables file>... (env WIN=<seconds>, default 2700)

How busy one TPU device of a server was, from its own log: per executable, the time it ran on the device.
Input: the diag log's lines for ONE device, reduced to "<hh:mm:ss.us> <Start|Complete> <name>", e.g.
  gsutil cat .../diag-prefill.txt.gz | zcat | grep -a "(0x0x0_TC0)Executables" | sed -E \
    's/^I[0-9]+ ([0-9:.]+) +[0-9]+ [^ ]+ \(0x0x0_TC0\)Executables(Start|Complete)(\(([^)]*)\))?.*/\1 \2 \4/'
The device runs its queue in order, so the k-th Start pairs with the k-th Complete and an executable ran from
max(its Start, the previous Complete) to its Complete. Window: the last WIN seconds before the last forward.
"""
import sys, collections, os
WIN = int(os.environ.get("WIN", "2700"))
_day = [0, None]
def tsec(s):
    """Seconds from the log's time of day; a jump back of more than 12 h is midnight (the log has no date)."""
    h, m, r = s.split(":"); t = int(h) * 3600 + int(m) * 60 + float(r)
    if _day[1] is not None and t < _day[1] - 43200: _day[0] += 86400
    _day[1] = t
    return t + _day[0]
def load(path):
    starts = collections.deque(); prev_c = None; out = []
    for line in open(path, errors="ignore"):
        p = line.split()
        if len(p) < 2: continue
        try: t = tsec(p[0])
        except ValueError: continue
        if p[1] == "Start": starts.append(t)
        elif p[1] == "Complete":
            if not starts: continue
            s = starts.popleft()
            name = p[2] if len(p) > 2 else "?"
            beg = max(s, prev_c) if prev_c is not None else s
            out.append((t, name, (t - beg) * 1e3, (t - s) * 1e3))
            prev_c = t
    return out
def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
for path in sys.argv[1:]:
    _day[0], _day[1] = 0, None
    ev = load(path)
    fw = [e[0] for e in ev if e[1].startswith("unquant_") and e[2] > 50]
    t_end = fw[-1]; win = [e for e in ev if t_end - WIN - 30 <= e[0] <= t_end - 30]
    print(path.split("/")[-1], "events", len(ev), "in window", len(win))
    by = collections.defaultdict(list)
    for t, name, d, w in win: by[name].append(d)
    tot = sum(sum(v) for v in by.values()); span = win[-1][0] - win[0][0]
    nf = sum(1 for e in win if e[1].startswith("unquant_") and e[2] > 50)
    print(f"  device busy {tot / 1e3:.0f} s of {span:.0f} s = {100 * tot / 1e3 / span:.1f}%; {nf} forwards, {1e3 * span / nf:.0f} ms per forward")
    # idle gaps between consecutive executables on this device
    gaps = [];
    prev = None
    for t, name, d, w in win:
        if prev is not None:
            g = (t - d / 1e3) - prev
            if g > 0.001: gaps.append(g * 1e3)
        prev = t
    big = [g for g in gaps if g > 20]
    print(f"  idle gaps over 1 ms: {len(gaps)}, total {sum(gaps) / 1e3:.0f} s; over 20 ms: {len(big)}, total {sum(big) / 1e3:.0f} s, mean {sum(big) / max(1, len(big)):.0f} ms, p50 {pct(big, .5) if big else 0:.0f}, p90 {pct(big, .9) if big else 0:.0f}")
    for name, v in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:8]:
        print(f"  {name:48s} n={len(v):6d} total {sum(v) / 1e3:7.1f} s  mean {sum(v) / len(v):8.2f} ms  p10 {pct(v, .1):8.2f} p50 {pct(v, .5):8.2f} p90 {pct(v, .9):8.2f}")
    ck = by.get("tt_jit_call_custom_kernel_custom_kernel", [])
    if ck:
        big = [x for x in ck if x > 100]
        hist = collections.Counter(int(x // 25) * 25 for x in big)
        print("  custom kernel calls over 100 ms, 25 ms bins:", " ".join(f"{k}:{hist[k]}" for k in sorted(hist)))
