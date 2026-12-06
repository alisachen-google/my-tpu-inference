#!/usr/bin/env python3
"""Per-step device time of a decode xprof (profile-auto ... DECODE-TP-<r>), from the XLA Modules and XLA Ops lines.

  python3 xstep.py <trace.xplane.pb> [plane="/device:TPU:0"]

A step is cut at each call of the largest module (the target verify, which holds the megakernel). Prints, per
steady step: the period, the time inside modules, the idle time between modules, and the mean time of each
module and of the largest ops. Durations in the trace are picoseconds.
"""
import collections
import statistics as st
import sys

import os

# xplane.py (the minimal XSpace reader) lives with the journal of the serving runs.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (_HERE, os.path.join(_HERE, "..", "..", "benchmarks", "2026-12-01-musespark-pd-perf-analysis")):
    if os.path.exists(os.path.join(_d, "xplane.py")):
        sys.path.insert(0, _d)
        break
from xplane import fields, parse_line, parse_plane  # noqa: E402


def load(path, plane):
    b = memoryview(open(path, "rb").read())
    out = {}
    for f, w, v in fields(b):
        if f != 1:
            continue
        name, lines, meta = parse_plane(bytes(v))
        if name != plane:
            continue
        for lb in lines:
            ln, ts, evs = parse_line(lb)
            if ln in ("XLA Modules", "XLA Ops") and ln not in out:
                out[ln] = sorted(((off / 1e9, dur / 1e9, meta.get(mid, str(mid))) for mid, off, dur in evs))
    return out


def short(name):
    return name.split("(")[0]


def main():
    path = sys.argv[1]
    plane = sys.argv[2] if len(sys.argv) > 2 else "/device:TPU:0"
    d = load(path, plane)
    mods, ops = d["XLA Modules"], d["XLA Ops"]
    tot = collections.Counter()
    for t, dur, n in mods:
        tot[short(n)] += dur
    # the verify module: the one with the largest median duration
    by = collections.defaultdict(list)
    for t, dur, n in mods:
        by[short(n)].append(dur)
    big = max(by, key=lambda k: st.median(by[k]))
    starts = [t for t, dur, n in mods if short(n) == big]
    print(f"{path.split('/')[-1]}: {len(mods)} module calls, verify module = {big}, {len(starts)} calls")
    # steps: from the end of one verify call to the end of the next; the first two are start-up
    ends = [t + dur for t, dur, n in mods if short(n) == big]
    steps = []
    for a, b in zip(ends[1:-1], ends[2:]):
        inside = [(t, dur, n) for t, dur, n in mods if a <= t < b]
        busy = sum(dur for t, dur, n in inside)
        steps.append(dict(period=b - a, busy=busy, mods=inside, a=a, b=b))
    if not steps:
        sys.exit("no steady steps")
    print(f"steady steps: {len(steps)}; period median {st.median(s['period'] for s in steps):.2f} ms "
          f"(min {min(s['period'] for s in steps):.2f}, max {max(s['period'] for s in steps):.2f}); "
          f"inside modules {st.median(s['busy'] for s in steps):.2f} ms; "
          f"between modules {st.median(s['period'] - s['busy'] for s in steps):.2f} ms")
    per = collections.defaultdict(list)
    cnt = collections.defaultdict(list)
    for s in steps:
        c = collections.Counter()
        k = collections.Counter()
        for t, dur, n in s["mods"]:
            c[short(n)] += dur
            k[short(n)] += 1
        for n in c:
            per[n].append(c[n])
            cnt[n].append(k[n])
    print("modules, mean ms per step (calls per step):")
    for n, v in sorted(per.items(), key=lambda kv: -sum(kv[1])):
        m = sum(v) / len(steps)
        if m >= 0.005:
            print(f"   {m:8.3f}  ({sum(cnt[n]) / len(steps):.1f})  {n}")
    # ops inside the steady window, grouped by family
    a0, b0 = steps[0]["a"], steps[-1]["b"]
    fam = collections.Counter()
    for t, dur, n in ops:
        if a0 <= t < b0:
            base = n.split(".")[0]
            if base.startswith("RPA"):
                base = "RPA* (draft attention)"
            fam[base] += dur
    print("ops by family, mean ms per step:")
    for n, v in fam.most_common(16):
        print(f"   {v / len(steps):8.3f}  {n[:70]}")
    print(f"   {sum(fam.values()) / len(steps):8.3f}  all ops")
    # the gaps: largest idle intervals between consecutive modules inside one steady step
    s = steps[len(steps) // 2]
    gaps = []
    prev = None
    for t, dur, n in s["mods"]:
        if prev is not None and t - prev[0] > 0.02:
            gaps.append((t - prev[0], prev[1], short(n)))
        prev = (t + dur, short(n))
    print("idle intervals over 0.02 ms in the middle step (ms, after -> before):")
    for g, a, b in sorted(gaps, reverse=True)[:8]:
        print(f"   {g:6.3f}  {a} -> {b}")


if __name__ == "__main__":
    main()
