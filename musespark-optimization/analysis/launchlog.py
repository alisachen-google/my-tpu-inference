#!/usr/bin/env python3
"""Per-program device timeline of one device from the runtime's launch log (read back from Cloud Logging).

The server pods run with the runtime's launch logging on (TPU_VMODULE in the recipe), so for
every program the log has a line when it is queued (`ExecutablesStart`, with the number of programs then in
flight on the device) and a line when it completes (`ExecutablesComplete(<program>)`, same counter). Programs on
one device complete in launch order, so the i-th queued program is the i-th completed one. Per program:

  device time = completion - max(previous completion, launch)
  idle before = launch - previous completion, when positive (the device had nothing queued)

A decode step is the interval between two completions of the verify module: the `unquant_*` program that follows
the `dflash2_*` program. The other `unquant_*` program of a step is the draft forward.

  python3 podlog.py <job> 1 <start> <end> 'jsonPayload.message:"(<device>)Executables"' w1.txt.gz
  python3 launchlog.py <device> w1.txt.gz [w2.txt.gz ...] [--steps] [--min-step-ms 40] [--gaps 12]
  python3 launchlog.py all w_all_devices.txt.gz      (a window fetched with the filter 'jsonPayload.message:"Executables"')

Timestamps are the log pipeline's (nanoseconds, taken when the line is read from the pod), so single values
carry some tens of microseconds of jitter. Cloud Logging also drops stretches of these pods' lines; the counter
on each line shows it, and the script restarts the pairing there (`resyncs`).
"""
import argparse
import collections
import datetime
import gzip
import json
import re
import statistics as st

T = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z (.*)$")
START = re.compile(r"\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)")
DONE = re.compile(r"\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)")


def tsec(base, frac):
    t = datetime.datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp()
    return t + (int(frac.ljust(9, "0")[:9]) / 1e9 if frac else 0.0)


def read(path, dev):
    ev = []
    try:
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                m = T.match(line)
                if not m:
                    continue
                t, rest = tsec(m.group(1), m.group(2)), m.group(3)
                if rest.startswith("{"):
                    try:
                        rest = json.loads(rest).get("message", "")
                    except ValueError:
                        pass
                d = DONE.search(rest)
                if d and d.group(1) == dev:
                    ev.append((t, "done", d.group(2), int(d.group(3))))
                    continue
                s = START.search(rest)
                if s and s.group(1) == dev:
                    ev.append((t, "start", None, int(s.group(2))))
    except EOFError:
        return []  # a file still being written
    ev.sort(key=lambda e: e[0])
    return ev


def timeline(ev):
    """Rows (launch t or None, done t, name, device ms, idle ms before, in flight after) and the resync count."""
    queue = collections.deque()  # launch times of the programs in flight (None: launched before the window)
    rows, prev_done, resyncs, off = [], None, 0, 0
    for t, kind, name, cnt in ev:
        if kind == "start":
            want = cnt - 1  # programs in flight before this one
            if len(queue) != want:
                # one line of difference can be two lines logged within microseconds in the other order
                off += 1
                if abs(len(queue) - want) > 1 or off > 20:
                    resyncs += 1
                    off = 0
                    while len(queue) > want:
                        queue.popleft()
                    while len(queue) < want:
                        queue.appendleft(None)
                    prev_done = None if resyncs > 1 else prev_done
            else:
                off = 0
            queue.append(t)
        else:
            launch = queue.popleft() if queue else None
            if launch is not None and launch > t:  # logged in the other order
                launch = t
            if prev_done is not None:
                begin = prev_done if launch is None else max(prev_done, launch)
                idle = 0.0 if launch is None else max(0.0, launch - prev_done)
                rows.append((launch, t, name, 1000 * (t - begin), 1000 * idle, cnt))
            prev_done = t
    return rows, resyncs


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def family(name):
    if name.startswith("tt_jit"):
        return "tt_jit_* (small tensor ops)"
    m = re.match(r"([a-z0-9]+(?:_ops)?)_L(\d+)_split\d+_fwd", name)
    return f"{m.group(1)}_L{m.group(2)}" if m else name


def steps_of(rows):
    """Split one window's programs into decode steps; returns (steps without the first, verify program names)."""
    after = collections.defaultdict(collections.Counter)
    for p, r in zip(rows, rows[1:]):
        if r[2].startswith("unquant"):
            after[r[2]][p[2].split("_")[0]] += 1
    verify = {n for n, c in after.items() if c.most_common(1)[0][0] == "dflash2"}

    def kind(name):
        if name in verify:
            return "verify module (megakernel)"
        if name.startswith("unquant"):
            return "draft forward"
        return family(name)

    steps, cur = [], None
    for r in rows:
        if cur is None:
            cur = dict(progs=[], idle=0.0)
        cur["progs"].append(r)
        cur["idle"] += r[4]
        if r[2] in verify:
            cur["t1"], cur["verify"], cur["vname"] = r[1], r[3], r[2]
            steps.append(cur)
            cur = None
    for p, s in zip(steps, steps[1:]):
        s["period"] = 1000 * (s["t1"] - p["t1"])
        s["by"] = collections.defaultdict(float)
        for r in s["progs"]:
            s["by"][kind(r[2])] += r[3]
    return steps[1:], verify


def all_devices(paths, min_ms):
    """Every device of a window: the step's first programs that took at least min_ms, per device."""
    for path in paths:
        names = set()
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                m = re.search(r"\((\w+)\)Executables", line)
                if m:
                    names.add(m.group(1))
        t0 = None
        print(f"{path.split('/')[-1]}: {len(names)} devices (numbered in name order; two devices share a chip)")
        print(f"  {'device':>6s} {'first program queued, s':>23s} {'completed, s':>13s} {'took ms':>8s} {'draft forward completed, s':>27s} {'verify module completed, s':>27s}")
        for i, dev in enumerate(sorted(names)):
            rows, _ = timeline(read(path, dev))
            if t0 is None and rows:
                t0 = rows[0][1]
            for k, r in enumerate(rows):
                if r[2].startswith("spec_ops_L177") and r[3] >= min_ms and r[0] is not None:
                    later = rows[k + 1:]
                    draft = next((x for x in later if x[2].startswith("unquant")), None)
                    verify = next((x for x in later if x[2].startswith("unquant") and x is not draft), None)
                    print(f"  {i:6d} {r[0] - t0:23.3f} {r[1] - t0:13.3f} {r[3]:8.1f} {draft[1] - t0 if draft else float('nan'):27.3f} "
                          f"{verify[1] - t0 if verify else float('nan'):27.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev", help="device name as in the log lines, or `all` for the per-device table of long first programs")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--steps", action="store_true", help="print every step (one window only)")
    ap.add_argument("--gaps", type=int, default=10, help="largest idle gaps to print")
    ap.add_argument("--long", type=int, default=10, help="longest single programs to print")
    ap.add_argument("--min-step-ms", type=float, default=0.0, help="with --steps, print only steps at least this long")
    ap.add_argument("--programs", type=int, default=99, help="print only the N verify programs with most steps")
    a = ap.parse_args()
    if a.dev == "all":
        all_devices(a.paths, 20.0)
        return
    body, rows_all, span, busy, resyncs, nlines = [], [], 0.0, 0.0, 0, 0
    for path in a.paths:
        ev = read(path, a.dev)
        rows, rs = timeline(ev)
        nlines += len(ev)
        if len(rows) < 3:
            continue
        resyncs += rs
        span += rows[-1][1] - rows[0][1]
        busy += sum(r[3] for r in rows[1:]) / 1000
        st_, _ = steps_of(rows)
        body += st_
        rows_all += [r + (path,) for r in rows[1:]]
    if not rows_all:
        raise SystemExit("no paired programs for this device")
    print(f"one device: {len(a.paths)} windows, {nlines} lines, {len(rows_all)} programs over {span:.2f} s; device busy {100 * busy / span:.1f}%, resyncs {resyncs}")
    if len(body) < 3:
        print("fewer than 3 steps")
        return
    per = [s["period"] for s in body]
    print(f"\nsteps: {len(body)}; period ms: p10 {pct(per, .1):.2f}, median {st.median(per):.2f}, mean {st.mean(per):.2f}, "
          f"p90 {pct(per, .9):.2f}, p99 {pct(per, .99):.2f}, max {max(per):.2f}")
    names = collections.Counter(s["vname"] for s in body)
    keep = {n for n, _ in names.most_common(a.programs)}
    print("verify programs (steps, megakernel module median ms): "
          + ", ".join(f"{n.split('_')[2]} {c} {st.median(s['verify'] for s in body if s['vname'] == n):.2f}"
                      for n, c in sorted(names.items(), key=lambda kv: st.median(s["verify"] for s in body if s["vname"] == kv[0]))))
    for n, c in sorted(names.items(), key=lambda kv: st.median(s["verify"] for s in body if s["vname"] == kv[0])):
        v = [s for s in body if s["vname"] == n]
        if len(v) < 20 or n not in keep:
            continue
        kinds = sorted({k for s in v for k in s["by"]}, key=lambda k: -st.mean(s["by"].get(k, 0.0) for s in v))
        pv = [s["period"] for s in v]
        print(f"\nverify program {n}: {len(v)} steps; period p10 {pct(pv, .1):.2f}, median {st.median(pv):.2f}, mean {st.mean(pv):.2f}, "
              f"p90 {pct(pv, .9):.2f}, p99 {pct(pv, .99):.2f}, max {max(pv):.2f}")
        print(f"  {'part':34s} {'median ms':>9s} {'mean ms':>8s} {'share of mean':>13s} {'p90 ms':>8s} {'max ms':>8s}")
        tot = st.mean(pv)
        for k in kinds:
            x = [s["by"].get(k, 0.0) for s in v]
            if st.mean(x) < 0.005:
                continue
            print(f"  {k:34s} {st.median(x):9.3f} {st.mean(x):8.3f} {100 * st.mean(x) / tot:12.1f}% {pct(x, .9):8.3f} {max(x):8.3f}")
        x = [s["idle"] for s in v]
        print(f"  {'device idle (nothing queued)':34s} {st.median(x):9.3f} {st.mean(x):8.3f} {100 * st.mean(x) / tot:12.1f}% {pct(x, .9):8.3f} {max(x):8.3f}")
        # time of programs far over their own median: waits, not compute
        med = {}
        for s_ in v:
            for r in s_["progs"]:
                med.setdefault(r[2], []).append(r[3])
        med = {k: st.median(x) for k, x in med.items()}
        waits = [(r[3] - med[r[2]], r[2]) for s_ in v for r in s_["progs"] if r[3] > 5 * med[r[2]] + 2.0]
        wsum = sum(w for w, _ in waits)
        print(f"  of which programs over 5x their median plus 2 ms: {len(waits)} programs, {wsum / len(v):.3f} ms per step "
              f"({100 * wsum / len(v) / tot:.1f}%); by program: "
              + ", ".join(f"{k} x{c}" for k, c in collections.Counter(family(n_) if not n_.startswith('unquant') else n_ for _, n_ in waits).most_common(4)))
    if a.steps:
        print("\n  period  verify   other    idle  programs  verify program")
        for s in body:
            if s["period"] >= a.min_step_ms:
                other = sum(r[3] for r in s["progs"]) - s["verify"]
                print(f"  {s['period']:8.2f} {s['verify']:7.2f} {other:7.2f} {s['idle']:7.2f} {len(s['progs']):9d}  {s['vname']}")
    longest = sorted(rows_all, key=lambda r: -r[3])[:a.long]
    typical = {n: st.median(r[3] for r in rows_all if r[2] == n) for n in {r[2] for r in longest}}
    print("\nlongest single programs (ms; the program's median; in flight after; window)")
    for r in longest:
        print(f"  {r[3]:9.2f}  {r[2]:30s} median {typical[r[2]]:7.3f}  in flight {r[5]:2d}  {r[6].split('/')[-1]}")
    # batch changes: the small programs between a verify module and the next step's first program
    kinds = collections.defaultdict(lambda: dict(n=0, idle=0.0, waits=0, wait_ms=0.0))
    i = 0
    while i < len(rows_all):
        r = rows_all[i]
        if not r[2].startswith("spec_ops_L177"):
            i += 1
            continue
        j, names, idle = i - 1, [], r[4]
        while j >= 0 and rows_all[j][6] == r[6] and (rows_all[j][2].startswith(("tt_jit", "spec_ops_L102", "spec_ops_L940"))):
            names.append(rows_all[j][2])
            idle += rows_all[j][4]
            j -= 1
        if "tt_jit_zeros" in names:
            k = "admission (new rows built)"
        elif "tt_jit_index_copy" in names or "tt_jit_index" in names:
            k = "departure (rows re-indexed)"
        else:
            k = "no change"
        d = kinds[k]
        d["n"] += 1
        d["idle"] += idle
        if r[3] > 20:
            d["waits"] += 1
            d["wait_ms"] += r[3]
        i += 1
    print(f"\nsteps by what happened to the batch before them ({span:.0f} s sampled)")
    print(f"  {'':28s} {'steps':>6s} {'per s':>6s} {'device idle before, mean ms':>28s} {'first program over 20 ms':>25s} {'mean of those, ms':>18s} {'lost, % of time':>16s}")
    for k in ("admission (new rows built)", "departure (rows re-indexed)", "no change"):
        d = kinds.get(k)
        if not d:
            continue
        lost = (d["idle"] + d["wait_ms"]) / 1000 / span
        print(f"  {k:28s} {d['n']:6d} {d['n'] / span:6.2f} {d['idle'] / d['n']:28.2f} {d['waits']:10d} ({100 * d['waits'] / d['n']:4.1f}%)        "
              f"{d['wait_ms'] / max(1, d['waits']):18.0f} {100 * lost:15.1f}%")
    gaps = sorted(((r[4], i) for i, r in enumerate(rows_all) if r[4] > 0.05), reverse=True)
    if gaps:
        tot_idle = sum(g for g, _ in gaps)
        print(f"\nidle gaps over 0.05 ms: {len(gaps)}, {tot_idle / 1000:.2f} s in total ({100 * tot_idle / 1000 / span:.1f}% of the time); "
              f"over 5 ms: {sum(1 for g, _ in gaps if g > 5)}, {sum(g for g, _ in gaps if g > 5) / 1000:.2f} s")
        trans = collections.defaultdict(lambda: [0, 0.0])
        for g, i in gaps:
            if i and g > 5:
                k = (family(rows_all[i - 1][2]) if not rows_all[i - 1][2].startswith("tt_jit") else rows_all[i - 1][2]) + " -> " + \
                    (family(rows_all[i][2]) if not rows_all[i][2].startswith("tt_jit") else rows_all[i][2])
                trans[k][0] += 1
                trans[k][1] += g
        print("idle gaps over 5 ms by what ran before and after (count, total ms, mean ms):")
        for k, (c, t) in sorted(trans.items(), key=lambda kv: -kv[1][1])[:a.gaps]:
            print(f"  {c:5d} {t:9.1f} {t / c:7.1f}  {k}")


if __name__ == "__main__":
    main()
