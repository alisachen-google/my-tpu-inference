"""Measure local prefill interruptions in peer BF16/FP8 Muse traces.

First TC0 only. Pass a name, UTC bounds in NAME.collect.txt and two or three
D logs. For speed cache each log from gzip -dc | LC_ALL=C grep -aF
-e '0x0x0_TC0)Executables' -e ' TP0 ' to NAME.decode[2].tc in the
--tracks directory. Match whole seconds of batch samples. Build-specific
cycle boundaries here are successive ops_L1933 completions. The gap
across a local call includes all dependencies and scheduling overhead.
"""

from collections import Counter, defaultdict
import argparse
from pathlib import Path
from statistics import fmean, median
import re
from decoder_gaps import EXE, BATCH, sec

MAIN = re.compile(rb"ops_L1933_split(\d+)_fwd")
PREF = re.compile(rb"muse_spark_L244_split(\d+)_fwd")
NEW = re.compile(rb"#new-token: (\d+).*?#cached-token: (\d+).*?#running-req: (\d+)")
FULL = re.compile(rb"#full token: (\d+)")


def read(name, track, lo, hi):
    loads = defaultdict(list)
    out = []
    rows = []
    labels = defaultdict(set)
    prev = None
    last = None
    gaps = Counter()
    seen = []
    for line in open(track, "rb"):
        if b" TP0 " in line[:55] and line.startswith(b"[20"):
            t = sec(line[12:20])
            if lo <= t < hi:
                if b"Prefill batch," in line and (m := NEW.search(line)):
                    rows.append(tuple(map(int, m.groups())))
                if (m := BATCH.search(line)) and (f := FULL.search(line)):
                    loads[t].append((*map(int, m.groups()), int(f[1])))
            continue
        if b"0x0x0_TC0)Executables" not in line or not (m := EXE.match(line)):
            continue
        t = sec(m[1])
        if not lo <= t < hi:
            continue
        tm = t * 1e6 + int(m[2])
        if m[3] == b"Start":
            if int(m[5]) != 1:
                continue
            cat = "empty"
        else:
            lab = m[4] or b""
            main = MAIN.fullmatch(lab)
            if main:
                cat = "main"
            elif q := PREF.fullmatch(lab):
                seen.append(int(q[1]))
                cat = "local"
            elif lab.startswith(b"ops_L483_"):
                cat = "draft"
            else:
                cat = "rest"
        if last is not None:
            gaps[cat] += (tm - last) / 1000
        last = tm
        if cat == "main":
            bs = int(main[1])
            labels[t].add(bs)
            if prev:
                before, old = prev
                elapsed = (tm - before) / 1000
                assert abs(sum(gaps.values()) - elapsed) < 1e-5
                out.append((old, bs, elapsed, tuple(seen), gaps, t))
            prev = (tm, bs)
            seen = []
            gaps = Counter()
    # The compiler can shift every split ID when a graph changes. Require
    # independent agreement with the rank-zero batch logs on each host.
    offsets = Counter(
        next(iter(labels[t])) - obs[0][0]
        for t, obs in loads.items()
        if len(obs) >= 2 and len(labels[t]) == 1 and len({r[0] for r in obs}) == 1
    )
    if not offsets or offsets.most_common(1)[0][1] < max(10, 0.95 * offsets.total()):
        raise ValueError(f"Insufficient batch evidence on {track.name} {offsets}")
    offset = offsets.most_common(1)[0][0]
    print(track.name, "split minus rows by stable second", dict(offsets))
    out = [(a - offset, b - offset, *other) for a, b, *other in out]
    if any(min(a, b) < 1 for a, b, *_ in out):
        raise ValueError(f"Unexplained target ID on {track.name}")
    print(
        name,
        track.name,
        "cycles",
        len(out),
        "P logs",
        len(rows),
        "P forward count",
        sum(len(x[3]) for x in out),
        "P logs by running",
        dict(sorted(Counter(x[2] for x in rows).items())),
    )
    clean = []
    for old, bs, elapsed, seen, gaps, t in out:
        if old != bs or seen or len(loads[t]) < 2:
            continue
        if any(r[0] != bs for r in loads[t]):
            continue
        key = (bs, int(fmean(r[2] for r in loads[t]) // 262144))
        clean.append((key, [elapsed, gaps["main"], gaps["draft"], gaps["empty"]]))
    return out, clean


def run(name, tracks, root):
    lo, hi = map(sec, (root / (name + ".collect.txt")).read_text().split()[2:5:2])
    assert lo < hi
    rows = []
    bins = defaultdict(list)
    files = sorted(tracks.glob(name + ".decode*.tc"))
    assert len(files) in (2, 3)
    for file in files:
        parts, clean = read(name, file, lo, hi)
        rows.extend(parts)
        for key, val in clean:
            bins[key].append(val)
    print("all ms per cycle", round(fmean(q[2] for q in rows), 3))
    print(
        "count, mean preceding rows, elapsed, median, main, draft, local, empty, rest ms, sum wall s"
    )
    for desc, sel in [
        ("normal", lambda x: not x[3]),
        ("local", lambda x: x[3]),
        ("1k", lambda x: x[3] == (8,)),
        ("2k", lambda x: x[3] == (9,)),
        ("local 4+", lambda x: x[3] and x[0] >= 4),
        ("six", lambda x: not x[3] and x[0] == x[1] == 6),
    ]:
        cut = [x for x in rows if sel(x)]
        if cut:
            print(
                desc,
                len(cut),
                *(
                    round(q, 3)
                    for q in [
                        fmean(x[0] for x in cut),
                        fmean(x[2] for x in cut),
                        median(x[2] for x in cut),
                        *(
                            fmean(x[4][k] for x in cut)
                            for k in ("main", "draft", "local", "empty", "rest")
                        ),
                        sum(x[2] for x in cut) / 1000,
                    ]
                ),
            )
    return bins


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs=2)
    p.add_argument("--tracks", type=Path, default=Path("."))
    p.add_argument("--root", type=Path, default=Path("stall"))
    args = p.parse_args()
    a, b = [run(n, args.tracks, args.root) for n in args.names]
    weights = {k: min(len(a[k]), len(b[k])) for k in a.keys() & b.keys() if k[0] == 6}
    w = sum(weights.values())
    print("balanced 6-row clean cycles by 256K contexts", w)
    if not w:
        raise SystemExit("No common six-row support")
    for bins in [a, b]:
        print(
            *(
                round(
                    sum(fmean(x[i] for x in bins[k]) * v for k, v in weights.items())
                    / w,
                    3,
                )
                for i in range(4)
            )
        )
