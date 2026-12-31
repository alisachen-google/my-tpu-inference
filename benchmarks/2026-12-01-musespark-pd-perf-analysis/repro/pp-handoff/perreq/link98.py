"""Relate simulated page differences to measured PP work and D steps.

Match by decode, first and last token clocks and sequence lengths. Verify
the original received count before attributing traffic. The sensitivity
holds other streams fixed and only considers measured large receipts that
drop below 512 pages, when a baseline replay also allocated precisely what
the server transferred. No penalty for new large events is included.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from arrival_exposure69 import project
from arrival_pair69 import eligible
from stream_visibility68 import read


def align(rows, groups):
    ix = defaultdict(list)
    for j, t in enumerate(rows):
        ix[(int(t[3]), int(t[5]), int(t[12]))].append(j)
    pairs = []
    seen = set()
    dropped = 0
    for rid, (_, items) in enumerate(groups):
        for i, (_, first, end, p, o, actual, _) in enumerate(items):
            found = [
                j for j in ix[rid, p, o] if abs(rows[j, 2] - end / 1e6 % 86400) < 2e-6
            ]
            if not found:
                dropped += 1
                continue
            assert len(found) == 1
            j = found[0]
            assert j not in seen and rows[j, 10] == actual
            assert abs(rows[j, 1] - first / 1e6 % 86400) < 0.01
            seen.add(j)
            pairs.append((j, rid, i))
    assert len(seen) == len(rows)
    return pairs, dropped


def report(rows, cyc, release, rates, groups, cur):
    pairs, dropped = align(rows, groups)

    def vec(label):
        return np.array([cur[label, d]["pages"][i] for j, d, i in sorted(pairs)])

    base = vec("16")
    actual = rows[:, 10].astype(int)
    total = (rows[:, 5].astype(int) + 255) // 256
    hot = np.floor((rows[:, 6] + rows[:, 7]) / 256).astype(int)
    slow = eligible(rows, release)
    for label in ("32", "64", "wide", "combined", "measured32", "repriced64"):
        if (label, 0) not in cur:
            continue
        b = vec(label)
        delta = base - b
        assert np.all(b <= total) and np.all(base <= total)
        exact = base == actual
        a_hot = np.maximum(0, hot - (total - base))
        b_hot = np.maximum(0, hot - (total - b))
        ok = exact & (actual >= 512) & (b < 512)
        up = exact & (actual < 512) & (b >= 512)
        r = rows.copy()
        r[~ok, 10] = 0
        trial = project(r, cyc, release, rates)
        fallback = trial["p90"]
        out = dict(
            label=label,
            rows=len(base),
            dropped=dropped,
            base=int(base.sum()),
            actual=int(actual.sum()),
            incoming=int(b.sum()),
            saved=int(delta.sum()),
            hot_saved=int((a_hot - b_hot).sum()),
            exact_saved=int(delta[exact].sum()),
            fewer=int((delta > 0).sum()),
            more=int((delta < 0).sum()),
            fewer_pages=int(delta[delta > 0].sum()),
            more_pages=int(-delta[delta < 0].sum()),
            heavy=[int((v >= 256).sum()) for v in (base, b)],
            very_heavy=[int((v >= 512).sum()) for v in (base, b)],
            falls=int(ok.sum()),
            rises=int(up.sum()),
            clean_additions=int((slow & up).sum()),
            clean_removals=trial["events"],
            steps=trial["steps"],
            affected=trial["affected"],
            exposed_slow=trial["touched_tail"],
            tail=trial["all_tail"],
            p90=fallback,
        )
        yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("counts", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("clock", type=Path)
    p.add_argument("client", type=Path)
    args = p.parse_args()
    items = defaultdict(dict)
    for line in args.counts.open():
        obj = json.loads(line)
        k = (obj["shape"], obj["worker"])
        assert k not in items[obj["run"]]
        items[obj["run"]][k] = obj
    for name, cur in sorted(items.items()):
        z = np.load(args.clock / (name + ".69.npz"))
        rates = [x[2] for x in read(args.client / (name + ".jsonl"))]
        cyc = np.load(args.cache / (name + ".stable.npy"))
        groups = json.loads((args.counts.parent / (name + ".d98")).read_bytes())
        for item in report(z["rows"], cyc, z["releases"], rates, groups, cur):
            print(json.dumps(dict(run=name, **item)), flush=True)
