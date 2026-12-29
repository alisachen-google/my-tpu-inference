"""Compare the time between target launches with and without prefill.

Input alternates first_track.py events and load_programs.py one-second
observations. Give the unified pair first followed by each decode worker.
Uses the build-specific program and split labels verified for Dec 29.
"""

import argparse
import collections
import json
import statistics as st
from pathlib import Path
from load_programs import read_events


def cycles(events, unified):
    prev = None
    out = collections.defaultdict(list)
    draft = spec = prefill = other = drafts = 0
    for t, name, us in events:
        is_model = name.startswith("ops_L1933_split" if unified else "unquant_")
        if is_model:
            k = int(name.split("split")[1].split("_")[0])
            if unified and k >= 17:
                prefill += us
                continue
            sec = int(t / 1e6) % 86400
            if prev:
                t0, s0, k0, duration = prev
                if sec == s0 and k == k0 and drafts == 1:
                    total = t - t0
                    gap = total - duration - draft - spec - prefill - other
                    out[sec].append(
                        (k, duration, draft, spec, other, gap, prefill, total)
                    )
            prev = t, sec, k, us
            draft = spec = prefill = other = drafts = 0
        elif name.startswith("ops_L483_split" if unified else "dflash_draft_worker_"):
            draft += us
            drafts += 1
        elif name.startswith("spec_ops_" if unified else "block_spec_worker_"):
            spec += us
        else:
            other += us
    return out


def load(pair, unified):
    rows = json.loads(Path(pair[1]).read_bytes())
    d = cycles(read_events(pair[0]), unified)
    out = []
    for row in rows:
        sec, run, nt, nunique, split, purity, n, has_p, *rest = row
        bs = round(run)
        if not (1 <= bs <= 12 and nt > 0 and n >= 30 and nunique == 1 and purity == 1):
            continue
        if split != (bs + 1 if unified else 2 * bs + 1):
            continue
        matching = [v[1:] for v in d.get(sec, ()) if v[0] == split]
        if len(matching) >= 28:
            out.append((bs, nt, rest[-1], matching))
    return out


def group(rows, unit, obs, low, high, clean):
    groups = collections.defaultdict(list)
    for bs, nt, m, samples in rows:
        if m < obs or not low <= bs <= high:
            continue
        keep = [x for x in samples if not (clean and x[-2])]
        if len(keep) < 25:
            continue
        means = [st.fmean(w) / 1e3 for w in zip(*keep)]
        frac = sum(x[-2] > 0 for x in keep) / len(keep)
        groups[bs, int(nt / unit)].append((bs, nt / 1e6, *means, frac))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", nargs="+")
    p.add_argument("--low", type=int, default=6)
    p.add_argument("--high", type=int, default=6)
    args = p.parse_args()
    assert len(args.pair) % 2 == 0 and len(args.pair) >= 4
    a = load(args.pair[:2], True)
    b = []
    for i in range(2, len(args.pair), 2):
        b.extend(load(args.pair[i : i + 2], False))
    print(
        "unit obs continuous seconds | rows million_tokens main draft spec other gap prefill cycle interrupted_fraction"
    )
    for unit in (131072, 262144, 524288):
        for obs in (2, 1):
            for clean in (False, True):
                aa, bb = [
                    group(rows, unit, obs, args.low, args.high, clean)
                    for rows in [a, b]
                ]
                keys = sorted(set(aa) & set(bb))
                w = {k: min(len(aa[k]), len(bb[k])) for k in keys}
                total = sum(w.values())
                if not total:
                    continue
                print(unit, obs, int(clean), total, end="")
                for g in (aa, bb):
                    agg = {k: [st.fmean(z) for z in zip(*g[k])] for k in keys}
                    print(
                        " |",
                        *(
                            round(sum(w[k] * agg[k][i] for k in keys) / total, 5)
                            for i in range(10)
                        ),
                        end="",
                    )
                print()


if __name__ == "__main__":
    main()
