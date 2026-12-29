"""Compare steady six-row decode cycles at similar context and transfer depth."""

import argparse, collections, json, statistics as st
from pathlib import Path
from compare_decodes import queues
from paired_cycles import cycles, read_events


def read(events, seconds, log):
    loads = queues(log)
    raw = cycles(read_events(events), False)
    for sec, run, nt, distinct, split, purity, count, _, *rest in json.loads(
        Path(seconds).read_bytes()
    ):
        if (
            nt <= 0
            or run != 6
            or distinct != 1
            or purity != 1
            or count < 30
            or split != 13
        ):
            continue
        if rest[-1] < 2 or len(loads[sec]) != rest[-1]:
            continue
        rows = [r[1:] for r in raw[sec] if r[0] == split]
        if len(rows) < 28:
            continue
        tr = st.fmean(r[2] for r in loads[sec])
        values = [st.fmean(z) / 1000 for z in zip(*rows)]
        for idx in [0, 1, 4, 6]:
            vals = sorted(r[idx] / 1000 for r in rows)
            values.extend(
                (
                    st.median(vals),
                    vals[int(0.9 * len(vals))],
                    st.fmean(v >= 1 for v in vals),
                )
            )
        for test in [lambda x: x[-1] >= 12000, lambda x: x[-1] < 12000]:
            values.extend(
                st.fmean((r[i] / 1000 if test(r) else 0) for r in rows)
                for i in [0, 1, 2, 4, 6]
            )
            values.append(st.fmean(test(r) for r in rows))
        yield (sec, int(nt / 262144), round(tr), tr, *values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs=12)
    a = p.parse_args()
    data = [list(read(*a.files[i : i + 3])) for i in range(0, 12, 3)]
    for label, filt in [
        ("all", lambda r: True),
        ("none", lambda r: r[3] == 0),
        ("some", lambda r: r[3] > 0),
        ("busy", lambda r: r[3] >= 4),
    ]:
        gs = []
        for arm in (data[:2], data[2:]):
            g = collections.defaultdict(list)
            for seq in arm:
                for r in seq:
                    if filt(r):
                        g[r[1:3]].append(r[4:])
            gs.append(g)
        w = {k: min(len(g[k]) for g in gs) for k in gs[0].keys() & gs[1].keys()}
        if not w:
            continue
        for g in gs:
            avg = {k: [st.fmean(v) for v in zip(*g[k])] for k in w}
            out = [
                sum(w[k] * avg[k][i] for k in w) / sum(w.values()) for i in range(31)
            ]
            print(
                label,
                sum(w.values()),
                "main,draft,gap,step,main_p50,p90,draft_p50,p90,ge1,step_p50,p90",
                *(round(out[i], 4) for i in (0, 1, 4, 6, 7, 8, 10, 11, 12, 16, 17)),
                "slow",
                *(
                    round(out[i] / out[24], 4) if out[24] else None
                    for i in range(19, 24)
                ),
                round(out[24], 5),
            )


if __name__ == "__main__":
    main()
