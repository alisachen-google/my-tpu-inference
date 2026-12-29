"""Measure non-overlapping PP0 service gaps and visible PP7 dependencies.

For PP8 depth five, 12 slots precede return processing. Restrict to
successive timed steps. The queue, bootstrap and pending counts belong to
the older step's log. They are snapshots and do not prove readiness.
"""

from collections import defaultdict
from bisect import bisect_right
import sys
from ppstep_lib import load_runs, fwd_list
from trip29 import ORDER


def rows(name, depth=12):
    tracks = load_runs(name + ".runs.tsv")
    fw = [fwd_list(tracks[t]) for t in ORDER]
    cut = min(map(len, fw))
    fw = [v[-cut:] for v in fw]
    lookup = {round(q[0], 6): i for i, q in enumerate(fw[0])}
    tails = [x[2] for x in fw[-1]]
    prev = None
    for l in open(name + ".steps"):
        x = l.split()
        k = lookup[float(x[0])]
        u = fw[0][k]
        assert all(
            abs(1000 * (v[k][2] - v[k][1]) - float(x[12 + i])) < 0.012
            for i, v in enumerate(fw)
        )
        if prev is not None and k == prev[0] + 1:
            pp, y = prev
            begin = fw[0][pp][2]
            end = u[1]
            assert end >= begin
            exposed = max(0, u[0] - begin)
            ring = k - bisect_right(tails, begin)
            residual = k - bisect_right(tails, end)
            finish = tails[k - depth]
            pending = max(0, min(finish, end) - begin)
            history = [q[3] for q in fw[0][k - 7 : k]]
            yield dict(
                slot=ring,
                residual=residual,
                hist=max(history),
                bucket=int(y[9]) // 1024,
                queue=int(y[5]),
                boot=int(y[7]),
                todo=int(y[6]),
                host=int(y[4]),
                post=int(x[4]),
                tokens=int(y[2]),
                rows=int(y[1]),
                begin=begin,
                end=end,
                gap=end - begin,
                host_gap=exposed,
                tail=pending,
                svc=begin - fw[0][pp][1],
            )
        prev = k, x


def main(name):
    r = list(rows(name))
    print(name, "N, svc, gap, no launch, PP7 not done, gaps ending empty")

    def stats(sub):
        z = list(sub)
        if not z:
            return []
        return [
            len(z),
            *(
                round(sum(x[k] for x in z), 2)
                for k in ("svc", "gap", "host_gap", "tail")
            ),
            round(sum(x["gap"] for x in z if x["residual"] == 0), 2),
        ]

    print("total", *stats(r))
    for key, f in [
        ("slot", lambda x: (x["slot"] // 3) * 3),
        ("wait", lambda x: (x["queue"] > 0, x["todo"] > 0)),
        ("busy", lambda x: (x["queue"] >= 4, x["boot"] > 0)),
        ("work", lambda x: (x["queue"] + x["todo"] > 0, x["post"] >= 131072)),
        ("hop", lambda x: (x["bucket"] == 1, x["hist"] >= 5)),
    ]:
        gr = defaultdict(list)
        for x in r:
            gr[f(x)].append(x)
        for k, v in sorted(gr.items()):
            print(key, k, *stats(v))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
