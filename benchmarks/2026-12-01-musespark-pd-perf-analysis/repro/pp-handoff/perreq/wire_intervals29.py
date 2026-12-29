"""Account for PP8 handoff dependencies in TPU program intervals.

Use .runs.tsv and .steps in trip29 format. Each interior stage has two
outgoing wire multiplies after each forward and two incoming multiplies
before the next one. PP0 only sends and PP7 only receives. This assumes
the buffered Muse transport with two buffers of reshaped rows. Never
interpret the PJRT intervals as kernel time alone.
"""

from collections import Counter
import sys
from ppstep_lib import is_fwd, load_runs
from trip29 import ORDER


def summarize(n):
    limits = list(open(n + ".steps"))
    lo, hi = (float(limits[i].split()[0]) for i in (0, -1))
    r = load_runs(n + ".runs.tsv")
    fw = [[i for i, q in enumerate(r[t]) if is_fwd(q[-1])] for t in ORDER]
    print(
        n,
        "PP rank, aligned, excluded, send, receive, receive before and after upstream forward end, after both ready, residual until launch (s)",
    )
    for rank, tag in enumerate(ORDER):
        total = Counter()
        data = r[tag]
        count = bad = 0
        for k in range(1 - min(map(len, fw)), 0):
            a, b, c, _ = data[fw[rank][k]]
            if not lo <= a <= hi:
                continue
            previous = data[fw[rank][k - 1]][2]
            out = [q for q in data[fw[rank][k - 1] + 1 : fw[rank][k]] if q[-1] == "mul"]
            if len(out) != (2 if rank in (0, 7) else 4):
                bad += 1
                continue
            count += 1
            if rank < 7:
                total["sent"] += sum(q[2] - q[1] for q in out[:2])
            if rank == 0:
                continue
            parent = r[ORDER[rank - 1]][fw[rank - 1][k]][2]
            ready = max(parent, previous)
            for _, s, e, _ in out[-2:]:
                total["received"] += e - s
                total["before"] += max(0, min(e, parent) - s)
                total["after"] += max(0, e - max(parent, s))
            total["ready"] += max(0, b - ready)
            total["launch"] += max(0, a - ready)
        assert abs(total["before"] + total["after"] - total["received"]) < 1e-4
        print(
            rank,
            count,
            bad,
            *(
                round(total[k], 2)
                for k in ("sent", "received", "before", "after", "ready", "launch")
            ),
        )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        summarize(n)
