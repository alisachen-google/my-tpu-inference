"""Link assigned D queues to the waits before the first PP0 scheduling event.

Use the strict room logs, the previously joined recomputation records and the
same D worker prefixes as rank_queue29. Only use whole seconds strictly after
PP0 observed a decoder and before the first uniquely linked PP0 diagnostic.
Requests under the diagnostic threshold contribute zero. We cannot observe
individual Python poll calls or their runtime in this trace.
"""

import argparse
import re
from pathlib import Path

import numpy as np

from admit_wait29 import join_diagnostics
from rank_queue29 import VARS, data


def occupancy(name, root):
    turns, table, join, degrees = join_diagnostics(name, root)
    folder = root / "ex29-final-events" / name
    roles = {}
    for i in range(2):
        f = folder / (name + "-decode-" + str(i) + "-0.part")
        for rid in re.findall(rb"ev=store_offer room=(\d+)", f.read_bytes()):
            if rid != b"0":
                assert roles.setdefault(rid.decode(), i) == i
    n = np.zeros((2, 86400, 2), dtype=np.int32)
    matched = covered = 0
    for k, q in turns.items():
        if len(join[k]) != 1 or degrees[join[k][0][0]] != 1:
            continue
        _, r = table[q.start]
        x = r["bootstrap"]
        if x.get("decode_known") != "1":
            continue
        boot = int(x["time"] % 86400) + 1
        _, scheduled, wait, _ = join[k][0]
        # Restrict to the interior of both timing estimates.
        first = max(boot, int(np.ceil(scheduled + 1 - wait)))
        end = int(scheduled)
        matched += 1
        if first >= end:
            continue
        covered += 1
        z = n[roles[x["room"]], first:end]
        z[:, 0] += 1
        if q.new >= 65536:
            z[:, 1] += 1
    print(
        name,
        "records with decoder, spanning at least a whole second",
        matched,
        covered,
        "request-seconds, >=64K",
        *n.sum((0, 1)),
    )
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("root", type=Path)
    p.add_argument("logs", nargs=2)
    p.add_argument("--window", type=int, nargs=2, required=True)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    n = occupancy(args.name, args.root)
    i = VARS.index
    print(
        "by D, row range, seconds, transfers, waiting, waiting large, ratio, zeros, #over, wait, draft, cycle"
    )
    groups = []
    for d, role in enumerate(("decode", "decode2")):
        x = data(args.name + "." + role, args.logs[d], args.cache)
        s = x[:, i("sec")].astype(int)
        obs = n[d, s]
        groups.append(np.column_stack((x, obs)))
    for d, x in enumerate([*groups, np.vstack(groups)]):
        for low, high in [(1, 3), (4, 6), (6, 10), (1, 12)]:
            keep = (
                (x[:, 0] >= args.window[0])
                & (x[:, 0] < args.window[1])
                & (x[:, 3] >= 2)
                & (x[:, 1] >= low)
                & (x[:, 1] <= high)
            )
            y = x[keep]
            if not len(y):
                continue
            t = y[:, i("tr")]
            w = y[:, -2]
            vals = [
                np.mean(t),
                np.mean(w),
                np.mean(y[:, -1]),
                w.sum() / t.sum() if t.sum() else 0,
                np.mean(w == 0),
                np.sum(w > y[:, i("maxtr")]),
                *[np.mean(y[:, i(k)]) for k in ("wait", "draft_resid", "last_cycle")],
            ]
            print(d, low, high, len(y), *(round(v, 4) for v in vals))


if __name__ == "__main__":
    main()
