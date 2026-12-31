"""Join 1P2D host backups with same-worker full-batch decode cycles.
Use pp_backup_index.py on the CRI archive first. Run from the directory
containing stall/ and perreq/. The routes folder has NAME/router.log.
--margin is discarded at both ends of each host event. Transfer counts
come from the last TP0 report. These are associations, not DMA spans.
The context proxy sums known client prompt lengths during the timed
generation intervals on that decoder. Decoded tokens are excluded.
"""

from collections import defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

from pp_transfer_intervals import select, summarize
from phase_tail30 import route_index
from target_mix import extract, p90
from turn_eviction import routes


def profile(name, folder):
    source = Path("perreq", name + ".jsonl")
    turns, dropped = extract(source)
    digest = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not dropped and not digest["output_error"] and len(turns) == digest["good"]
    assert abs(p90(list(turns.values())) - digest["p90"]) < 0.011
    midnight = min(t.start for t in turns.values()) // 86400 * 86400
    assert max(t.end for t in turns.values()) <= midnight + 86400
    order = routes(source, folder / name / "router.log")
    roles = route_index(folder / name)
    result = defaultdict(list)
    for t in turns.values():
        r = order.get(t.start)
        if r and t.end > t.start + t.ttft:
            result[roles[r["decision"]]].append(
                (t.start - midnight + t.ttft, t.end - midnight, t.prompt)
            )
    assert set(result) == {0, 1}
    return result


def intervals(times, starts, stops, weights=None):
    if len(starts) == 0:
        return np.zeros(len(times))
    assert np.all(starts < stops)

    def cumulative(values):
        order = np.argsort(values)
        indices = np.searchsorted(values[order], times, "right")
        if weights is None:
            return indices
        return np.r_[0, np.cumsum(weights[order])][indices]

    return cumulative(starts) - cumulative(stops)


def trace(path):
    for line in path.read_text().splitlines():
        t, kind, key, sz, pages, stored, duration = line.split()
        yield (
            float(t),
            kind,
            int(key),
            int(sz),
            int(pages),
            int(stored),
            float(duration),
        )


def quant(x):
    return np.round(np.quantile(x, [0.1, 0.5, 0.9, 0.99]), 5).tolist() if len(x) else []


def join(a, name):
    clients = profile(name, a.routes)
    begin, done = {}, {}
    for t, kind, k, sz, _, st, dur in trace(a.index / (name + ".prefill-0.backups")):
        assert kind in ("push_begun", "push_done")
        dest = begin if kind == "push_begun" else done
        assert k not in dest
        dest[k] = (t, sz, st, dur)
    taken = set()
    result = []
    for worker in (0, 1):
        events = []
        omitted = 0
        for t, kind, k, sz, pages, st, _ in trace(
            a.index / (name + f".decode-{worker}.backups")
        ):
            assert kind == "store_push"
            if not st or k not in begin or k not in done or not done[k][2]:
                omitted += 1
                continue
            b, n, _, _ = begin[k]
            e, m, _, elapsed = done[k]
            assert sz == m == n and k not in taken
            taken.add(k)
            if b >= t or t > e + 0.02 or abs(e - b - elapsed) > 0.1:
                omitted += 1
                continue
            events.append((b, t, e, n, pages))
        b, t, e, n, pages = np.array(events).T
        observed = (t >= a.start) & (t < a.stop)
        print(
            "ack",
            worker,
            len(events),
            "excluded",
            omitted,
            "in-window",
            int(observed.sum()),
            "sec P-to-D",
            quant((t - b)[observed]),
            "D-to-P",
            quant((e - t)[observed]),
            "new pages",
            quant(pages[observed]),
        )
        for flag in (n >= 180000, pages >= 512, (pages >= 0) & (pages <= 16)):
            kept = observed & flag
            if kept.any():
                print(
                    "subset",
                    worker,
                    int(kept.sum()),
                    "length",
                    quant(n[kept]),
                    "pages",
                    quant(pages[kept]),
                    "P-to-D",
                    quant((t - b)[kept]),
                )
        stem = name + ".decode" + ("2" if worker else "")
        x = np.load(a.cache / (stem + ".cycle86.npy"), mmap_mode="r")
        q = np.load(a.cache / (stem + ".queue87.npy"))
        rows, _ = select(x, q, a.start, a.stop, a.cap, a.max_age, 100)
        stamp = rows[:, 0]
        left, right, length = np.array(clients[worker]).T
        stable = right - left > 2 * a.guard
        count = intervals(stamp, left[stable] + a.guard, right[stable] - a.guard)
        all_count = intervals(stamp, left - a.guard, right + a.guard)
        context = intervals(stamp, left, right, length)
        exact = (count == a.cap) & (all_count == a.cap)
        low = b + a.margin
        high = t - a.margin
        keep = low < high
        inside = intervals(stamp, low[keep], high[keep])
        outside = intervals(stamp, b - a.margin, t + a.margin)
        assert np.all(inside <= outside)
        print(
            "aligned",
            worker,
            int(exact.sum()),
            len(rows),
            "context",
            quant(context[exact]),
        )
        result.append(
            np.column_stack(
                [rows, inside, outside, context, np.full(len(stamp), worker)]
            )[exact]
        )
    return np.concatenate(result)


def summary(x):
    if not len(x):
        return []
    s = summarize(x, 4)
    return [
        *s,
        round(float(np.quantile(x[:, 1], 0.90)), 5),
        round(float(x[:, 9].mean())),
    ]


def matched(byq, depth, span, queue_width, time_width):
    """Equal stratum mix. Weight by the lesser cycle count in each bin."""
    group = np.column_stack(
        [
            byq[:, 10],
            byq[:, 9] // span,
            byq[:, 6] // queue_width,
            byq[:, 0] // time_width,
        ]
    )
    groups, codes = np.unique(group, axis=0, return_inverse=True)
    codes = codes.reshape(-1)
    masks = (byq[:, 8] == 0, byq[:, 7] >= depth)
    populations = np.array(
        [np.bincount(codes[mask], minlength=len(groups)) for mask in masks]
    )
    weight = populations.min(0)
    if not weight.any():
        return []
    output = []
    for mask, pop in zip(masks, populations):
        r = byq[mask]
        bins = codes[mask]
        weights = weight[bins] / pop[bins]
        assert np.isclose(weights.sum(), weight.sum())
        vals = np.column_stack(
            [
                r[:, 1],
                r[:, 4],
                r[:, 5],
                100 * (r[:, 5] > 4),
                r[:, 1] - r[:, 4] - r[:, 5],
                r[:, 9],
                r[:, 6],
            ]
        )
        output.append(np.average(vals, weights=weights, axis=0))
    return [
        int(weight.sum()),
        int((weight > 0).sum()),
        *[np.round(v, 5).tolist() for v in output],
        np.round(output[1] - output[0], 5).tolist(),
    ]


def analyze(a):
    for name in a.names:
        print(name, flush=True)
        z = join(a, name)
        for lower, upper in ((0, 1), (1, 4), (4, 8), (8, np.inf)):
            byq = z[(z[:, 6] >= lower) & (z[:, 6] < upper)]
            for tag, cond in [
                ("out", byq[:, 8] == 0),
                ("in", byq[:, 7] >= 1),
                ("in2", byq[:, 7] >= 2),
            ]:
                print(lower, tag, summary(byq[cond]))
            for depth in (1, 2):
                print(
                    lower,
                    "paired",
                    depth,
                    matched(byq, depth, a.bin, a.queue_bin, a.time_bin),
                )
        print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cache", "routes", "index"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--max-age", type=float, default=0.25)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--guard", type=float, default=0.025)
    p.add_argument("--bin", type=int, default=16384)
    p.add_argument("--queue-bin", type=int, default=2)
    p.add_argument("--time-bin", type=int, default=600)
    a = p.parse_args()
    if not (
        0 <= a.start < a.stop <= 86400
        and min(a.max_age, a.bin, a.queue_bin, a.time_bin, a.cap) > 0
        and min(a.margin, a.guard) >= 0
    ):
        p.error("invalid boundaries or widths")
    analyze(a)
