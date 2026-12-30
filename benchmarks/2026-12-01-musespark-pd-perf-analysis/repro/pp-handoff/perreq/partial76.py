"""How much extra P->D delivery is caused by evicting whole FULL leaves?

The replay keeps each request's lifetime, device, sharing and completion policy
fixed. It models no timing response, SWA state or cost of splitting a node.
"""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
import json
from pathlib import Path
from output_tail72 import client_lengths, extend, replay
from tree66 import Cache, CAP


def refine(data, max_size):
    """Pre-split large labels without changing any compressed tree topology."""
    sizes, rows = data
    sub = []
    concrete = []
    for size in sizes:
        before = len(concrete)
        n, extra = divmod(size, max_size)
        concrete.extend([max_size] * n)
        if extra:
            concrete.append(extra)
        sub.append(range(before, len(concrete)))
    out = []
    for start, end, limit, total, prompt, actual, path, bounds in rows:

        def offset(i):
            return sum(len(sub[t]) for t in path[:i])

        out.append(
            (
                start,
                end,
                offset(limit),
                total,
                offset(prompt),
                actual,
                [j for t in path for j in sub[t]],
                bounds,
            )
        )
    return concrete, out


class Partial(Cache):
    def __init__(self, *args, retain_threshold, minimum_free, **kwargs):
        super().__init__(*args, **kwargs)
        self.retain = retain_threshold
        self.minimum = minimum_free

    def trim(self, defer):
        assert not defer
        stats = self.stats
        stats["calls"] += 1
        while self.memory > self.cap:
            need = self.memory - self.cap
            v = min(
                (n for n in self.leaves if not n.pins),
                key=lambda n: n.last,
                default=None,
            )
            if not v:
                stats["overcommit"] += 1
                stats["peak_excess"] = max(stats["peak_excess"], need)
                break
            assert not v.children
            stats["victims"] += 1
            keep = v.size - max(self.minimum, need)
            if self.retain and keep >= self.retain:
                i = len(v.label)
                retained = v.size
                while retained > keep:
                    i -= 1
                    retained -= self.sizes[v.label[i]]
                if retained >= self.retain:
                    self.memory -= v.size - retained
                    v.label = v.label[:i]
                    v.size = retained
                    stats["splits"] += 1
                    stats["saved_on_split"] += retained
                    stats["overshoot"] += self.cap - self.memory
                    break
            self.memory -= v.size
            stats["overshoot"] += max(0, v.size - need)
            if v.size >= need + 256:
                stats["overshoot_ge256"] += 1
            del self.leaves[v]
            parent = v.parent
            del parent.children[v.label[0]]
            if not parent.children and parent is not self.root:
                self.leaves[parent] = None


def measure(groups, cap, threshold, minimum):
    factory = partial(Partial, retain_threshold=threshold, minimum_free=minimum)
    out = Counter()
    for g in groups:
        out.update(replay(g, cap, "minus", factory=factory))
    return out


def main():
    p = ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("client", type=Path)
    p.add_argument("--granularity", type=int, default=8)
    p.add_argument("--capacity", type=int, nargs="+", default=[CAP, 7658240, 8844544])
    args = p.parse_args()
    lengths = client_lengths(args.client)
    groups = [extend(g, lengths) for g in json.loads(args.index.read_bytes())]
    omitted = len(lengths)
    fine = [refine(g, args.granularity) for g in groups]
    for cap in args.capacity:
        base = Counter()
        for g in groups:
            base.update(replay(g, cap, "minus"))
        for threshold, minimum in [(0, 0), (1, 1), (32, 32), (128, 64), (256, 128)]:
            out = measure(fine, cap, threshold, minimum)
            if not threshold:
                for k, v in base.items():
                    assert out[k] == v, (k, v, out[k])
            print(
                json.dumps(
                    dict(
                        cap=cap,
                        unmatched=omitted,
                        retain=threshold,
                        release=minimum,
                        saved=round(100 * (1 - out["incoming"] / base["incoming"]), 4),
                        **out,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
