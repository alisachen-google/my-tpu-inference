"""Host-only, fixed-arrival replay to characterize eviction and future reuse.

Policy features are evaluated from past events only. Future references are
consumed after choosing a victim to assess how many input pages will be used
again. Output pages are private and only count against capacity. No prompts,
response content or conversation IDs are used by the selection rule.
"""

from collections import Counter, defaultdict, deque
from pathlib import Path
import argparse
import json
from tree66 import Cache, CAP, PAGE
from output_tail72 import extend, client_lengths


def load(index, client):
    lengths = client_lengths(client)
    return [extend(g, lengths) for g in json.loads(index.read_bytes())]


class Replay(Cache):
    def __init__(self, sizes, capacity, policy="lru", strength=0):
        super().__init__(sizes, capacity)
        self.policy, self.strength = policy, strength
        self.last_use = {}
        self.now = 0
        self.next = defaultdict(deque)
        self.costs = []
        self.record = []

    def mark(self, node, rc):
        for x in node.path():
            for v in x.label:
                prev = self.last_use.get(v)
                self.last_use[v] = (
                    self.now,
                    rc,
                    1 + (prev[2] if prev else 0),
                    self.now - prev[0] if prev else 0,
                )

    def estimate(self, v):
        last, rec, count, gap = self.last_use[v.label[0]]
        peer = v.parent is not self.root and v.parent.last > v.last
        return (self.now - last) / 1e6, rec, count, gap / 1e6, peer

    def key(self, v):
        if self.policy == "lru":
            return (v.last,)
        age, r, count, gap, peer = self.estimate(v)
        w = self.strength
        if self.policy == "peer":
            return -age - w * peer, v.last
        if self.policy == "prior":
            return -age + w * (r["prefix"] > 0), v.last
        if self.policy == "repeat":
            return -age + w * (count > 1), v.last
        if self.policy == "fast":
            return -age + w * (r["duration"] < 1), v.last
        if self.policy == "light":
            return -age + w * (r["delta"] <= 8), v.last
        if self.policy == "shallow":
            return -age + w * (r["history"] <= 128), v.last
        if self.policy == "recent":
            return -age + w * (count >= 2 and gap < 60), v.last
        if self.policy == "reused":
            return -age + w * (r["prefix"] * 2 >= r["history"]), v.last
        if self.policy == "short":
            return -age + w * (v.size <= 32), v.last
        if self.policy == "output":
            return -age + w * (r["gen"] <= 1), v.last
        raise ValueError(self.policy)

    def reclaim(self, record):
        while self.memory > self.cap:
            v = min((x for x in self.leaves if x.pins == 0), key=self.key, default=None)
            if v is None:
                self.stats["overcommit"] += 1
                self.stats["peak_excess"] = max(
                    self.stats["peak_excess"], self.memory - self.cap
                )
                break
            assert v is not self.root and not v.pins and not v.children
            if record:
                for item in v.label:
                    last, r, count, gap = self.last_use[item]
                    assert last == self.last_use[v.label[0]][0]
                    nxt = self.next[item]
                    delay = (nxt[0] - self.now) / 1e6 if nxt else float("inf")
                    assert delay >= 0
                    self.record.append(
                        dict(
                            **r,
                            age=(self.now - last) / 1e6,
                            delay=delay,
                            peers=len(v.parent.children)
                            if v.parent is not self.root
                            else 0,
                            peer=v.parent is not self.root and v.parent.last > v.last,
                            weight=self.sizes[item],
                            leaf=v.size,
                            gap=gap / 1e6,
                            count=count,
                            horizon=(self.stop - self.now) / 1e6,
                        )
                    )
            self.stats["victims"] += 1
            self.memory -= v.size
            p = v.parent
            del p.children[v.label[0]]
            del self.leaves[v]
            if p is not self.root and not p.children:
                self.leaves[p] = None
            for t in v.label:
                self.last_use.pop(t)

    def run(self, rows, *, record=False, verify=False):
        events = []
        for i, row in enumerate(rows):
            events.extend([(row[0], 0, i), (row[1], 1, i)])
        events.sort()
        self.stop = events[-1][0]
        active = {}
        if record:
            for t, done, i in events:
                if not done:
                    for x in rows[i][6][: rows[i][2]]:
                        self.next[x].append(t)
        for now, done, i in events:
            self.now = now
            start, end, lim, total, prompt, actual, path, (a, b, lo, hi) = rows[i]
            if not done:
                if record:
                    for x in path[:lim]:
                        assert self.next[x].popleft() == now
                node, alloc, hit = self.admit(path, lim)
                active[i] = (node, alloc, hit)
                self.stats.update(
                    requests=1,
                    incoming=total - hit,
                    actual=actual,
                    large=int(total - hit >= 256),
                    very_large=int(total - hit >= 512),
                    abs_err=abs(total - hit - actual),
                )
                self.costs.append(total - hit)
            else:
                node, alloc, hit = active.pop(i)
                stop = prompt + lo - a
                self.release(path, stop, node, alloc)
                node = self.root
                pos = 0
                while pos < stop:
                    node = node.children[path[pos]]
                    pos += len(node.label)
                assert pos == stop
                self.mark(
                    node,
                    dict(
                        history=a,
                        prefix=hit,
                        delta=a - hit,
                        duration=(end - start) / 1e6,
                        gen=lo - a,
                        ratio=hit / max(a, 1),
                    ),
                )
            if self.memory > self.cap:
                self.reclaim(record)
            if verify:
                self.validate({i: v[:2] for i, v in active.items()})
        assert not active and not any(self.next.values())
        return self


def evaluate(groups, cap=CAP, policy="lru", strength=0, record=False):
    stats = Counter()
    record_all = []
    for sizes, rows in groups:
        cache = Replay(sizes, cap // PAGE, policy, strength).run(rows, record=record)
        stats.update(cache.stats)
        record_all.extend(cache.record)
    return stats, record_all


def report(rows):
    def binning(k, cuts):
        import numpy as np

        a = np.array([r[k] for r in rows])
        keep = np.array([r["horizon"] >= 120 for r in rows])
        w = np.array([r["weight"] for r in rows])
        t = np.array([r["delay"] for r in rows])
        j = np.searchsorted(cuts, a, side="left")
        print(k)
        for i, v in enumerate(cuts + [np.inf]):
            m = keep & (j == i)
            if not m.any():
                continue
            total = w[m].sum()
            print(
                f" <= {v:8}  pages {total:7}  reuse in 30/120s",
                *(
                    round(100 * w[m & (t <= limit)].sum() / total, 1)
                    for limit in [30, 120]
                ),
            )

    for k, g in [
        ("age", [5, 15, 30, 60, 90, 120, 180]),
        ("history", [64, 256, 512, 1024, 2048]),
        ("leaf", [8, 32, 128, 256, 512, 1024]),
        ("delta", [1, 8, 16, 64, 256, 512]),
        ("gen", [0, 1, 2, 4, 8, 16]),
        ("duration", [1, 2, 5, 10, 20, 60, 120]),
        ("peer", [0]),
        ("count", [1, 2, 4, 8, 16]),
        ("ratio", [0, 0.25, 0.5, 0.75, 0.95]),
    ]:
        binning(k, g)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("client", type=Path)
    p.add_argument("--cap", type=int, default=CAP)
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()
    groups = load(a.index, a.client)
    ref, rows = evaluate(groups, a.cap, record=True)
    print(ref)
    if a.stats:
        report(rows)
    else:
        for mode in (
            "peer",
            "prior",
            "repeat",
            "fast",
            "light",
            "shallow",
            "recent",
            "reused",
            "short",
            "output",
        ):
            for t in (-30, 30):
                x, _ = evaluate(groups, a.cap, mode, t)
                print(
                    mode,
                    t,
                    x["incoming"],
                    x["large"],
                    x["very_large"],
                    x["overcommit"],
                    round(100 * (x["incoming"] / ref["incoming"] - 1), 2),
                    flush=True,
                )
