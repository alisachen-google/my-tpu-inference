"""Replay D-side FULL leaf choices without changing admissions.

'visible' uses arrived waiting requests with a fixed 1s visibility delay.
'peek' and 'future' use future information and only diagnose opportunity.
They cannot be used as serving policies or bounds on end-to-end scores.
All modes evict whole unlocked leaves and charge a private generated suffix.
"""

from collections import Counter, deque, defaultdict
from pathlib import Path
import argparse
import json
from tree66 import Cache, CAP, PAGE
from output_tail72 import client_lengths, extend


class Priority(Cache):
    def __init__(self, sizes, cap, mode):
        super().__init__(sizes, cap)
        self.mode = mode
        self.reused = set()
        self.frequency = Counter()
        self.next = defaultdict(deque)
        self.now = 0

    def key(self, v):
        policy, delay = self.mode
        if policy == "lru":
            return v.last
        if policy == "prior_hit":
            return v.label[-1] in self.reused, v.last
        if policy == "recent_hit":
            return v.last + delay * (v.label[-1] in self.reused), v.last
        if policy == "frequency":
            return self.frequency[v.label[-1]], v.last
        when = self.next.get(v.label[0])
        if policy == "future":
            return (-when[0][0] if when else float("-inf")), v.last
        if policy in ("visible", "peek"):
            allowed = self.now + delay * 1e6
            return bool(when and any(time <= allowed for _, time in when)), v.last
        raise ValueError(policy)

    def trim(self):
        while self.memory > self.cap:
            v = min(
                (leaf for leaf in self.leaves if not leaf.pins),
                key=self.key,
                default=None,
            )
            if v is None:
                self.stats["overcommit"] += 1
                self.stats["peak_excess"] = max(
                    self.stats["peak_excess"], self.memory - self.cap
                )
                return
            assert not v.children and not v.pins
            self.stats["victims"] += 1
            self.memory -= v.size
            w = self.next.get(v.label[0])
            if w:
                self.stats["victims_revisited"] += 1
                self.stats["again_within_30s"] += int(w[0][0] - self.now <= 30e6)
            del self.leaves[v]
            for t in v.label:
                self.reused.discard(t)
                self.frequency.pop(t, None)
            parent = v.parent
            del parent.children[v.label[0]]
            if not parent.children and parent is not self.root:
                self.leaves[parent] = None


def trial(data, arrivals, capacity, mode, verify=False):
    sizes, rows = data
    tree = Priority(sizes, capacity // PAGE, mode)
    events = []
    parents = {}
    assert len(rows) == len(arrivals)
    for i, (start, end, lim, total, prompt, actual, path, bounds) in enumerate(rows):
        if not arrivals[i] <= start <= end:
            raise ValueError("time order")
        ancestor = -1
        for p in path:
            if parents.setdefault(p, ancestor) != ancestor:
                raise ValueError("index does not represent a prefix tree")
            ancestor = p
        events.extend([(start, 0, i), (end, 1, i)])
    for t, k, i in sorted(events):
        if k == 0:
            path = rows[i][6]
            for p in path[: rows[i][2]]:
                tree.next[p].append((t, arrivals[i] + 1e6))
    active = {}
    for now, done, i in sorted(events):
        tree.now = now
        start, end, lim, total, prompt, actual, path, (a, b, lo, hi) = rows[i]
        if not done:
            for p in path[:lim]:
                assert tree.next[p].popleft() == (start, arrivals[i] + 1e6)
            node, alloc, held = tree.admit(path, lim)
            for n in node.path():
                tree.reused.update(n.label)
            active[i] = (node, alloc)
            assert 0 <= held <= a
            tree.stats.update(
                requests=1,
                incoming=total - held,
                actual=actual,
                large=int(total - held >= 256),
                very_large=int(total - held >= 512),
                abs_err=abs(total - held - actual),
            )
        else:
            stop = prompt + lo - a
            tree.release(path, stop, *active.pop(i))
            tree.frequency.update(path[:stop])
        if tree.memory > tree.cap:
            tree.trim()
        if verify:
            tree.validate(active)
    assert not active and not any(tree.next.values())
    return tree.stats


def run(groups, capacity, policy):
    stats = Counter()
    for data, arrivals in groups:
        stats.update(trial(data, arrivals, capacity, policy))
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("client", type=Path)
    p.add_argument("--capacity", type=int, nargs="+", default=[CAP])
    a = p.parse_args()
    lengths = client_lengths(a.client)
    groups = [
        (extend(g, lengths), [r[0] for r in g[1]])
        for g in json.loads(a.index.read_bytes())
    ]
    for cap in a.capacity:
        for policy in [
            ("lru", 0),
            ("frequency", 0),
            ("prior_hit", 0),
            ("recent_hit", 32),
            ("visible", 0),
            ("peek", 10),
            ("peek", 30),
            ("peek", 60),
            ("future", 0),
        ]:
            out = run(groups, cap, policy)
            if policy[0] == "lru":
                reference = out["incoming"]
            print(
                json.dumps(
                    dict(
                        cap=cap,
                        policy=policy,
                        pct=round((out["incoming"] / reference - 1) * 100, 3),
                        **out,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
