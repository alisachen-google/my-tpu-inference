"""Radix-node sensitivity of queued FULL hints, separate from measured TPU timing.

Keep the same request times and page ids as the page replay. A late lookup
locks the matched path and allocates a private suffix; only completion makes
that suffix visible to another request. Replacement selects whole unlocked
leaves. Neither copying nor real-time admission is simulated.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from page_events98 import CAP
from page_events98 import REAL as PAGE


class Node:
    def __init__(self, label, parent, size, now):
        self.label = label
        self.parent = parent
        self.children = {}
        self.size = size
        self.last = now
        self.pins = 0

    def path(self):
        node = self
        while node.parent is not None:
            yield node
            node = node.parent


class Cache:
    def __init__(self, sizes, cap):
        self.sizes = sizes
        self.root = Node([], None, 0, 0)
        self.leaves = {}
        self.cap = cap
        self.clock = 0
        self.memory = 0
        self.stats = Counter()

    def read(self, path, limit, *, hint=False, whole=False):
        """Enqueue lookup never creates a node. Return endpoint and matched pages."""
        here = self.root
        pos = 0
        found = 0
        while pos < limit:
            q = here.children.get(path[pos])
            if q is None:
                break
            r = q.label
            j = 1
            while j < len(r) and pos + j < limit and r[j] == path[pos + j]:
                j += 1
            if j == len(r):
                found += q.size
                here = q
            elif hint:
                self.stats["partial_early"] += 1
                if not whole:
                    here = q
                    found += sum(self.sizes[t] for t in r[:j])
                    pos += j
                break
            else:
                # The original child keeps the suffix and its identity.
                cnt = sum(self.sizes[t] for t in r[:j])
                added = Node(r[:j], here, cnt, q.last)
                added.pins = q.pins
                added.children[r[j]] = q
                here.children[r[0]] = added
                q.parent = added
                q.label = r[j:]
                q.size -= cnt
                here = added
                found += cnt
            pos += j
        return here, pos, found

    def stamp(self, node):
        self.clock += 1
        for h in node.path():
            h.last = self.clock

    def admit(self, path, limit):
        node, _, held = self.read(path, limit)
        self.stamp(node)
        for h in node.path():
            h.pins += 1
        alloc = sum(self.sizes[t] for t in path) - held
        self.memory += alloc
        return node, alloc, held

    def release(self, path, stop, node, alloc):
        self.memory -= alloc
        for h in node.path():
            h.pins -= 1
            assert h.pins >= 0
        parent, j, _ = self.read(path, stop)
        if j < stop:
            label = path[j:stop]
            extra = sum(self.sizes[t] for t in label)
            self.memory += extra
            q = Node(label, parent, extra, self.clock)
            assert label[0] not in parent.children
            parent.children[label[0]] = q
            self.leaves.pop(parent, None)
            self.leaves[q] = None
            parent = q
        self.stamp(parent)

    def trim(self, defer):
        while self.memory > self.cap:
            victim = min(
                (x for x in self.leaves if not x.pins),
                key=lambda z: (z in defer, z.last),
                default=None,
            )
            if victim is None:
                self.stats["overcommit"] += 1
                self.stats["peak_excess"] = max(
                    self.stats["peak_excess"], self.memory - self.cap
                )
                break
            self.stats["victims"] += 1
            self.stats["waiting_evicted"] += int(victim in defer)
            assert not victim.children and not victim.pins
            self.memory -= victim.size
            del self.leaves[victim]
            parent = victim.parent
            del parent.children[victim.label[0]]
            if not parent.children and parent is not self.root:
                self.leaves[parent] = None

    def validate(self, active):
        nodes = [self.root]
        locked = Counter()
        private = 0
        for node, alloc in active.values():
            private += alloc
            locked.update(node.path())
        leaves = set()
        memory = private
        for n in nodes:
            assert n.pins == locked[n]
            if n is not self.root:
                assert n.label and n.size == sum(self.sizes[t] for t in n.label)
                memory += n.size
                if not n.children:
                    leaves.add(n)
            for k, sub in n.children.items():
                assert k == sub.label[0] and sub.parent is n
                nodes.append(sub)
        assert leaves == set(self.leaves) and memory == self.memory


def replay(
    data, capacity, *, mode="none", delay=1.0, backlog=True, keep=True, verify=False
):
    sizes, records = data
    assert mode in ("none", "touch", "defer", "complete", "refresh", "covered")
    tree = Cache(sizes, capacity // PAGE)
    events = []
    for i, (client, start, end, *_) in enumerate(records):
        arrive = client + delay * 1e6
        if mode != "none" and arrive < start:
            events.append((arrive, -1, i))
        events.extend([(start, 0, i), (end, 1, i)])
    active = {}
    waiting = {}
    defer = Counter()
    stats = tree.stats
    for now, action, i in sorted(events):
        client, start, end, limit, total, prompt, actual, path = records[i]
        if action < 0:
            hint = ()
            if waiting or not backlog:
                stats["early"] += 1
                node, _, matched = tree.read(
                    path, limit, hint=True, whole=mode == "complete"
                )
                if matched:
                    tree.stamp(node)
                    stats["nonempty"] += 1
                    if mode != "touch":
                        hint = tuple(node.path())
                        if mode == "covered" and sum(n.size for n in hint) > matched:
                            hint = hint[1:]
                        defer.update(hint)
            waiting[i] = hint
        elif action == 0:
            for h in waiting.pop(i, ()):
                defer[h] -= 1
                if not defer[h]:
                    del defer[h]
            node, alloc, held = tree.admit(path, limit)
            active[i] = (node, alloc)
            assert held <= total
            stats["requests"] += 1
            stats["actual"] += actual
            stats["incoming"] += total - held
            stats["large"] += int(total - held >= 256)
            stats["absolute_error"] += abs(total - held - actual)
            stats["large_overlap"] += int(total - held >= 256 and actual >= 256)
        else:
            tree.release(path, len(path) if keep else prompt, *active.pop(i))
        if tree.memory > tree.cap:
            if mode == "refresh":
                tree.clock += 1
                for h in defer:
                    h.last = tree.clock
                tree.trim({})
            else:
                tree.trim(defer)
        if verify:
            tree.validate(active)
    assert not active and not waiting and not defer
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path)
    ap.add_argument("--capacity", type=int, nargs="+", default=[CAP])
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["touch", "defer", "complete", "refresh", "covered"],
    )
    ap.add_argument("--delays", nargs="+", type=float, default=[1, 0, 3])
    args = ap.parse_args()
    groups = json.loads(args.index.read_text())
    for cap in args.capacity:
        settings = [{}] + [
            dict(mode=mode, delay=d) for d in args.delays for mode in args.modes
        ]
        for conf in settings:
            out = Counter()
            for g in groups:
                out.update(replay(g, cap, **conf))
            if not conf:
                base = out["incoming"]
            print(
                json.dumps(
                    dict(
                        cap=cap,
                        saved=round((1 - out["incoming"] / base) * 100, 3),
                        **conf,
                        **out,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
