"""Fast FULL-only screen for causal policies on .d98 request traces.

Use this to discard weak ideas. Confirm any gains against dual98 before
trying device code. Does not model the SWA pool, physical IDs or the cost
of changing policy. Each context switches from hold to prompt lock at the
first output token. New generations are private.
"""

from bisect import bisect_left
from collections import Counter

from page_events98 import REAL, WIN, events
from tree66 import Cache


class Input:
    def __init__(self, group):
        self.sizes, rows = group
        self.requests = []
        self.clock = sorted(events(rows))
        for s, f, e, p, o, actual, path in rows:
            a = p // REAL
            lim = max(0, (p - WIN) // REAL)
            total = (p + REAL - 1) // REAL
            final = (p + o - 1) // REAL
            offset = [0]
            for k in path:
                offset.append(offset[-1] + self.sizes[k])
            lo, hi, out = (bisect_left(offset, v) for v in (lim, a, final))
            assert offset[lo] == lim and offset[hi] == a and offset[out] == final
            self.requests.append((s, f, e, p, o, actual, path, lo, hi, out, a, total))


def pin(tree, path, lim):
    node, _, count = tree.read(path, lim)
    for v in node.path():
        v.pins += 1
    tree.stamp(node)
    return node, count


class Model(Cache):
    def __init__(self, data, cap, order):
        super().__init__(data.sizes, cap)
        self.data = data
        self.order = order
        self.meas = Counter()

    def evict(self, time):
        while self.memory > self.cap:
            picked = min(
                (v for v in self.leaves if not v.pins),
                key=self.order.value,
                default=None,
            )
            if picked is None:
                self.meas["over"] = max(self.meas["over"], self.memory - self.cap)
                break
            self.meas["victims"] += 1
            self.meas["removed"] += picked.size
            self.memory -= picked.size
            self.order.remove(picked)
            del self.leaves[picked]
            parent = picked.parent
            del parent.children[picked.label[0]]
            if not parent.children and parent is not self.root:
                self.leaves[parent] = None

    def play(self, validate=False):
        live = {}
        held = {}
        rates = self.meas
        order = self.order
        for t, i, k, pos in self.data.clock:
            s, f, e, p, o, actual, path, limit, prompt, final, a, total = (
                self.data.requests[i]
            )
            order.time = t
            if k == 0:
                node, h = pin(self, path, limit)
                got = total - h
                rates["requests"] += 1
                rates["incoming"] += got
                rates["large"] += got >= 256
                rates["huge"] += got >= 512
                rates["observed"] += actual
                rates["abs_err"] += abs(actual - got)
                held[i] = h
                live[i] = node, got
                self.memory += got
                order.arrive(i, path[:limit], p, h)
            elif k == 1:
                self.release(path, prompt, *live[i])
                node, h = pin(self, path, prompt)
                assert h == a
                extra = (pos + 16 + REAL - 1) // REAL - a
                live[i] = node, extra
                self.memory += extra
                order.ready(i, path[:prompt], p)
            elif k == 2:
                node, old = live[i]
                extra = (pos + 16 + REAL - 1) // REAL - a
                assert extra >= old
                self.memory += extra - old
                live[i] = node, extra
            else:
                self.release(path, final, *live.pop(i))
                order.finish(i, path[:final], p, o, held.pop(i), s, f)
            if self.memory > self.cap:
                order.before_walk()
                self.evict(t)
            if validate and (not i % 239 or len(live) == 0):
                self.validate(live)
        self.validate(live)
        assert not live and not held and rates["requests"] == len(self.data.requests)
        return dict(rates)
