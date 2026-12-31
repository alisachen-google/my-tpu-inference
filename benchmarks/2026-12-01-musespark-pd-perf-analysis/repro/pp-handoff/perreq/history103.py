"""Causal estimates from completed replies. No future queries in decisions.

A completed example watches the last hold-eligible page of that input.
Each expiry enters the histogram only after its whole reporting horizon.
Prefixes not present in a later input provide no early feedback. Signals
contain lengths and timing, never prompt IDs, request IDs or text.
"""

from collections import Counter, defaultdict, deque
from math import log2


def coarse(x):
    return max(0, int(log2(max(1, x))))


class Online:
    def __init__(self, kind="all", bonus=30, horizon=30, conditional=False):
        self.kind = kind
        self.weight = bonus * 1e6
        self.width = horizon * 1e6
        self.bins = 5 if conditional else 1
        self.tags = {}
        self.time = 0
        self.seeking = defaultdict(list)
        self.learning = deque()
        self.ctx = {}
        self.samples = Counter()
        self.total = Counter()
        self.turns = 0

    def arrive(self, i, path, p, h):
        # Identifiers only join subsequent observed prefix matches.
        t = self.time
        for v in path:
            for prev in self.seeking.pop(v, ()):
                prev[1] = t - prev[0]
        associate = None
        for v in reversed(path):
            if v in self.tags:
                associate = self.tags[v]
                break
        self.ctx[i] = (path[-1] if path else None, associate)

    def ready(self, i, path, p):
        # A newly shared entry is pinned through completion.
        pass

    def finish(self, i, path, p, o, h, s, f):
        watch, prev = self.ctx.pop(i)
        now = self.time
        prior = prev[2] if prev else 0
        cnt = prev[3] + 1 if prev else 1
        gap = max(0, s - prev[0]) / 1e6 if prev else -1
        rate = o / max(0.001, (now - f) * 1e-6)
        inc = p - prior
        prior_gap = coarse(gap + 1) if gap >= 0 else -1
        logged = coarse(cnt)
        L = coarse(p)
        O = coarse(o)
        E = coarse(p - h * 256)
        useful = int(4 * h * 256 / max(1, p))
        growth = coarse(abs(inc)) if inc >= 0 else -1
        duration = coarse(1 + (now - f) * 1e-6)
        work = coarse(1 + (f - s) * 1e-6)
        k = self.kind
        if k == "length":
            keys = (L,)
        elif k == "output":
            keys = (O,)
        elif k == "delta":
            keys = (E,)
        elif k == "dur":
            keys = (duration,)
        elif k == "work":
            keys = (work,)
        elif k == "hits":
            keys = (useful,)
        elif k == "count":
            keys = (logged,)
        elif k == "gap":
            keys = (prior_gap,)
        elif k == "rate":
            keys = (coarse(rate),)
        elif k == "growth":
            keys = (growth,)
        elif k == "context":
            keys = (L, O, E, useful, work)
        elif k == "tempo":
            keys = (duration, prior_gap, logged, growth)
        elif k == "pair":
            keys = (
                (L, O),
                (O, E),
                (useful, work),
                (duration, logged),
                (growth, prior_gap),
            )
        elif k == "all":
            keys = (
                L,
                O,
                E,
                useful,
                work,
                duration,
                prior_gap,
                logged,
                growth,
                coarse(rate),
            )
        else:
            raise ValueError(k)
        feats = tuple(enumerate(keys))
        entry = (now, feats, p, cnt)
        for v in path:
            self.tags[v] = entry
        if watch is not None:
            sample = [now, float("inf"), feats, watch]
            self.learning.append(sample)
            self.seeking[watch].append(sample)
        self.turns += 1

    def remove(self, v):
        for label in v.label:
            self.tags.pop(label, None)

    def before_walk(self):
        # Only train on complete horizons, including negative examples.
        while (
            self.learning and self.learning[0][0] + self.bins * self.width <= self.time
        ):
            sample = self.learning.popleft()
            t, gap, feats, watch = sample
            if gap == float("inf"):
                self.seeking[watch].remove(sample)
                if not self.seeking[watch]:
                    del self.seeking[watch]
            for b in range(self.bins):
                hit = gap <= (b + 1) * self.width
                self.total[b] += 1
                self.samples[b] += int(hit)
                for code in feats:
                    self.total[b, code] += 1
                    self.samples[b, code] += int(hit)
                if hit:
                    break
        self.cache = {}
        self.prior = [
            (self.samples[b] + 1) / (self.total[b] + 2) for b in range(self.bins)
        ]

    def value(self, v):
        t, feats, _, _ = self.tags[v.label[0]]
        age = self.time - t
        assert age >= 0
        b = min(self.bins - 1, int(age // self.width))
        key = b, feats
        if key not in self.cache:
            prior = self.prior[b]
            p = sum(
                (self.samples[b, c] + 12 * prior) / (self.total[b, c] + 12)
                for c in feats
            ) / len(feats)
            self.cache[key] = p - prior
        return (self.weight * self.cache[key] - age, v.last)
