"""Reference and host timing for a streaming decode margin with checkpoint hints."""

import argparse
import collections
import random
import statistics
from pathlib import Path
from types import SimpleNamespace
import time
from pp_reports_replay import load


def req(k, peer, length):
    return SimpleNamespace(
        arrival_seq=k,
        origin_input_ids=range(length),
        _pd_victim_decode_peer=(1, {0: peer}) if peer else None,
    )


def key(r):
    return True, r.arrival_seq * 4096 - len(r.origin_input_ids)


def validate(module, n, peers, seed):
    rng = random.Random(seed)
    state = module.DecodeService(n)
    snapshot = collections.deque(maxlen=n * 2)
    pending = []
    completed = collections.deque(maxlen=n * 2)
    counter = collections.Counter()
    for i in range(10000):
        if i and i % 733 == 0:
            state.reset()
            snapshot.clear()
            completed.clear()
        if not pending or rng.random() < 0.54:
            peer = str(rng.randrange(peers)) if rng.random() > 0.08 else None
            margin = rng.choice([None, -3, -2, -1, 0, 1, 2, 3])
            row = req(i, peer, rng.randrange(256000))
            state.bootstrap(row, margin)
            if peer:
                snapshot.append((peer, margin, counter[peer]))
                pending.append([row, peer, False])
        else:
            row = rng.choice(pending)
            state.checkpoint(row[0])
            if not row[2]:
                row[2] = True
                counter[row[1]] += 1
                completed.append(row[1])
            if rng.random() < 0.75:
                pending.remove(row)
        report = {p: (m, c) for p, m, c in snapshot}
        expected = {
            p: 2 * m + counter[p] - c for p, (m, c) in report.items() if m is not None
        }
        assert state._supply == expected
        assert list(state.starts) == list(completed)
        assert list(state.boots) == [p for p, _, _ in snapshot]
        assert len(state._supply) <= min(2 * n, peers)


def timing(old, new, n, peers, size):
    def prepare(m):
        s = m.DecodeService(n)
        for i in range(2 * n):
            r = req(i, str(i % peers), 65536)
            s.bootstrap(r, i % 3 - 1)
            s.checkpoint(r)
        waiting = [req(i, str(i % peers), 60000 + i * 1024) for i in range(size)]
        return s, waiting

    samples = [[], []]
    for j in range(12):
        for a in (0, 1) if j % 2 == 0 else (1, 0):
            s, w = prepare((old, new)[a])
            start = time.perf_counter_ns()
            for _ in range(4000):
                s.propose(w, key, 4096)
            samples[a].append((time.perf_counter_ns() - start) / 4e6)
    med = [statistics.median(v) for v in samples]
    print(
        peers, size, *(round(t, 3) for t in med), round(med[1] - med[0], 3), flush=True
    )


def mixed(old, new, peers, length):
    """One registration and two checkpoints per proposal, alternating arms."""
    samples = [[], []]
    waiting = [req(i, str(i % peers), 60000 + i * 1024) for i in range(length)]
    registrations = [req(i, str(i % peers), 65536) for i in range(4000)]
    for trial in range(12):
        for arm in (0, 1) if trial % 2 == 0 else (1, 0):
            s = (old, new)[arm].DecodeService(8)
            start = time.perf_counter_ns()
            for i, r in enumerate(registrations):
                s.bootstrap(r, i % 3 - 1)
                s.propose(waiting, key, 4096)
                s.checkpoint(r)
                s.checkpoint(r)
            samples[arm].append((time.perf_counter_ns() - start) / 4e6)
    paired = [new - old for old, new in zip(*samples)]
    print(
        "mixed",
        peers,
        length,
        *(round(statistics.median(v), 3) for v in [*samples, paired]),
        sum(d < 0 for d in paired),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("modified", type=Path)
    a = p.parse_args()
    old, new = load(a.original), load(a.modified)
    for n in (1, 2, 8, 16):
        for peers in (1, 2, 3, 4, 32):
            validate(new, n, peers, 71 + n * peers)
    print("state checks", 200000, flush=True)
    for peers in (2, 3):
        for length in (4, 16, 32):
            timing(old, new, 8, peers, length)
            mixed(old, new, peers, length)
