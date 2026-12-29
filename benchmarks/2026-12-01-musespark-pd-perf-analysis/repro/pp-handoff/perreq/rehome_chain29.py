"""Audit placement and storage together using frozen observed loads.

For the Dec 29 PP80 hour, set PYTHONPATH to the PP analysis folder and
the router bindings/python/src from the #45 + #47 tree. Use the #48
TREE and trusted local store inputs. This replays one specific migration,
with other placements, write streams and host hits fixed throughout.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from miss_ledger29 import analyze, log_rows
from opposite29 import clockstreams, load, probe
from paired_recency import history
from refresh_replay29 import usable
from spill_replay29 import recheck
from turn_eviction import prior_rows, routes


def stores(folder):
    placements = {}
    events = defaultdict(list)
    losses = defaultdict(list)
    for f in folder.glob("*decode*.part"):
        d = int(f.name.split("decode-")[1].split("-")[0])
        for t, z in log_rows(f):
            if z["ev"] == "store_offer":
                placements[z["room"]] = (d, t)
            if z["ev"] == "store_push":
                if z["result"] == "stored":
                    events[d, z["sid"]].append((t, int(z["len"])))
                for chunk in z.get("evicted", "").split(","):
                    if ":" in chunk:
                        sid, n = chunk.split(":")
                        losses[d, sid].append((t, int(n) * 256))

    def snapshot(v, n):
        d, t = placements[v.room]
        other = 1 - d
        matches = [(u, m) for u, m in events[other, v.sid] if u < t and m >= n]
        if not matches:
            return None
        u, m = matches[-1]
        return t - u, m, sum(le for j, le in losses[other, v.sid] if u <= j <= t)

    return snapshot


def spills(w, d):
    home = w[d]
    (other,) = [v for k, v in w.items() if k != d]
    return (
        home >= 1000000 and home > 1.25 * other and home - other >= 500000,
        home,
        other,
    )


def possible(v, rows, control):
    if v.projected < 65536 or not v.strict or v.room not in rows:
        return 0
    base = control[v.room][0]
    if max(abs(base[i] - base[i + 2]) for i in range(2)) > 1:
        return 0
    actual, before, after = rows[v.room]
    unasked = min(v.q.prompt - 1, min(before[1], after[1]) * 256)
    diff = unasked - max(v.q.prompt - v.q.new, actual[1] * 256)
    return diff if diff >= 65536 else 0


def inspect(name="ex29-ppf80-1"):
    src = Path(name + ".r28")
    folder = Path("ex29-final-events") / name
    rr = routes(src, folder / "router.log")
    turns, pred = history(src)
    prev = prior_rows(src)
    snapshot = stores(folder)
    ledger = analyze(name)
    run = load(name)
    streams = clockstreams(run, name)

    def replay(seq, ref):
        return probe(run, seq, 47520, 495, 0, ref)

    reference = replay(streams, 0)
    refresh = replay(streams, 512)

    def info(k):
        old = prev[pred[k][0]]
        cur = turns[k]
        before, now = rr[old.start], rr[cur.start]
        assert str(now["room"]) == ledger[k].room
        return old, cur, before["decision"], now

    for label, table in [("observed policy", reference), ("refresh", refresh)]:
        count = Counter()
        for k, v in ledger.items():
            gain = possible(v, table, reference)
            if not gain:
                continue
            n = table[v.room][1][1] * 256
            backup = snapshot(v, n)
            count["returns"] += 1
            count["more offered"] += gain
            if backup and backup[2] == 0:
                count["write without attributed loss"] += 1
            if v.same:
                status = "already sticky"
            else:
                old, cur, pin, now = info(k)
                assert pin != now["decision"] and now["rejection"] == "primary:load"
                check, home, peer = spills(dict(now["sampled_references"]), pin)
                assert check
                status = (
                    "stay"
                    if recheck(
                        cur.prompt, old.prompt, cur.start - old.start, home, peer
                    )
                    else "move"
                )
            count[status] += 1
            count[status + " work"] += gain
        print(label, dict(count), flush=True)
    # Event isolated by exact prompt and observed miss. The subsequent
    # replay follows all intervening turns of this single conversation.
    (key,) = [
        k for k, v in ledger.items() if v.strict and v.q.prompt == v.q.new == 773663
    ]
    v = ledger[key]
    print(
        "last observed opposite write, age and subsequently evicted tokens",
        snapshot(v, 765440),
    )
    session = sorted(
        (q.start, k)
        for k, q in turns.items()
        if k[0] == key[0] and v.q.start - 240 <= q.start <= v.q.start
    )
    assert len(session) == 4
    active = set()
    for i, (_, k) in enumerate(session):
        old, cur, original, now = info(k)
        if i == 0:
            home = original
        assert now["decision"] != home
        active.add(str(now["room"]))
        gate, a, b = spills(dict(now["sampled_references"]), home)
        assert gate == (i == 0)
        dt = cur.start - old.start
        assert not gate or recheck(cur.prompt, old.prompt, dt, a, b)
        print(
            "before miss, prompt, age, home and peer, original gate, new gate",
            round(v.q.start - cur.start, 2),
            cur.prompt,
            round(dt, 2),
            a,
            b,
            gate,
            False,
        )
    assert len(active) == 4
    # These four requests move together. Force no other change to either
    # stream. Examine both ends of every same-second positioning ambiguity.
    for first in (True, False):
        shifted = deepcopy(streams)
        (source,) = [
            i
            for i, tab in enumerate(shifted)
            if any(
                c[0] == "offer" and c[1] in active
                for batch in tab.values()
                for c in batch
            )
        ]
        for t, batch in list(shifted[source].items()):
            moved = [c for c in batch if c[0] == "offer" and c[1] in active]
            if moved:
                dst = shifted[1 - source][t]
                shifted[1 - source][t] = moved + dst if first else dst + moved
                shifted[source][t] = [c for c in batch if c not in moved]
        for ref, old in [(0, reference), (512, refresh)]:
            updated = replay(shifted, ref)
            assert old.keys() == updated.keys()
            changes = Counter()
            for k, (z, _, _) in updated.items():
                q = run.rooms[k]
                if "admit" not in q or not 48722 <= q["admit"][0] < 52349:
                    continue
                own = run.own.get(k, 0) if q["recalled"] else q["admit"][1]
                delta = usable(z, own, q["p"]) - usable(old[k][0], own, q["p"])
                if delta:
                    changes["session" if k in active else "outside"] += 1
                    changes["saved" if delta > 0 else "lost"] += abs(delta)
            print(
                "before other events, refresh, offers on reassigned D, timed changes",
                first,
                ref,
                [updated[str(rr[t]["room"])][0][1] * 256 for t, _ in session],
                dict(changes),
                flush=True,
            )


if __name__ == "__main__":
    inspect()
