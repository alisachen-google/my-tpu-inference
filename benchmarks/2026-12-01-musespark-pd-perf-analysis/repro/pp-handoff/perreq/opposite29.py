"""Probe the *other* D's store in a fixed trace, before and after the logged second.
Counterfactual lookups use explain only. They do not change LRU or the store.
Never assume that a remote backup is usable without a healthy route.
"""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import storesize as s
from leaf_replay import load
from miss_ledger29 import log_rows


def clockstreams(run, name):
    streams = []
    records = []
    for f in sorted((Path("ex29-final-events") / name).glob("*decode*.part")):
        events = []
        for t, z in log_rows(f):
            if z["ev"] == "store_offer" and "landing_pages" in z:
                events.append(
                    (
                        t % 86400,
                        (
                            "offer",
                            z["room"],
                            int(z["stored_pages"]),
                            int(z["resumable_pages"]),
                        ),
                    )
                )
            if z["ev"] == "store_push" and z["result"] == "stored":
                events.append((t % 86400, ("push", int(z["len"]) // s.PAGE)))
        records.append(events)

    def check(e, stream):
        return len(e) == len(stream) and all(
            (z == c if c[0] == "offer" else z == ("push", len(c[1])))
            for (t, z), c in zip(e, stream)
        )

    assert len(run.calls) == len(records) == 2
    for stream in run.calls:
        (e,) = [r for r in records if check(r, stream)]
        by = defaultdict(list)
        for (t, z), c in zip(e, stream):
            by[t].append(c)
        assert list(by) == sorted(by)
        streams.append(by)
    return streams


def probe(run, streams, pages, windows, floor, refresh):
    mod = s.load_store(os.environ["TREE"])
    stores = [
        mod.StageLayoutStore(
            page_size=s.PAGE,
            pages=pages,
            window_pages=s.WIN,
            windows=windows,
            resume_stride_pages=s.STRIDE,
            refresh_min_pages=refresh,
        )
        for stream in streams
    ]

    def peek(st, tok):
        x = st.explain("", tok)
        return x["stored_pages"], x["resumable_pages"]

    h = {}
    for t in sorted(set.union(*[set(s0) for s0 in streams])):
        queries = {}
        for i, batch in enumerate(streams):
            for c in batch.get(t, ()):
                if c[0] == "offer" and "req" in run.rooms.get(c[1], {}):
                    tok = s.Tokens(run.requests[run.rooms[c[1]]["req"]]["d"])
                    queries[c[1]] = (i, tok, peek(stores[1 - i], tok))
        own = {}
        for i, batch in enumerate(streams):
            st = stores[i]
            for c in batch.get(t, ()):
                if c[0] == "push":
                    tok = s.Tokens(c[1])
                    if len(tok) < floor or st.retain("", tok, with_window=True):
                        continue
                    landing = st.reserve("", tok, with_window=True, window_ends=c[2])
                    if landing is not None:
                        st.commit(landing)
                elif c[1] in queries:
                    tok = queries[c[1]][1]
                    own[c[1]] = (*peek(st, tok), c[2], c[3])
                    st.match("", tok)
        for k, (i, tok, pre) in queries.items():
            assert k not in h
            h[k] = own[k], pre, peek(stores[1 - i], tok)
    return h


def report(name, run, result, reference, threshold):
    header = Path(s.K.BASE, "stall", name + ".collect.txt").read_text().split()
    start, finish = s.sec(header[2]), s.sec(header[4])
    c = Counter()
    examples = []
    for k, (ours, a, b) in result.items():
        q = run.rooms[k]
        if "admit" not in q or not start <= q["admit"][0] < finish:
            continue
        base = reference[k][0]
        if max(abs(base[i] - base[i + 2]) for i in range(2)) > 1:
            continue
        c["agreement"] += 1
        hit = run.own.get(k, 0) if q["recalled"] else q["admit"][1]
        known = max(hit, min(ours[1] * s.PAGE, q["p"] - 1))
        for label, extra in [("both", min(a[1], b[1])), ("either", max(a[1], b[1]))]:
            gain = min(q["p"] - 1, extra * s.PAGE) - known
            if gain >= 2048:
                c[label] += 1
                c[label + "tokens"] += gain
                if gain >= threshold:
                    c[label + "long"] += 1
                    c[label + "sum"] += gain
                if label == "both":
                    examples.append((gain, q["p"], a[1], b[1], ours[1]))
    print(dict(c), sorted(examples, reverse=True)[:4], flush=True)


def main(name, pages, windows):
    run = load(name)
    streams = clockstreams(run, name)
    tables = {}
    for floor, refresh in [(0, 0), (4096, 0), (0, 512), (4096, 512)]:
        h = probe(run, streams, pages, windows, floor, refresh)
        tables[floor, refresh] = h
        print(name, floor, refresh, len(h), flush=True)
        report(name, run, h, tables[0, 0], 65536)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("pages", type=int)
    p.add_argument("windows", type=int)
    main(**vars(p.parse_args()))
