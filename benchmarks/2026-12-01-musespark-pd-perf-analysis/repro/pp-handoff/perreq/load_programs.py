"""Join first-rank TPU program intervals and one-second decode load samples.

The program labels and split cutoff are specific to the two revisions in
the report. Check the printed batch association before reusing on new builds.
Call with worker type, first-track events, worker log and output path."""

import collections as c
import gzip
import re
import statistics as st
import sys
from pathlib import Path

import orjson


def read_events(f):
    return orjson.loads(gzip.open(f, "rb").read())


def load_samples(f):
    rows = c.defaultdict(list)
    rx = re.compile(
        rb"(\d\d):(\d\d):(\d\d).*? TP0 .*?Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+)"
    )
    op = gzip.open if str(f).endswith(".gz") else open
    with op(f, "rb") as src:
        for b in src:
            if b"Decode batch," not in b or b" TP0 " not in b[:60]:
                continue
            m = rx.search(b)
            if m is None:
                continue
            h, mi, s, r, nt, pct = map(float, m.groups())
            pre = re.search(rb"pre-allocated usage: ([0-9.]+)", b)
            allocated = float(pre[1]) if pre else 0
            rows[int(h * 3600 + mi * 60 + s)].append(
                (int(r), nt * max(0, 1 - allocated / pct) if pct else 0, allocated)
            )
    return rows


def extract(events, agg):
    seconds = c.defaultdict(lambda: c.defaultdict(list))
    timed = c.Counter()
    nt = c.Counter()
    prior = None
    for start, name, us in events:
        t = int(start / 1e6) % 86400
        cost = us / 1e3
        if agg:
            if name.startswith("ops_L1933_split"):
                split = int(name.split("split")[1].split("_")[0])
                tag = "target" if split < 17 else "prefill"
            elif name.startswith("ops_L483_split"):
                tag = "draft"
            elif name.startswith("spec_ops_"):
                tag = "spec"
            else:
                tag = "other"
        elif name.startswith("unquant_"):
            split = int(name.split("split")[1].split("_")[0])
            tag = "target"
        elif name.startswith("dflash_draft_worker_"):
            tag = "draft"
        elif name.startswith("block_spec_worker_"):
            tag = "spec"
        else:
            tag = "other"
        timed[tag] += cost
        nt[tag] += 1
        if tag == "target":
            seconds[t]["split"].append(split)
            if prior and prior[0] == t:
                seconds[t]["cycle"].append((start - prior[1]) / 1e3)
            prior = (t, start)
        if tag == "prefill":
            for sec in range(t, int((start + us) / 1e6) % 86400 + 1):
                seconds[sec]["contains_p"].append(cost)
        if tag != "other":
            seconds[t][tag].append(cost)
    print(
        "program count",
        dict(nt),
        "sum seconds",
        {k: round(v / 1e3, 2) for k, v in timed.items()},
    )
    return seconds


def match(sec, logs):
    ans = []
    for t, q in sec.items():
        if t not in logs or len(q["target"]) < 15 or len(q["draft"]) < 15:
            continue
        k = c.Counter(q["split"])
        split, count = k.most_common(1)[0]
        r, nt, pre = zip(*logs[t])
        values = [
            st.fmean(q[f]) if q[f] else 0 for f in ("target", "draft", "spec", "cycle")
        ]
        ans.append(
            [
                t,
                st.fmean(r),
                st.fmean(nt),
                len(set(r)),
                split,
                count / len(q["target"]),
                len(q["target"]),
                bool(q["contains_p"]),
                *values,
                len(r),
            ]
        )
    return ans


def main():
    tag, trace, server, dest = sys.argv[1:]
    s = extract(read_events(trace), tag == "unified")
    z = match(s, load_samples(server))
    print(
        "load association",
        c.Counter((e[4], e[1]) for e in z if e[3] == 1 and e[5] == 1).most_common(14),
    )
    Path(dest).write_bytes(orjson.dumps(z))


if __name__ == "__main__":
    main()
