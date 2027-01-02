"""Integrate Perfetto TPU event unions per rank over the actual AgentX window.

Input paths are relative to the private run directory. A program interval
is elapsed time on an execution trace, not an MXU utilization counter.
Report the union on each core independently and then take the mean over
eight cores per host. Forward, non-forward and no recorded program are
mutually exclusive. Timing of commands in flight at the host is separate.
"""

import argparse
from array import array
from collections import defaultdict, Counter
from pathlib import Path
import csv
import datetime as dt
import gzip
import json
import re
import statistics as st

import numpy as np
import orjson


def pieces(f, size=2**21, max_record=2**26):
    lead = f.read(1)
    if lead != b'[':
        raise ValueError("Expected event array")
    buf = b''
    seen = False
    while True:
        b = f.read(size)
        if not b:
            block = orjson.loads(b'['+buf)
            if not isinstance(block, list) or (seen and not block):
                raise ValueError("Missing final record")
            if not all(isinstance(e,dict) for e in block):
                raise TypeError("Object expected")
            if block:
                yield block
            break
        buf += b
        if len(buf) > max_record + size:
            raise ValueError("Record larger than stream batch")
        # Try boundaries only. A valid array ending here proves it was
        # not a delimiter inside a nested object or quoted string.
        end = buf.rfind(b'},{')
        for _ in range(80):
            if end < 0:
                break
            try:
                block = orjson.loads(b'['+buf[:end+1]+b']')
            except orjson.JSONDecodeError:
                end = buf.rfind(b'},{', 0, end+2)
                continue
            if not block or not all(isinstance(e,dict) for e in block):
                raise TypeError("Object expected")
            seen = True
            yield block
            buf = buf[end+2:]
            break


ORDER = (
    "0x0x0_TC0",
    "0x0x0_TC1",
    "0x1x0_TC0",
    "0x1x0_TC1",
    "1x1x0_TC0",
    "1x1x0_TC1",
    "1x0x0_TC0",
    "1x0x0_TC1",
)


def edges(n):
    raw = []
    with Path("perreq", n + ".jsonl").open("rb") as f:
        for line in f:
            m = orjson.loads(line)["metadata"]
            if m["benchmark_phase"] == "profiling" and not m["was_cancelled"]:
                raw.append((m["request_start_ns"], m["request_end_ns"]))
    b = min(q[0] for q in raw) // 1000
    e = (max(q[1] for q in raw) + 999) // 1000
    saved = json.loads(Path("stall", n + ".digest.json").read_text())
    assert len(raw) == saved["good"] == saved["profiled"] and not saved["output_error"]
    assert abs((e - b) / 1e6 - saved["secs"]) < 0.011
    return b, e


def bucket(k):
    if "fwd" not in k:
        return "mul" if k == "tt_jit_mul" else "other"
    if k.startswith(("unquant_", "muse_spark_")):
        return "target"
    if k.startswith(("dflash_", "dflash_draft_worker_")):
        return "draft"
    return "other_forward"


def parse(n, lo, hi):
    tracks = {}
    sources = {}
    owners = {}
    intervals = defaultdict(lambda: defaultdict(lambda: array("q")))
    ops = Counter()
    labels = {}
    with gzip.open(Path("stall", n + ".trace.json.gz"), "rb") as f:
        for block in pieces(f):
            for x in block:
                if x.get("ph") == "M":
                    if x["name"] == "process_name" and (str(x["pid"]).startswith("sglang-server") or str(x["pid"]).endswith("/sglang-server")):
                        field = x["args"]["name"].split("/")[0]
                        g = re.search(r"(decode|prefill)-(\d+)$", field)
                        assert g
                        sources[x["pid"]] = ("P" if g[1] == "prefill" else "D") + g[2]
                    elif x["name"] == "thread_name" and x["args"]["name"].startswith(
                        "tpu-execution:"
                    ):
                        tid = x["pid"], x["tid"]
                        assert tid not in tracks
                        tracks[tid] = x["args"]["name"].split(":")[-1]
                    continue
                if x.get("ph") != "X":
                    continue
                tid = (x["pid"], x["tid"])
                if tid not in tracks:
                    continue
                t = x["ts"]
                e = t + x["dur"]
                if t >= hi or e <= lo or e <= t:
                    continue
                op = x["name"]
                assert not op.startswith("Compile:")
                if op not in labels:
                    labels[op] = bucket(op)
                g = labels[op]
                a = intervals[tid][g]
                a.append(max(t, lo) - lo)
                a.append(min(e, hi) - lo)
                ops[sources[x["pid"]], g] += 1
    assert len(tracks) == len(sources) * 8 and len(set(sources.values())) == len(
        sources
    )
    for tid, core in tracks.items():
        key = (sources[tid[0]], ORDER.index(core))
        assert key not in owners and tid in intervals
        owners[key] = intervals[tid]
    assert all((r, i) in owners for r in sources.values() for i in range(8))
    return owners, ops


def union(x):
    if len(x) == 0:
        return x
    assert np.all(x[:, 0] < x[:, 1])
    if len(x) > 1 and (x[1:, 0] < x[:-1, 0]).any():
        x = x[x[:, 0].argsort(kind="stable")]
    done = np.maximum.accumulate(x[:, 1])
    ix = np.flatnonzero(x[1:, 0] > done[:-1]) + 1
    starts = x[np.r_[0, ix], 0]
    stops = done[np.r_[ix - 1, len(x) - 1]]
    assert (starts < stops).all() and (starts[1:] > stops[:-1]).all()
    return np.column_stack((starts, stops))


def seconds(x):
    return int((x[:, 1] - x[:, 0]).sum()) / 1e6


def series(x, off, nb):
    def integral(v):
        whole, frac = np.divmod(v + off, 1000000)
        return (
            np.cumsum(np.bincount(whole, minlength=nb + 1))[:nb]
            - np.bincount(whole, frac / 1e6, minlength=nb + 1)[:nb]
        )

    y = integral(x[:, 0]) - integral(x[:, 1])
    assert min(y) > -1e-8 and max(y) < 1.0000001 and abs(y.sum() - seconds(x)) < 1e-6
    return y


def queue(n, lo, hi):
    sample = defaultdict(list)
    with gzip.open(Path("stall", n + ".prefill.gz"), "rt", errors="replace") as f:
        for line in f:
            if "Prefill batch" not in line or (
                " PP0 " not in line[:48] and " TP0 " not in line[:48]
            ):
                continue
            t = int(
                dt.datetime.fromisoformat(line[1:20])
                .replace(tzinfo=dt.timezone.utc)
                .timestamp()
            )
            if lo <= t < hi:
                sample[t].append(float(re.search(r"#queue-req: ([\d.]+)", line)[1]))
    result = np.full(hi - lo + 1, -1.0)
    last = lo - 8
    for t in range(lo, hi):
        if sample[t]:
            last = t
            avg = st.mean(sample[t])
        if t - last <= 2:
            result[t - lo] = avg
    return result


def show(n, out):
    lo, hi = edges(n)
    dur = (hi - lo) / 1e6
    data, ops = parse(n, lo, hi)
    off = lo % 1000000
    nb = hi // 1000000 - lo // 1000000 + 1
    rows = []
    S = defaultdict(list)
    for (role, rank), d in sorted(data.items()):
        groups = {
            g: np.frombuffer(a, dtype=np.int64).reshape(-1, 2) for g, a in d.items()
        }
        fw = union(
            np.concatenate(
                [
                    a
                    for g, a in groups.items()
                    if g in ("target", "draft", "other_forward")
                ]
            )
        )
        allx = union(np.concatenate(list(groups.values())))
        totals = {k: seconds(union(x)) for k, x in groups.items()}
        span = seconds(allx)
        # Same-category program events can be nested within a rank.
        raw_overlap = sum(seconds(x) for x in groups.values()) - span
        if raw_overlap > 1e-5:
            print(n, role, rank, "raw duplicate seconds", raw_overlap, flush=True)
        row = dict(
            name=n,
            role=role,
            rank=rank,
            seconds=dur,
            busy=span,
            forward=seconds(fw),
            other=span - seconds(fw),
            empty=dur - span,
            target=totals.get("target", 0),
            draft=totals.get("draft", 0),
            helper=totals.get("other_forward", 0),
            mul=totals.get("mul", 0),
            overlap=sum(totals.values()) - span,
        )
        assert abs(row["overlap"]) < 1e-5, "program categories overlap"
        rows.append(row)
        S[role, "forward"].append(series(fw, off, nb))
        S[role, "busy"].append(series(allx, off, nb))
    periods = queue(n, lo // 1000000, hi // 1000000)
    fields = "forward busy target draft helper mul other empty overlap".split()
    qrows = []
    for role in sorted(set(r["role"] for r in rows)):
        r = [v for v in rows if v["role"] == role]
        assert len(r) == 8
        print(
            n,
            role,
            round(dur, 3),
            *(f"{k}={st.mean(t[k] for t in r) * 100 / dur:.3f}" for k in fields),
            flush=True,
        )
        for tag, mask in [
            ("0-4", (periods >= 0) & (periods < 5)),
            ("5+", periods >= 5),
            ("unknown", periods < 0),
        ]:
            if not mask.any():
                continue
            row = dict(name=n, role=role, queue=tag, seconds=int(mask.sum()))
            for k in ("forward", "busy"):
                row[k] = float(np.mean(np.array(S[role, k])[:, mask]))
            qrows.append(row)
    for suf, R in [("ranks", rows), ("queue", qrows)]:
        with (out / (n + "." + suf + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(R[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(R)
    print(n, "tracks", len(rows), "events", sum(ops.values()), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("out", type=Path)
    arg.add_argument("runs", nargs="+")
    a = arg.parse_args()
    for n in a.runs:
        show(n, a.out)
