"""Check client stream visibility against a real static PP8 and TP8 trace.

Inputs are private. Never print document ids, text, model outputs, or hashes.
A short receiver span rules out timing the whole generation when no recorded
sequence of target starts can be so short, even granting two boundary steps.
No attribution to any particular buffering layer is possible from this check.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np
import orjson

from greedy_trace53 import VERIFY, TARGET, DRAFT, spans
from static_turn50 import stats, timing


def visible(path):
    rows = {}
    with gzip.open(path, "rb") as f:
        for line in f:
            for part in line.split(b"PDBENCH ")[1:]:
                r = json.JSONDecoder().raw_decode(part.decode())[0]
                if r.get("kind") != "row" or not re.fullmatch(
                    "long[1-6]", r.get("phase", "")
                ):
                    continue
                k = int(r["phase"][4:]), r["i"]
                item = (
                    r["osl"],
                    r["isl"],
                    r["span"],
                    r["ttft"],
                    r["finish"] == "length",
                    r["prompt"],
                )
                if rows.setdefault(k, item) != item:
                    raise ValueError("conflicting measurements")
    return rows


def trace(path):
    with gzip.open(path, "rb") as f:
        records = orjson.loads(f.read())
    tracks = {
        (e["pid"], e["tid"])
        for e in records
        if e.get("ph") == "M"
        and e["name"] == "thread_name"
        and e["args"]["name"].startswith("tpu-execution:")
    }
    streams = defaultdict(list)
    for e in records:
        k = (e.get("pid"), e.get("tid"))
        if e.get("ph") == "X" and k in tracks:
            streams[k].append((e["ts"], e["dur"], e["name"]))
    d = []
    p = []
    for v in streams.values():
        v.sort()
        if any(e[2].startswith(VERIFY) for e in v):
            d.append(v)
        else:
            p.append([e for e in v if e[2].startswith(("muse_spark_L", "unquant_L"))])
    if len(p) != 8 or len(d) != 8:
        raise ValueError("expected 8 PP and 8 TP streams")
    return p, d


def check_width(osl, span, starts, width):
    """Fastest observed spread on any rank for N-2 target starts."""
    if width < 1 or osl < 1 or span < 0:
        raise ValueError("bad request")
    count = -(-(osl - 1) // width) - 2
    if count <= 1:
        return False
    gaps = count - 1
    if not starts or any(len(t) <= gaps for t in starts):
        raise ValueError("insufficient target coverage")
    fastest = min(np.min(t[gaps:] - t[:-gaps]) for t in starts)
    if not np.isfinite(fastest) or fastest <= 0:
        raise ValueError("invalid target times")
    return bool(span * 1e6 + 1 < fastest)


def hold_records(path):
    pattern = re.compile(
        rb"^\[(20..-..-.. ..:..:..) TP0 [^\]]+\] Raiden pipeline room (\d+): this decode holds (\d+) tokens, receives (\d+) pages"
    )
    result = {}
    with gzip.open(path, "rb") as f:
        for line in f:
            if b"this decode holds" not in line:
                continue
            m = pattern.match(line)
            if not m:
                continue
            when = (
                datetime.fromisoformat(m[1].decode())
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            if m[2] in result:
                raise ValueError("duplicate room")
            result[m[2]] = when, int(m[3])
    return list(result.values())


def assign_holds(hold, windows, turns):
    """Require unique attribution to the selected set, allowing internal edges."""
    result = []
    ambiguous = 0
    for stamp, n in hold:
        matches = {
            i + 1 for i, (a, b, _) in enumerate(windows) if stamp < b and stamp + 1 > a
        }
        if not matches.intersection(turns):
            continue
        if (
            matches.difference(turns)
            or stamp < windows[0][0]
            or stamp + 1 > windows[-1][1]
        ):
            ambiguous += 1
        else:
            result.append(n)
    return result, ambiguous


def side(prefix, turns, width, page):
    client = Path(prefix + ".static.gz")
    windows = timing(client)
    selected = [windows[t - 1] for t in turns]
    stats_p = stats(Path(prefix + ".prefill.gz"), windows)
    server = Counter()
    for i in turns:
        server.update(stats_p["rounds"][i - 1]["server"])
    records = visible(client)
    order = [(j, k) for j in turns for k in range(24)]
    r = [records[k] for k in order]
    if (
        len(r) != len(turns) * 24
        or page < 1
        or any(o <= 1 or s <= 0 or not np.isfinite(s) for o, _, s, *_ in r)
    ):
        raise ValueError("expected positive client stream durations")
    if any(t[4] for t in r):
        raise ValueError("truncated request")
    rates = np.array([(o - 1) / s for o, _, s, *_ in r]).reshape(len(turns), 24)
    p, d = trace(prefix + ".trace.json.gz")

    def during(t):
        return any(a * 1e6 <= t < b * 1e6 for a, b, _ in selected)

    clean = [[e for e in v if during(e[0])] for v in d]
    counts = [
        Counter(
            i
            for _, _, name in v
            for i, label in enumerate((DRAFT, TARGET, VERIFY))
            if name.startswith(label)
        )
        for v in clean
    ]
    # Accept a single boundary program when rank clocks straddle a turn.
    progs = [x[1] for x in counts]
    if max(progs) - min(progs) > 1 or any(
        max(c.values()) - min(c.values()) > 1 or len(c) != 3 for c in counts
    ):
        raise ValueError("program count mismatch")
    starts = [
        np.array([ts for ts, _, name in v if name.startswith(TARGET)]) for v in clean
    ]
    censored = [check_width(o, s, starts, width) for o, _, s, *_ in r]
    lower = [check_width(o, s, starts, 2 * width) for o, _, s, *_ in r]
    triples = []
    for v in d:
        cycle = []
        for a, b, _ in selected:
            cycle.extend(spans(v, a * 1e6, b * 1e6)[0])
        triples.append(np.asarray(cycle))
    median = np.median([np.median(x, axis=0) for x in triples], axis=0)
    mean = np.median([x.mean(axis=0) for x in triples], axis=0)
    pc = [np.array([t[1] for t in v if during(t[0])]) for v in p]
    hold = hold_records(Path(prefix + ".decode.gz"))
    held, ambiguous = assign_holds(hold, windows, turns)
    assert all(h > 0 and h % page == 0 for h in held)
    sent = sum(-(-x[1] // page) for x in r) - sum(held) // page
    duration = sum(t[2]["wall"] for t in selected)
    tok = sum(x[0] for x in r)
    tail = np.argsort(rates.ravel())[: int(np.ceil(rates.size * 0.1))]
    out = dict(
        requests=len(r),
        output=tok,
        wall_s=round(duration, 3),
        ttft_s=round(float(np.mean([t[3] for t in r])), 3),
        below5ms_100plus=sum(o >= 100 and s < 0.005 for o, _, s, *_ in r),
        client_rate_p10=round(float(np.percentile(rates, 10)), 2),
        impossible_full_spans=sum(censored),
        slow_ten_pct_under_bound=sum(censored[i] for i in tail),
        under_double_width_bound=sum(lower),
        rank_targets=[min(progs), max(progs)],
        rank_cycles=[min(map(len, triples)), max(map(len, triples))],
        cycle_draft_target_verify_gap_us=dict(
            rank_median=median.round(2).tolist(), rank_mean=mean.round(2).tolist()
        ),
        tp_busy_s=round(
            float(
                np.median(
                    [
                        sum(
                            dur
                            for _, dur, name in v
                            if name.startswith((DRAFT, TARGET, VERIFY))
                        )
                        / 1e6
                        for v in clean
                    ]
                )
            ),
            3,
        ),
        pp_mean_forward_s=round(float(np.mean([q.sum() / 1e6 for q in pc])), 3),
        pp_calls=[min(map(len, pc)), max(map(len, pc))],
        pp_new=server["tokens"],
        pp_ambiguous=stats_p["ambiguous"].get("tokens", 0),
        positive_holds=len(held),
        boundary_records=ambiguous,
        incoming_pages=sent if ambiguous == 0 else None,
        tokens_per_target=round((tok - len(r)) / float(np.median(progs)), 4),
    )
    return out, rates, [(row[1], row[5]) for row in r]


def paired(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("expected matched turn by document")
    # Draw documents with replacement. Retain turn order and both arms.
    ii = np.random.default_rng(68).integers(a.shape[1], size=(10000, a.shape[1]))
    x = np.percentile(np.stack([a, b])[:, :, ii], 10, axis=(1, 3))
    return np.percentile(100 * (x[1] / x[0] - 1), [2.5, 50, 97.5]).round(2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--turns", type=int, nargs="+", default=[2, 3, 5, 6])
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--width", type=int, required=True)
    args = ap.parse_args()
    if len(set(args.turns)) != len(args.turns) or not set(args.turns) <= set(
        range(1, 7)
    ):
        raise ValueError("invalid rounds")
    r = []
    for prefix in (args.base, args.candidate):
        s = side(prefix, args.turns, args.width, args.page)
        print(json.dumps(s[0]), flush=True)
        r.append(s)
    if r[0][2] != r[1][2]:
        raise ValueError("documents or input lengths differ")
    print(
        "client p10 relative change (%) by fixed document resampling",
        paired(r[0][1], r[1][1]),
    )


if __name__ == "__main__":
    main()
