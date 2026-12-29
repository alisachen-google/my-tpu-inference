"""Compare decode batch sizes and row headroom from archived logs.

Run from the directory containing exact-<profile>.<role>.events.gz, avg29 and
<profile>.r28 client exports. BASE should point at a directory containing stall/.
First-track events are produced by first_track.py and load_programs.py.
These labels apply to precisely the builds listed below. Do not extrapolate
program split numbers to a new kernel. Output is aggregate only.
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import csv, json, os, sys
from chip_time29 import window, client
from load_programs import read_events
import dstat29

SPECS = {
    "peer": (0, 206221),
    "f28-pp80-1": (14, 587304),
    "f29-pp88-1": (12, 558430),
    "f29-pp80-1": (8, 698502),
}


def tracks(profile, role):
    unified = profile == "peer"
    fn = "exact-" + ("ref29" if unified else profile) + "." + role
    samples = json.loads(Path(fn + ".avg29").read_bytes())
    tested = []
    for _, run, _, unique, split, purity, seen, _, *rest in samples:
        if (
            rest[-1] >= 2
            and unique == 1
            and run.is_integer()
            and purity == 1
            and seen >= 25
        ):
            tested.append((run <= 4) == (split <= (5 if unified else 9)))
    assert len(tested) >= 100 and fmean(tested) > 0.98
    start, end = window(profile)
    lo, hi = start * 1e6, end * 1e6
    offset = int(start // 86400) * 86400
    assert offset == int(end // 86400) * 86400
    events = read_events(fn + ".events.gz")
    marker = "ops_L1933_split" if unified else "unquant_"
    out = Counter(verified=len(tested), disagree=tested.count(False))
    stats = defaultdict(Counter)
    for ts, name, dur in events:
        if ts >= hi or ts < lo or not name.startswith(marker):
            continue
        split = int(name.split("split")[1].split("_")[0])
        if unified and split >= 17:
            continue
        if unified:
            assert 2 <= split <= 16
        else:
            assert split % 2 == 1 and 3 <= split <= 29
        sec = int(ts / 1e6) - offset
        group = (
            "small"
            if split <= (5 if unified else 9)
            else ("medium" if split <= (9 if unified else 17) else "large")
        )
        x = Counter(calls=1, main_ms=dur / 1000)
        x[group] = 1
        x[group + "_ms"] = dur / 1000
        stats[sec].update(x)
        out.update(x)
    return out, stats


def queue(profile, role):
    source = Path.cwd()
    try:
        os.chdir(os.environ["BASE"])
        rows = defaultdict(list)
        for rec in dstat29.dlogs(profile, role):
            rows[rec[0]].append(rec)
        assert rows
        return rows
    finally:
        os.chdir(source)


def classify(row, cap, peer):
    _, running, _, _, _, pend, transfer, ready, live = row
    assert running <= cap and transfer <= cap * 2
    if running == cap:
        return "full"
    if ready:
        return "ready"
    if pend:
        if transfer == 2 * cap:
            return "metadata"
        return "pending_other"
    if peer is None:
        return "peer_unknown"
    if peer >= 8:
        return "peer_8plus"
    if peer > 0:
        return "peer_1to7"
    return "both_empty"


def record(profile):
    cap, calls = SPECS[profile]
    roles = ["decode", "decode2"] if cap else ["unified"]
    buckets = defaultdict(Counter)
    rows = {role: queue(profile, role) for role in roles if cap}
    summary = Counter()
    for role in roles:
        agg, seconds = tracks(profile, role)
        summary.update(agg)
        print(
            profile,
            role,
            "calls",
            agg["calls"],
            "small",
            round(100 * agg["small"] / agg["calls"], 2),
            "checked",
            agg["verified"],
            agg["disagree"],
            flush=True,
        )
        if not cap:
            continue
        other = rows["decode2" if role == "decode" else "decode"]
        for sec, logs in rows[role].items():
            peer = fmean(x[5] for x in other[sec]) if sec in other else None
            count = len(logs)
            for row in logs:
                category = classify(row, cap, peer)
                item = Counter(
                    observed_s=1,
                    free_row_s=cap - row[1],
                    run=row[1],
                    pend=row[5],
                    xf=row[6],
                    over_nominal=row[-1] > 3 * cap,
                    running_low=row[1] <= 4,
                    backlog=row[5] > 0,
                )
                item.update(seconds[sec])
                for key, val in item.items():
                    buckets[role, category][key] += val / count
    print(
        "combined",
        profile,
        summary["calls"],
        calls,
        "small medium large count %, small main %, small medium large main ms, validation",
        *[
            round(100 * summary[k] / summary["calls"], 2)
            for k in ("small", "medium", "large")
        ],
        round(100 * summary["small_ms"] / summary["main_ms"], 2),
        *[
            round(summary[k + "_ms"] / max(1, summary[k]), 3)
            for k in ("small", "medium", "large")
        ],
        summary["verified"],
        summary["disagree"],
    )
    assert abs(summary["calls"] - calls) <= 4
    out = []
    out.append(dict(profile=profile, worker="all", state="programs", **summary))
    if cap:
        total = Counter()
        for (role, tag), vals in sorted(buckets.items()):
            out.append(dict(profile=profile, worker=role, state=tag, **vals))
            total.update(vals)
        assert (
            abs(total["run"] + total["free_row_s"] - cap * total["observed_s"]) < 1e-4
        )
        for tag in [
            "all",
            "metadata",
            "pending_other",
            "peer_8plus",
            "peer_1to7",
            "both_empty",
            "peer_unknown",
            "ready",
            "full",
        ]:
            c = sum(
                (
                    v
                    for (_, state), v in buckets.items()
                    if tag == "all" or state == tag
                ),
                Counter(),
            )
            if c:
                print(
                    "state",
                    profile,
                    tag,
                    *[round(c[k], 2) for k in ["observed_s", "free_row_s"]],
                    *[round(c[k] / c["observed_s"], 3) for k in ["run", "pend", "xf"]],
                    round(c["calls"]),
                    round(100 * c["small"] / max(1, c["calls"]), 2),
                )
        assert total["calls"] <= summary["calls"] + 1
        for role in roles:
            c = sum((v for (w, state), v in buckets.items() if role == w), Counter())
            print(
                "side",
                profile,
                role,
                *[
                    round(c[k] / c["observed_s"], 3)
                    for k in ["run", "pend", "xf", "backlog"]
                ],
                round(c["free_row_s"], 2),
            )
        a, b = window(profile)
        print(
            "sampled time, fraction of calls, mean vacancies per combined second, client streams",
            *[
                round(x, 5)
                for x in (
                    total["observed_s"] / (b - a) / 2,
                    total["calls"] / summary["calls"],
                    2 * total["free_row_s"] / total["observed_s"],
                    sum(r.generation for r in client(profile)) / (b - a),
                )
            ],
        )
    return out


def main(output):
    records = [v for profile in SPECS for v in record(profile)]
    columns = ["profile", "worker", "state"] + sorted(
        set().union(*(r.keys() for r in records)) - {"profile", "worker", "state"}
    )
    with Path(output).open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    main(sys.argv[1])
