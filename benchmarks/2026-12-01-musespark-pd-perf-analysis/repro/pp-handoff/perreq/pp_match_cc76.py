"""Compare Exos CC76 runs over equal times and over the same replay turns."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from pp_pilot_windows import stats


def read(path):
    data = {}
    with path.open("rb") as f:
        for line in f:
            j = json.loads(line)
            m, v = j["metadata"], j["metrics"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            key = tuple(m[k] for k in ("conversation_id", "turn_index", "source_trace_id",
                                       "source_outer_idx", "agent_depth"))
            assert not j.get("error") and key not in data
            i, o, t = [v[x]["value"] for x in
                       ("input_sequence_length", "output_sequence_length", "time_to_first_token")]
            itl = v.get("inter_token_latency", {}).get("value", 0)
            data[key] = (m["request_start_ns"], m["request_end_ns"], i, o, t, itl)
    return data


def evaluate(runs, names, horizon, rows, chips=None):
    a, b = [runs[n] for n in names]
    times = [min(z[0] for z in r.values()) for r in (a, b)]
    lo = max(times)
    hi = min(times) + horizon * 10**9
    assert hi > lo
    label = names[0] + "_vs_" + names[1]
    matched = sorted((k for k in a if k in b and a[k][2:4] == b[k][2:4]
                      and min(a[k][5], b[k][5]) > 0), key=str)
    for name, q in zip(names, (a, b)):
        completed = [z for z in q.values() if lo <= z[1] < hi]
        started = [z for z in q.values() if lo <= z[0] < hi]
        full = list(q.values())
        duration = (max(z[1] for z in full)-min(z[0] for z in full))/1e9
        assert horizon - 1 <= duration < horizon + 180
        for kind, seq, sec in (
            ("full", full, duration),
            ("complete", completed, (hi-lo)/1e9),
            ("start", started, (hi-lo)/1e9),
            ("equal_lengths", [q[k] for k in matched], None),
        ):
            assert seq
            val = stats(seq, sec or 1, 12 if chips is None else chips[name])
            if sec is None:
                # Isolate interactivity on a fixed set. No shared service denominator.
                del val["total"], val["output"]
            row = dict(pair=label, name=name, window=kind,
                       seconds=round(sec, 6) if sec else None,
                       mean_input=round(statistics.mean(x[2] for x in seq), 3),
                       mean_output=round(statistics.mean(x[3] for x in seq), 3))
            row.update({k: round(v, 6) for k, v in val.items()})
            rows.append(row)


def main(source, out, short_only):
    rows = []
    pairs = [("ppbz76", "ppmz76", 1200)]
    if not short_only:
        pairs += [("spepno76", "ppno76", 3600), ("speptz76", "pptz76", 3600),
                  ("ppno76", "pptz76", 3600), ("spepno76", "speptz76", 3600)]
    runs = {}
    for a, b, horizon in pairs:
        names = tuple("ex31-" + s + "-1" for s in (a, b))
        for name in names:
            if name not in runs:
                runs[name] = read(source / (name + ".jsonl"))
        evaluate(runs, names, horizon, rows)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("perreq", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--short-only", action="store_true")
    args = p.parse_args()
    main(args.perreq, args.out, args.short_only)
