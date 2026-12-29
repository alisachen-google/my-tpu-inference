"""Compare a fixed interval from the first profiled request, using private exports.

Run with SECONDS then CHIPS,PROFILE for each of two or more clients.
The completion cut counts finished work within that many seconds. The launch
cut includes the actual drain of requests started in the window. A longer
client continues sending while that subset drains, so these are diagnostics.
"""

from pathlib import Path
import statistics
import sys

from target_mix import extract, means, p90


def show(label, rows, seconds, chips):
    vals = list(rows.values())
    details = means(vals)
    n = len(vals)
    rated = sum(t.rate > 0 for t in vals)
    print(
        label,
        n,
        rated,
        *[
            round(v, 3)
            for v in (
                seconds,
                n * details["total"] / chips / seconds,
                n * details["output"] / chips / seconds,
                p90(vals),
                details["prompt"],
                details["output"],
                details["new"],
                details["ttft"],
            )
        ],
    )


def compare(width, specs):
    clients = {}
    print("run/cut n rated duration tpc opc p90 input output new ttft_s")
    for spec in specs:
        chips, filename = spec.split(",", 1)
        turns, omitted = extract(filename)
        name = Path(filename).stem
        start = min(t.start for t in turns.values())
        end = start + width
        if max(t.end for t in turns.values()) < end:
            raise ValueError("Client ends before requested cut")
        if omitted:
            print(name, "omissions", dict(omitted))
        completed = {k: t for k, t in turns.items() if t.end <= end}
        started = {k: t for k, t in turns.items() if t.start < end}
        drain = max(t.end for t in started.values()) - start
        show(name + "/finished", completed, width, int(chips))
        show(name + "/started", started, drain, int(chips))
        clients[name] = started
    keys = set.intersection(*(set(c) for c in clients.values()))
    common = [k for k in keys if len({c[k].output for c in clients.values()}) == 1]
    rated = [k for k in common if all(c[k].rate > 0 for c in clients.values())]
    print(
        "equal-length, common rates, conversations",
        len(common),
        len(rated),
        len({k[0] for k in rated}),
    )
    for tag, rows in clients.items():
        values = [rows[k] for k in rated]
        print(
            tag,
            "matched new, TTFT, P90",
            *[
                round(x, 2)
                for x in (
                    statistics.mean(t.new for t in values),
                    statistics.mean(t.ttft for t in values),
                    p90(values),
                )
            ],
        )


if __name__ == "__main__":
    compare(float(sys.argv[1]), sys.argv[2:])
