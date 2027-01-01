"""Stage and decoder requirements at a matched price and interactivity.

Run in the directory with perreq/ and stall/. Durations and mean rates are
observations. Target scaling and queue excursions use a fixed-work counterfactual
and do not model routing, changes to cache contents or closed-loop backpressure.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from cost_curve30 import GPU, TPU, linear
from target_mix import extract, p90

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


def curve(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2 or len({r["date"] for r in rows}) != 1:
        raise ValueError("Use one dated reference")
    pairs = sorted(
        (float(r["p90"]), float(r["tokens_per_gpu"]) * TPU / GPU) for r in rows
    )
    if not all(x[0] < y[0] and x[1] > y[1] > 0 for x, y in zip(pairs, pairs[1:])):
        raise ValueError("Expected monotone reference")
    return tuple(zip(*pairs))


def requirements(rate, target, decoders, to_decoders):
    """One P and identical chip counts per P/D worker."""
    if any(x <= 0 or not np.isfinite(x) for x in (rate, target, decoders, to_decoders)):
        raise ValueError("Invalid rate or worker count")
    factor = target / rate * (1 + to_decoders) / (1 + decoders)
    return factor, factor * decoders / to_decoders


def bins(start, end, seconds):
    """Exact one-second intersection of non-overlapping forward runs."""
    if seconds <= 0 or len(start) != len(end) or not len(start):
        raise ValueError("Invalid extent")
    a = np.clip(np.asarray(start, dtype=np.float64), 0.0, seconds)
    b = np.clip(np.asarray(end, dtype=np.float64), 0.0, seconds)
    if not np.all(a <= b) or np.any(a[1:] < b[:-1] - 1e-6):
        raise ValueError("Forward runs overlap or are unsorted")

    def primitive(times):
        idx = np.floor(times).astype(int)
        active = np.cumsum(np.bincount(idx, minlength=1 + seconds))[:-1]
        return (
            active - np.bincount(idx, weights=times - idx, minlength=1 + seconds)[:-1]
        )

    values = primitive(a) - primitive(b)
    if (
        abs(values.sum() - (b - a).sum()) > 1e-5
        or np.min(values) < -1e-6
        or np.max(values) > 1.000001
    ):
        raise ValueError("Invalid stage coverage")
    return np.clip(values, 0.0, 1.0)


def traces(path, start, seconds):
    devices = {k: [] for k in ORDER}
    with path.open() as f:
        for line in f:
            if not line.rstrip().endswith("_fwd"):
                continue
            dev, _, left, right, opname = line.rstrip().split("\t")
            a, b = float(left) - start, float(right) - start
            if a < seconds and b > 0:
                if not opname.startswith(("muse_spark", "unquant", "dflash")):
                    raise ValueError("Unexpected timed forward operator " + opname)
                devices[dev].append((a, b))
    return np.stack([bins(*zip(*sorted(devices[d])), seconds) for d in ORDER])


def excursions(demand, service=1.0):
    """Unserved seconds at each boundary if work is offered in observed order."""
    x = np.asarray(demand)
    if (
        x.ndim != 1
        or not len(x)
        or not np.all(np.isfinite(x))
        or not np.all(x >= 0)
        or not 0 < service <= 1
    ):
        raise ValueError("Invalid work series")
    w = np.r_[0.0, np.cumsum(x - service)]
    return (w - np.minimum.accumulate(w))[1:] / service


def seconds(s):
    h, m, t = map(int, s.split(":"))
    return 3600 * h + 60 * m + t


def analyze(name, directory, reference, ratios, trace=True):
    def read(s):
        return json.loads(Path("stall", f"{name}.{s}.json").read_text())

    d, summary, tracks = read("digest"), read("perfqueue"), read("perfetto")
    assert d["secs"] >= 3599 and d["output_error"] == 0 and d["profiled"] == d["good"]
    turns, missing = extract(Path("perreq", name + ".jsonl"))
    assert not missing and len(turns) == d["good"]
    v = list(turns.values())
    p = p90(v)
    assert abs(p - d["p90"]) < 0.011
    baseline_d = sum(len(v["track"]) == 8 and k != "0-0" for k, v in tracks.items())
    assert baseline_d >= 1
    chips = 4 * (1 + baseline_d)
    tpc = sum(t.total for t in v) / d["secs"] / chips
    assert abs(tpc - d["tpc"]) < 0.12, (name, baseline_d, tpc, d["tpc"])
    tpc = d["tpc"]
    otps = sum(t.output for t in v) / d["secs"] / chips
    target = linear(*reference, p)
    start, stop = map(
        seconds, Path("stall", name + ".collect.txt").read_text().split()[2:5:2]
    )
    length = stop - start
    assert length == summary["full"][0] and abs(length - d["secs"]) < 1.1
    by_device = {v[0]: v[2] / 100 for v in tracks["0-0"]["track"]}
    stage = np.array([by_device[k] for k in ORDER])
    assert abs(stage.mean() - summary["full"][1]) < 0.00015
    if trace:
        per_s = traces(directory / (name + ".runs.tsv"), start, length)
        assert np.allclose(per_s.mean(axis=1), stage, atol=0.00015)
        stage = per_s.mean(axis=1)
    j = int(stage.argmax())
    deep = summary["5+"][1]
    for r in ratios:
        required, per_d = requirements(tpc, target, baseline_d, r)
        p_work = required * stage[j]
        out = dict(
            run=name,
            observed_d=baseline_d,
            proposed_d=r,
            p90=p,
            tpc=tpc,
            output=otps,
            target=target,
            observed_mean=stage.mean(),
            busiest=j,
            observed_peak=stage[j],
            observed_deep=deep,
            per_d_required=per_d,
            total_required=required,
            mean_required=stage.mean() * required,
            peak_required=p_work,
            max_p_work_growth=1 / p_work - 1,
            deep_mean_work_growth=deep / (stage.mean() * required) - 1,
            output_if_same_mix=otps * target / tpc,
        )
        if trace:
            # A smoothed demand within each one-second interval assumes the
            # original cadence and perfect utilization whenever work exists.
            x = per_s[j] * required
            rolling = np.convolve(x, np.ones(60) / 60, mode="valid")
            debt = excursions(x)
            out.update(
                overload60_share=(rolling > 1.0).mean(),
                peak60=rolling.max(),
                p90_backlog_s=np.quantile(debt, 0.9),
                maximum_backlog_s=debt.max(),
                final_backlog_s=debt[-1],
            )
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    ref = curve(args.reference)
    rows = [
        r
        for name in args.names
        for r in analyze(name, args.runs, ref, args.ratios, not args.summary_only)
    ]
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(
        {
            k: (round(float(v), 7) if isinstance(v, (float, np.floating)) else v)
            for k, v in r.items()
        }
        for r in rows
    )


if __name__ == "__main__":
    main()
