"""Device-cycle service sensitivity. All durations are milliseconds.

Read rank_cycle29 and pjrt_submission29 extracts plus stable30 row votes.
One cycle is a target start to the next target start for the same D. A full
reference uses *that worker's* measured mean time when both launches have
the maximum row count. No trace time is removed. These are projections at
fixed mix, availability and interactivity, never new measured throughput.
"""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cost_curve30 import GPU, TPU, linear, read
from pjrt_submission29 import normalize


def mappings(path):
    result = []
    for line in path.read_text().splitlines():
        if line.startswith("program observations by rows "):
            votes = ast.literal_eval(line.split("rows ", 1)[1])
            labels = {
                int(k): next(iter(v))
                for k, v in votes.items()
                if len(v) == 1 and sum(v.values()) >= 5
            }
            result.append(labels)
    if not result:
        raise ValueError("missing row mapping")
    return result


def extract(stub, mapping):
    tr = np.load(stub + ".rank29.npy", mmap_mode="r")
    missing = np.zeros(len(tr), dtype=bool)
    _, _, program, ok = normalize(stub, tr, True, missing_start=missing)
    assert np.all(ok == (tr[:, :, 2].min(1) > 0))
    if not set(map(int, np.unique(program[ok]))) <= set(mapping):
        raise ValueError("unmapped target program")
    rows = np.zeros(len(tr), np.int64)
    for program_id, n in mapping.items():
        rows[program == program_id] = n
    a = tr[:, :, 2].max(1)
    b = tr[:, :, 3].max(1)
    c = tr[:, :, 0].max(1)
    d = tr[:, :, 1].max(1)
    ii = np.flatnonzero(ok[1:] & ok[:-1] & ~missing[1:] & ~missing[:-1])
    jj = ii + 1
    assert len(ii) > 0 and np.all(rows[ii] > 0) and (np.diff(a[ok]) > 0).all()
    ms = (a[jj] - a[ii]) / 1000
    main = (b[ii] - a[ii]) / 1000
    draft = (d[jj] - c[jj]) / 1000
    assert min(ms) > 0 and min(main) > 0 and min(draft) > 0
    return np.stack((a[ii] / 1e6, ms, rows[ii], rows[jj], main, draft), axis=1)


def account(x, cap, long_ms=100):
    if len(x) == 0 or long_ms <= 0:
        raise ValueError("empty trace or time limit")
    _, ms, r, s, main, draft = x.T
    if not (
        np.isfinite(x).all()
        and (ms > 0).all()
        and np.all((r >= 1) & (r <= cap) & (s >= 1) & (s <= cap))
    ):
        raise ValueError("invalid cycle")
    groups = dict(
        full=(r == s) & (r == cap) & (ms < long_ms),
        partial=(r == s) & (r < cap) & (ms < long_ms),
        switch=(r != s) & (ms < long_ms),
        pause=ms >= long_ms,
    )
    assert (np.sum(list(groups.values()), axis=0) == 1).all()
    if not groups["full"].any():
        raise ValueError("missing full cycles")
    full_cost = np.mean(ms[groups["full"]])
    ref_rate = cap / full_cost
    summary = Counter()
    summary.update(
        ms=float(ms.sum()),
        rows=int(r.sum()),
        cycles=len(x),
        if_full=float(ref_rate * ms.sum()),
        negative_gaps=int((main + draft > ms).sum()),
    )
    for name, take in groups.items():
        summary.update(
            {
                name + "_" + key: float(val)
                for key, val in dict(
                    n=take.sum(),
                    ms=ms[take].sum(),
                    rows=r[take].sum(),
                    main=main[take].sum(),
                    draft=draft[take].sum(),
                    extra=np.sum(ref_rate * ms[take] - r[take]),
                ).items()
            }
        )
    assert abs(summary["full_extra"]) < 1e-5
    return summary


def result(frames, cap, elapsed, output, p90, tpc, threshold, long_ms=100):
    agg = Counter()
    for frame in frames:
        agg.update(account(frame, cap, long_ms))
    n = len(frames)
    assumed_al = output / agg["rows"]
    estimated = tpc * agg["if_full"] / agg["rows"]
    out = dict(
        cycles=agg["cycles"],
        rows=agg["rows"],
        coverage=agg["ms"] / (n * 1000 * elapsed),
        mean_full=agg["full_ms"] / agg["full_n"],
        implied_al=assumed_al,
        p90=p90,
        tpc=tpc,
        tie=threshold,
        required_pct=100 * (threshold / tpc - 1),
        all_full_tpc=estimated,
        remaining_pct=100 * (threshold / estimated - 1),
        full_main=agg["full_main"] / agg["full_n"],
        full_draft=agg["full_draft"] / agg["full_n"],
        residual_fraction=100
        * (1 - (agg["full_main"] + agg["full_draft"]) / agg["full_ms"]),
        negative_gaps=agg["negative_gaps"],
    )
    for key in ("partial", "switch", "pause"):
        out[key + "_time_pct"] = 100 * agg[key + "_ms"] / agg["ms"]
        out[key + "_gain_pct"] = 100 * agg[key + "_extra"] / agg["rows"]
    growth = out["partial_gain_pct"] + out["switch_gain_pct"] + out["pause_gain_pct"]
    assert abs(estimated / tpc - 1 - growth / 100) < 1e-6
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("profiles", type=Path)
    p.add_argument("stable", type=Path)
    p.add_argument("stall", type=Path)
    p.add_argument("vr", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    votes = mappings(a.stable)
    cap = max(max(v.values()) for v in votes)
    frames = []
    for i, m in enumerate(votes):
        assert set(m.values()) == set(range(1, 1 + cap))
        stub = str(a.profiles / f"{a.name}.decode{(i + 1) if i else ''}")
        x = extract(stub, m)
        frames.append(x)
        if a.save:
            np.save(a.save / (Path(stub).name + ".cycle86.npy"), x)
    digest = json.loads((a.stall / (a.name + ".digest.json")).read_text())
    assert (
        digest["name"] == a.name
        and digest["output_error"] == 0
        and digest["secs"] >= 3599
    )
    p90 = digest["p90"]
    xr, yr = zip(
        *sorted(
            (float(q["p90"]), float(q["tokens_per_gpu"]) * TPU / GPU)
            for q in read(a.vr)
        )
    )
    goal = linear(xr, yr, p90)
    for limit in [50, 100, 250]:
        print(
            json.dumps(
                dict(
                    cap=cap,
                    limit=limit,
                    workers=len(votes),
                    **result(
                        frames,
                        cap,
                        digest["secs"],
                        digest["good"] * digest["osl"],
                        p90,
                        digest["tpc"],
                        goal,
                        limit,
                    ),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
