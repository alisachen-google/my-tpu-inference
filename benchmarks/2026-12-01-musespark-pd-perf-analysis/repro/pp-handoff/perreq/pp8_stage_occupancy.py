"""Separate PP predecessor delays, device gaps and concurrent client shortfall.

From the private West8 profile root, prepare pp8_decode_supply.py inputs and
run this script with --extract to build the local timing arrays. Rerun without
that flag to reuse them. Publish only the aggregate CSVs. Times are in us
until the client join. No Raiden completion events are present on these tracks.
"""

import argparse
import csv
import gzip

import numpy as np
from pp8_decode_supply import active, names
from pp_busy_ranks import ORDER, bucket, edges, pieces, resolve_process, union


def collect(n):
    # Include warmup so all eight sequences start at the same event index.
    lo, hi = edges(n)
    pids = set()
    tracks = {}
    a = {str(i) + k: [] for i in range(8) for k in ("target", "mul", "rest")}
    with gzip.open("stall/" + n + ".trace.json.gz", "rb") as f:
        for part in pieces(f):
            for r in part:
                if r["ph"] == "M":
                    if (
                        r["name"] == "process_name"
                        and str(r["pid"]).endswith("/sglang-server")
                        and resolve_process(
                            r["args"]["name"], 1, True if n.endswith("-8") else "paired"
                        )
                        == "P0"
                    ):
                        pids.add(r["pid"])
                    if (
                        r["pid"] in pids
                        and r["name"] == "thread_name"
                        and r["args"]["name"].startswith("tpu-execution:")
                    ):
                        if r["tid"] in tracks:
                            raise ValueError("duplicate track")
                        tracks[r["tid"]] = ORDER.index(r["args"]["name"].split(":")[-1])
                    continue
                if r["pid"] not in pids or r["ph"] != "X" or r["tid"] not in tracks:
                    continue
                if r["dur"] <= 0:
                    continue
                t = r["ts"]
                k = bucket(r["name"])
                a[
                    str(tracks[r["tid"]]) + (k if k in ("target", "mul") else "rest")
                ].append((t, t + r["dur"]))
    if len(pids) != 1 or sorted(tracks.values()) != list(range(8)):
        raise ValueError("P host or ranks")
    arrays = {
        k: np.asarray(sorted(v), dtype=np.int64).reshape(-1, 2) for k, v in a.items()
    }
    np.savez_compressed("timeline/" + n + ".gaps.npz", bounds=[lo, hi], **arrays)
    print(n, [len(a[str(i) + "target"]) for i in range(8)], flush=True)


def cov(x, a, b):
    """Program union inside [a,b) on one destination core."""
    x = union(x)
    if len(x) == 0:
        return np.zeros_like(a)
    l, r = x.T

    def integral(t):
        i = np.searchsorted(r, t)
        return np.r_[0, (r - l).cumsum()][i] + np.maximum(
            0, t - np.r_[l, np.iinfo("int64").max][i]
        )

    return integral(b) - integral(a)


def timing(n):
    with np.load("timeline/" + n + ".gaps.npz") as f:
        lo, hi = f["bounds"]
        a = np.stack([f[str(i) + "target"] for i in range(8)], axis=1)
        S, E = a.transpose(2, 0, 1)
        if (E <= S).any() or (S[1:] < E[:-1]).any():
            raise ValueError("stage ordering")
        if n == names[-1]:
            if (S.max(1) >= E.min(1)).any():
                raise ValueError("SP+EP programs do not overlap")
            return S, E, None
        done = (S[:, 0] >= lo) & (E[:, -1] <= hi)
        if (
            done.sum() < 3
            or np.any(np.diff(np.flatnonzero(done)) != 1)
            or (S[done, 1:] < E[done, :-1]).any()
        ):
            raise ValueError("PP8 dependency violation")
        take = done[1:] & done[:-1]
        dst = S[1:, 1:]
        incoming = E[1:, :-1]
        previous = E[:-1, 1:]
        # Previous target completion can include earlier backlog, not just its service.
        wait = np.maximum(0, previous - incoming)
        prev_work = np.minimum(wait, E[:-1, 1:] - S[:-1, 1:])
        boundary = np.maximum(previous, incoming)
        residual = dst - boundary

        def spans(kinds):
            return np.stack(
                [
                    cov(
                        np.vstack([f[str(j) + k] for k in kinds]),
                        boundary[:, j - 1],
                        dst[:, j - 1],
                    )
                    for j in range(1, 8)
                ],
                axis=1,
            )

        mul = spans(("mul",))
        rest = spans(("mul", "rest")) - mul
        gap = residual - mul - rest
        if min(x[take].min() for x in (residual, mul, rest, gap)) < 0:
            raise ValueError("inconsistent overlap")
        service = ((E - S).sum(1))[1:]
        elapsed = (E[:, -1] - S[:, 0])[1:]
        if not (elapsed[take] == (service + wait.sum(1) + residual.sum(1))[take]).all():
            raise ValueError("incomplete accounting")
        ratio = (E[:-1, 0] - S[:-1, 0]) / (E[1:, 0] - S[1:, 0])
        rows = []
        for name, condition in [
            ("all", take),
            ("slow_to_fast", ratio >= 2),
            ("fast_to_slow", ratio <= 0.5),
            ("within_2x", (ratio > 0.5) & (ratio < 2)),
        ]:
            mask = take & condition

            def ms(arr, mask=mask):
                return round(float(arr[mask].sum()) / mask.sum() / 1e3, 5)

            tail = residual > 100000
            row = {
                "run": n,
                "group": name,
                "batches": int(mask.sum()),
                "elapsed_ms": ms(elapsed),
                "target_ms": ms(service),
                "blocked_ms": ms(wait),
                "previous_target_ms": ms(prev_work),
                "earlier_backlog_ms": ms(wait - prev_work),
                "residual_ms": ms(residual),
                "other_ms": ms(rest),
                "mul_ms": ms(mul),
                "uncovered_ms": ms(gap),
                "gt100ms_hops": int(tail[mask].sum()),
                "gt100ms_ms": ms(residual * tail),
                "gt100ms_uncovered_ms": ms(gap * tail),
            }
            rows.append(row)
        return S, E, rows


def views(n, S, E, mode, lo, hi):
    with np.load("timeline/" + n + ".client.npz") as f:
        a = f["events"].view(np.recarray)
        if (
            f["unmatched"].size
            and not (f["unmatched"][:, 1] == f["unmatched"][:, 2]).all()
        ):
            raise ValueError("missing client intervals")
    t = np.unique(
        np.clip(np.r_[lo, hi, S.ravel() / 1e6, E.ravel() / 1e6, a.first, a.end], lo, hi)
    )
    dt = np.diff(t)
    t = t[:-1]
    d = np.stack(
        [active(a.first[a.decoder == i], a.end[a.decoder == i], t) for i in range(2)]
    )
    missing = np.maximum(4 - d, 0)
    common = 2 * missing.min(0)
    if n == names[-1]:
        inflight = active(S.min(1) / 1e6, E.max(1) / 1e6, t)
    else:
        inflight = active(S[:, 0] / 1e6, E[:, -1] / 1e6, t)
    computing = active(S.ravel() / 1e6, E.ravel() / 1e6, t)
    if (
        computing.max() > 8
        or computing.min() < 0
        or (computing[inflight == 0] > 0).any()
    ):
        raise ValueError("invalid concurrency")
    series = [
        ("all", inflight >= 0),
        ("empty", inflight == 0),
        ("active", inflight > 0),
    ]
    if n != names[-1]:
        series.extend(
            [
                ("1-7", (inflight > 0) & (inflight < 8)),
                ("8-11", (inflight >= 8) & (inflight < 12)),
                ("12+", inflight >= 12),
            ]
        )
        pp0_us = E[:, 0] - S[:, 0]
        ix = np.searchsorted(S[:, 0] / 1e6, t, side="right") - 1
        running = computing == 8
        if np.any((ix[running] < 0) | (t[running] >= E[ix[running], 0] / 1e6)):
            raise ValueError("missing PP0 target during saturation")
        # Bin by observed PP0 program duration. This does not identify row or context length.
        for lo_ms, hi_ms in ((0, 50), (50, 100), (100, 200), (200, np.inf)):
            series.append(
                (
                    f"all8_pp0_{lo_ms}_{hi_ms}",
                    running
                    & (pp0_us[ix] >= 1000 * lo_ms)
                    & (pp0_us[ix] < 1000 * hi_ms),
                )
            )
        for low, high in ((0, 3), (4, 5), (6, 7), (8, 8)):
            series.append(
                (
                    f"running_{low}_{high}_8plus",
                    (inflight >= 8) & (computing >= low) & (computing <= high),
                )
            )
        # Every interval endpoint is already on t. Take the union across
        # links, so a client stream is counted at most once in each state.
        ready = np.maximum(E[1:, :-1], E[:-1, 1:])
        start = S[1:, 1:]
        for ms in (50, 100, 200):
            take = start - ready > ms * 1000
            long_gap = active(ready[take] / 1e6, start[take] / 1e6, t) > 0
            if np.any(long_gap & (inflight == 0)):
                raise ValueError("gap outside pipeline lifetime")
            series.extend(
                [
                    (f"gap_gt_{ms}", long_gap),
                    (f"gap_gt_{ms}_8plus", long_gap & (inflight >= 8)),
                ]
            )
    for label, m in series:

        def seconds(values, m=m):
            return round(float((dt[m] * values[m]).sum()), 5)

        yield {
            "run": n,
            "window": mode,
            "targets": label,
            "wall_s": round(float(dt[m].sum()), 5),
            "no_target_executing_s": seconds(computing == 0),
            "all_eight_executing_s": seconds(computing == 8),
            "target_core_s": seconds(computing),
            "missing_stream_s": seconds(missing.sum(0)),
            "symmetric_s": seconds(common),
            "both_full_s": seconds((d >= 4).all(0)),
        }


def save(path, rows):
    with open(path, "w", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify(states):
    with open("timeline/dispatch.csv", newline="") as f:
        baseline = {
            (x["name"], x["window"]): x
            for x in csv.DictReader(f)
            if float(x["delay_s"]) == 0
        }
    for n, mode in {(x["run"], x["window"]) for x in states}:
        rows = {
            x["targets"]: x for x in states if x["run"] == n and x["window"] == mode
        }
        keys = (
            "wall_s",
            "no_target_executing_s",
            "all_eight_executing_s",
            "target_core_s",
            "missing_stream_s",
            "symmetric_s",
            "both_full_s",
        )
        for key in keys:
            if (
                abs(rows["empty"][key] + rows["active"][key] - rows["all"][key])
                > 0.0001
            ):
                raise ValueError(("time partition", n, mode, key))
            if (
                "1-7" in rows
                and abs(
                    sum(rows[t][key] for t in ("1-7", "8-11", "12+"))
                    - rows["active"][key]
                )
                > 0.0001
            ):
                raise ValueError(("depth partition", n, mode, key))
        if "1-7" in rows:
            for key in keys:
                by_time = sum(
                    r[key] for tag, r in rows.items() if tag.startswith("all8_pp0_")
                )
                if abs(by_time - rows["running_8_8_8plus"][key]) > 0.0001:
                    raise ValueError(("duration partition", n, mode, key))
                subtotal = sum(
                    r[key] for tag, r in rows.items() if tag.startswith("running_")
                )
                if abs(subtotal - rows["8-11"][key] - rows["12+"][key]) > 0.0001:
                    raise ValueError(("execution partition", n, mode, key))
            for suffix in ("", "_8plus"):
                for key in keys:
                    amounts = [
                        rows[f"gap_gt_{ms}{suffix}"][key] for ms in (50, 100, 200)
                    ]
                    maximum = (
                        rows["active"][key]
                        if not suffix
                        else rows["8-11"][key] + rows["12+"][key]
                    )
                    if any(
                        v > u + 0.0001
                        for u, v in zip([maximum, *amounts[:-1]], amounts)
                    ):
                        raise ValueError(("gap nesting", n, mode, key))
        for left, right in [
            ("wall_s", "seconds"),
            ("symmetric_s", "parallel_short_s"),
            ("missing_stream_s", "short_s"),
            ("both_full_s", "all_full_s"),
        ]:
            if abs(rows["all"][left] - float(baseline[n, mode][right])) > 0.001:
                raise ValueError(("client totals", n, mode, left))


def report():
    clocks = {}
    for n in names:
        with np.load("timeline/" + n + ".seconds.npz") as f:
            clocks[n] = f["utc"]
    left = max(clocks[x][0] for x in names[2:])
    right = min(clocks[x][-1] for x in names[2:]) + 1
    detail = []
    states = []
    shifts = []
    for n in names:
        S, E, rows = timing(n)
        if rows:
            detail.extend(rows)
        for mode, l, r in (
            [("all", clocks[n][0], clocks[n][-1] + 1)]
            if n in names[:2]
            else [("overlap", left, right), ("middle", left + 300, right - 300)]
        ):
            states.extend(views(n, S, E, mode, l, r))
            if n == names[2]:
                for skew in (-1, 0, 1):
                    test = list(
                        views(n, S + skew * 1000000, E + skew * 1000000, mode, l, r)
                    )
                    verify(test)
                    for item in test:
                        if item["targets"] in {
                            "all",
                            "8-11",
                            "12+",
                            "running_8_8_8plus",
                            "gap_gt_100",
                            "gap_gt_100_8plus",
                        }:
                            shifts.append(dict(device_shift_s=skew, **item))
    verify(states)
    save("timeline/hops.csv", detail)
    save("timeline/qdepth.csv", states)
    save("timeline/skew.csv", shifts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Replace private arrays from the four original trace archives.",
    )
    args = parser.parse_args()
    if args.extract:
        for run in names:
            collect(run)
    report()
