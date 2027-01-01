"""Fixed workload at the measured root cap. Report censored and drain-sensitive views."""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from pp_client_acceptance import load, validate
from pp_client_barriers import plan
from pp_feedback_decode import exercise, report


def summary(x, w, out, replicas, width):
    result = report(x, w, out, replicas)
    s, r, f, e = out[:4]
    token = x[:, 5] + x[:, 6]
    chip = 4 * (1 + replicas)
    # Fixed measured horizon and middle work. Neither matches a live open-ended generator.
    horizon = float(max(x[:, 4]))
    keep = e <= horizon + 1.0e-7
    done = e.argsort()
    acc = np.cumsum(token[done]) / token.sum()
    lower, upper = np.searchsorted(acc, [0.1, 0.9])
    a = e[done[lower]]
    b = e[done[upper]]
    middle = (e > a) & (e <= b)
    waiting = f - r
    q = []
    for d in range(replicas):
        # Current side vector in this sweep is original. This is the queue between
        # the modeled ready event and admission, not the count of allocated slots.
        mask = (x[:, 0] == d) & (w > 0)
        arrivals = np.sort(r[mask])
        endings = np.sort(f[mask])
        peak = np.searchsorted(arrivals, arrivals, side="right") - np.searchsorted(
            endings, arrivals, side="right"
        )
        q.extend(peak)
    measured = x[:, 8] > 0
    rate = x[measured, 8] * (x[measured, 4] - x[measured, 3]) / (e - f)[measured]
    return dict(
        **result,
        p90_by_horizon=np.quantile(rate[keep[measured]], 0.1),
        p90_middle=np.quantile(rate[middle[measured]], 0.1),
        p90_ttft_by_horizon=np.quantile((f - s)[keep], 0.9),
        egress_share=keep.sum() / np.sum(s <= horizon),
        horizon=horizon,
        inside=keep.sum() / len(e),
        by_horizon=token[keep].sum() / (horizon * chip),
        output_by_horizon=x[keep, 6].sum() / (horizon * chip),
        middle=token[middle].sum() / ((b - a) * chip),
        output_middle=x[middle, 6].sum() / ((b - a) * chip),
        ready_over_width=np.mean(np.array(q) > width),
        mean_wait=waiting.mean(),
        p99_wait=np.quantile(waiting, 0.99),
        turns_beyond=int(np.sum(s > horizon)),
        residency_mean=(e - s).mean(),
    )


def cases(stage):
    if stage == "target5":
        yield 4, "disabled", 0
        yield 5, "disabled", 0
        for limit in range(327680, 1835009, 32768):
            yield 5, "flat5", limit
            yield 5, "flat", limit
            yield 5, "grow", limit
    elif stage == "screen":
        for cap in [2, 3, 4, 5]:
            yield cap, "disabled", 0
        for limit in (
            262144,
            327680,
            524288,
            655360,
            819200,
            1048576,
            1179648,
            1310720,
            1572864,
        ):
            for mode in ("flat", "grow"):
                yield 4, mode, limit
    elif stage == "fine":
        yield 4, "disabled", 0
        for limit in range(196608, 1572865, 16384):
            for mode in ("flat", "grow"):
                yield 4, mode, limit
    elif stage == "fixed":
        for cap in [2, 3, 4, 5]:
            yield cap, "disabled", 0
    else:
        raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser()
    for tag in ("requests", "clients", "clocks"):
        parser.add_argument(tag, type=Path)
    parser.add_argument("name")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--modes", nargs="+", default=["barrier", "chain", "near"])
    parser.add_argument("--profile", default="local")
    parser.add_argument("--stage", default="screen")
    parser.add_argument(
        "--handicaps", type=int, nargs="+", default=[4096, -1, 32768, 131072]
    )
    parser.add_argument("--widths", type=int, nargs="+", default=[16])
    parser.add_argument("--startup", type=float, nargs="+", default=[1.0])
    a = parser.parse_args()
    roots, x, w, measured, table = load(
        a.requests, a.clients, a.clocks, a.name, a.names, a.profile
    )
    side = x[:, 0].astype(int)
    writer = None
    for mode in a.modes:
        p = plan(x, roots, mode)
        err, original = validate(x, w, measured, table, p, side)
        print(
            a.name,
            mode,
            measured,
            p.cap,
            max(err),
            original["p90"],
            original["total"],
            file=sys.stderr,
        )
        for width in a.widths:
            for handicap in a.handicaps:
                for startup in a.startup:
                    for c, policy, budget in cases(a.stage):
                        out = exercise(
                            x,
                            w,
                            table,
                            p,
                            side,
                            c,
                            budget,
                            4 if policy == "flat5" else 2,
                            policy == "grow",
                            handicap,
                            width,
                            startup=startup,
                        )
                        if c == measured and not budget and startup == 1.0:
                            np.testing.assert_allclose(
                                out[3], x[:, 4], atol=1.0e-5, rtol=0
                            )
                        row = dict(
                            name=a.name,
                            profile=a.profile,
                            mode=mode,
                            root_cap=p.cap,
                            roots=len(p.groups),
                            source_cap=measured,
                            handicap=handicap,
                            width=width,
                            startup=startup,
                            cap=c,
                            policy=policy,
                            budget=budget,
                            **summary(x, w, out, 2, width),
                        )
                        if writer is None:
                            writer = csv.DictWriter(
                                sys.stdout, list(row), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(
                            {
                                k: round(v, 6)
                                if isinstance(v, (float, np.floating))
                                else v
                                for k, v in row.items()
                            }
                        )
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
