"""Relate AgentX idle-gap releases to measured PP8 server and client load.

Run under the private root with perreq/, stall/, logs499/ and ratios/.
Use original job exports and pp_decode_clocks / pp_decode_surplus input
caches. No request keys or traces in aggregate CSVs. An idle-gap event
comes from the benchmark log, never from tuning the traffic generator.
"""

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pp_busy_ranks import edges, parse, queue, series, union
from pp_decode_clocks import paths
from pp_decode_surplus import exposure
from pp_scale_halves import prefill


def device(n, p, d):
    lo, hi = edges(n)
    left = lo // 10**6
    width = hi // 10**6 + 1 - left
    raw, _ = parse(n, lo, hi, p)
    busy = np.zeros((p + d, 8, width))
    fwd = np.zeros_like(busy)
    for ix, ((role, rank), values) in enumerate(sorted(raw.items())):
        rid = int(role[1:]) + (p if role.startswith("D") else 0)
        for arr, take in ((busy, None), (fwd, ("target", "draft", "other_forward"))):
            x = np.concatenate(
                [
                    np.frombuffer(a, dtype=np.int64).reshape(-1, 2)
                    for key, a in values.items()
                    if take is None or key in take
                ]
            )
            arr[rid, ix % 8] = series(union(x), lo % 10**6, width)
    q = np.array([queue(n, left, left + width - 1, i) for i in range(p)])
    cnt = np.array([prefill(n, i, left, width) for i in range(p)])
    y, errors, nt = paths(
        n,
        next(Path("logs499", n).rglob("router.log")),
        Path("ratios", n + ".cri"),
        p,
        d,
        0.0,
    )
    print(n, lo, width, nt, errors, flush=True)
    return dict(lo=lo, hi=hi, busy=busy.mean(1), fwd=fwd.mean(1), q=q, cnt=cnt, y=y)


def clocks(n):
    log = next(Path("logs499", n).rglob("benchmark.log")).read_text()
    (ns,) = re.findall(r"phase_kind='profiling', .*?start_ns=(\d{18,19})", log)
    t0 = int(ns) / 1e9
    caps = set(re.findall(r"--trace-idle-gap-cap-seconds[ =](\d+)", log))
    if len(caps) != 1:
        raise ValueError("Need a single whole-second replay trace gap cap")
    cap = int(caps.pop())
    roots = []
    for t, k in re.findall(
        r"^([0-9:.]+).*?Per-trace idle cap advanced replay root (\S+) by", log, re.M
    ):
        at = (
            datetime.strptime(t, "%H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        )
        if cap <= (at - t0) % 86400 < cap + 1:
            roots.append(k)
    rows = []
    for line in Path("perreq", n + ".jsonl").open("rb"):
        row = json.loads(line)
        z = row["metadata"]
        if z["benchmark_phase"] != "profiling" or z["was_cancelled"]:
            continue
        assert not row.get("error")
        m = row["metrics"]
        s, e = z["request_start_ns"] / 1e9, z["request_end_ns"] / 1e9
        f = s + m["time_to_first_token"]["value"] / 1000
        assert t0 <= s <= f <= e + 0.001
        rows.append(
            (
                s,
                f,
                e,
                m["input_sequence_length"]["value"],
                m["output_sequence_length"]["value"],
                z["root_correlation_id"],
            )
        )
    return t0, cap, set(roots), rows


def overlap(s, e, a, b):
    return np.maximum(0, np.minimum(e, b) - np.maximum(s, a)).sum(axis=0) / (b - a)


def summarize(n, p, d, measure, age_ms=1000):
    t0, cap, roots, rows = clocks(n)
    s, f, e, inp, out = np.asarray([r[:5] for r in rows]).T
    joined = np.array([r[5] in roots for r in rows])
    y = measure["y"]
    begin = y[:, 13] - y[:, 3]
    marks = begin[:, None] + np.cumsum(
        np.column_stack((np.zeros(len(y)), y[:, 3:8])), axis=1
    )
    left = int(measure["lo"] // 10**6)
    busy, fwd, q, cnt = [measure[k] for k in ("busy", "fwd", "q", "cnt")]
    assert 0 <= s.min() - t0 < 1 and busy.shape[0] == p + d
    logs = np.loadtxt(Path("ratios", n + ".qq"), dtype=np.int64)
    assert set(logs[:, 0]) == set(range(d)) and logs.shape[1] == 8

    def client(a, b):
        r = (s >= a) & (s < b)
        m = (begin >= a) & (begin < b)
        snap = y[m]
        assert len(snap) <= r.sum()
        result = dict(
            name=n,
            P=p,
            D=d,
            from_s=round(a - t0),
            until_s=round(b - t0),
            arrivals=r.sum(),
            prompt_tokens=inp[r].sum(),
            strict=m.sum(),
        )
        if r.any():
            result.update(
                mean_input=inp[r].mean(),
                mean_output=out[r].mean(),
                ttft_s=(f[r] - s[r]).mean(),
                gt60=((f[r] - s[r]) > 60).sum(),
                gt120=((f[r] - s[r]) > 120).sum(),
            )
        if len(snap):
            for key, k in zip(
                (
                    "client_route",
                    "route_offer",
                    "offer_bootstrap",
                    "bootstrap_admit",
                    "admit_first",
                ),
                range(3, 8),
            ):
                result[key + "_s"] = snap[:, k].mean()
            result.update(
                first_check_miss=snap[:, 9].sum(),
                first_check_host=snap[:, 10].sum(),
                first_check_prompt=snap[:, 8].sum(),
                mean_miss=snap[:, 9].mean(),
                mean_host=snap[:, 10].mean(),
            )
            for role, col, size in (("P", 14, p), ("D", 0, d)):
                result[role + "_dispatch"] = " / ".join(
                    str(int((snap[:, col] == k).sum())) for k in range(size)
                )
        return result

    a = t0 + cap
    surge = client(a, a + 1)
    surge.update(
        gap_roots=len(roots),
        gap_requests=(joined & (s >= a) & (s < a + 1)).sum(),
        second_before=((s >= a - 1) & (s < a)).sum(),
    )
    yield "burst", surge
    for start_s, stop_s in ((0, cap), (cap, 600), (600, 1200), (0, 600), (360, 480)):
        a, b = t0 + start_s, t0 + stop_s
        res = client(a, b)
        early = overlap(s, f, a, b)
        active = overlap(f, e, a, b)
        cc = overlap(s, e, a, b)
        assert abs(cc - active - early) < 0.001
        pre = overlap(marks[:, :-1], marks[:, 1:], a, b)
        assert pre.sum() <= early + 0.001
        res.update(
            inflight=cc,
            before_first=early,
            streams=active,
            per_D_streams=active / d,
            first=((f >= a) & (f < b)).sum(),
            completed=((e >= a) & (e < b)).sum(),
            cc_route_offer=pre[1],
            cc_offer_bootstrap=pre[2],
            cc_bootstrap_admit=pre[3],
            cc_admit_first=pre[4],
        )
        # Device intervals and PP0 batches use only complete UTC seconds.
        x = int(np.ceil(a))
        z = int(np.floor(b))
        sl = slice(x - left, z - left)
        assert x >= left and z * 10**6 <= measure["hi"]
        qs = q[:, sl]
        depth = np.where(qs.min(0) < 0, -1, qs.sum(0))
        new, hbm, host = cnt[:, sl].sum((0, 1))
        fw_seconds = fwd[:p, sl].sum()
        res.update(
            whole_seconds=z - x,
            p_busy=100 * busy[:p, sl].mean(),
            d_busy=100 * busy[p:, sl].mean(),
            p_fwd=100 * fwd[:p, sl].mean(),
            busy_by_D_pct=" / ".join(
                f"{val:.2f}" for val in busy[p:, sl].mean(1) * 100
            ),
            queue_seen=(depth >= 0).sum(),
            queue5=(depth >= 5).sum(),
            queue_mean=depth[depth >= 0].mean(),
            p_new=new,
            p_hbm=hbm,
            p_host=host,
            p_new_per_fwd_s=new / fw_seconds,
        )
        options = list(
            exposure(n, p, d, 4, age_ms * 1000, logs, x * 10**6, z * 10**6, depth)
        )
        w = next(row for row in options if row["queue"] == "all")
        res.update(
            {
                key: w[key]
                for key in (
                    "age_ms",
                    "observed",
                    "vacant_s",
                    "local_s",
                    "peer_s",
                    "residual_s",
                    "need_with_transfer_s",
                )
            }
        )
        yield "phases", res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--age-ms", type=int, default=1000)
    a = ap.parse_args()
    result = {"burst": [], "phases": []}
    for n in a.names:
        meta = json.loads(Path("logs499", n, "check.json").read_text())["score"]
        p, d = meta["num_prefill"], meta["num_decode"]
        data = device(n, p, d)
        for kind, row in summarize(n, p, d, data, a.age_ms):
            result[kind].append(row)
    for k, records in result.items():
        with (a.out / (k + ".csv")).open("w") as f:
            wr = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(key for row in records for key in row)),
                lineterminator="\n",
            )
            wr.writeheader()
            for row in records:
                wr.writerow(
                    {
                        key: round(val, 6)
                        if isinstance(val, (float, np.floating))
                        else val
                        for key, val in row.items()
                    }
                )


if __name__ == "__main__":
    main()
