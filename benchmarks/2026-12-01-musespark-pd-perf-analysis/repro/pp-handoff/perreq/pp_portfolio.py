"""Recompute Muse PP8 frontiers and per-program costs from aggregate CSVs.

Run with ordinary Python 3 and a checkout of the benchmark directory. All
rates are for the measured window including drain. Only VR200 is interpolated.
"""
import argparse
import csv
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[3]
TPU, VR = 1.03, 3.61


def load(base, name):
    with (base / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(out, name, rows):
    with (out / name).open("w", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                             for k, v in row.items()})


def interpolate(points, p):
    for (a, u), (b, v) in zip(points, points[1:]):
        if a <= p <= b:
            return u + (v - u) * (p - a) / (b - a)
    return None


def dominates(b, a):
    x, y = float(b["p90"]), float(b["total"])
    p, t = float(a["p90"]), float(a["total"])
    return x >= p and y >= t and (x > p or y > t)


def local_front(hours, vr):
    out = []
    for a in hours:
        if any(b["cluster"] == a["cluster"] and dominates(b, a) for b in hours):
            continue
        p, t = float(a["p90"]), float(a["total"])
        v = interpolate(vr, p)
        cost = t * 0.0036 / TPU
        paid = cost * int(a["active"]) / int(a["reserved"])
        eq = v * TPU / VR if v else None
        out.append(dict(name=a["name"], job=a["job"], cluster=a["cluster"],
                        revision=a["revision"], p90=p, total=t, output=a["output"],
                        active=a["active"], reserved=a["reserved"],
                        active_million_per_usd=cost, reserved_million_per_usd=paid,
                        vr_interpolated=v, vr_million_per_usd=v * .0036 / VR if v else None,
                        target_active=eq, gap_pct=100*(t/eq-1) if v else None,
                        required_pct=100*(eq/t-1) if v else None))
    return out


def device(profile, ranks, queue, stages, vr):
    out = []
    for m in profile:
        name = m["name"]
        r = [i for i in ranks if i["name"] == name]
        q = [i for i in queue if i["name"] == name]
        s = [i for i in stages if i["run"] == name and i["terminal"] == "1"
             and i["mode"] == "edge"]
        nd = int(m["D"])
        assert int(m["active"]) == 4*(nd+1)
        assert {(x["role"], int(x["rank"])) for x in r} == {
            (role, k) for role in ["P0"] + ["D"+str(j) for j in range(nd)]
            for k in range(8)}
        assert len(r) == 8*(1+nd)
        for x in r:
            assert abs(float(x["seconds"])-float(m["seconds"])) < .011
            assert abs(float(x["overlap"])) < .00001
            assert isclose(sum(float(x[k]) for k in ("target","draft","helper","other","empty")),
                           float(x["seconds"]), abs_tol=.00001)

        def frac(role, key):
            return mean(float(x[key])/float(x["seconds"]) for x in r
                        if x["role"].startswith(role))

        def conditional(role, tag):
            xs = [x for x in q if x["queue"] == tag and x["role"].startswith(role)]
            return 100*mean(float(x["busy"]) for x in xs) if xs else None

        d = frac("D", "busy")
        target = frac("D", "target")
        row = dict(name=name, p_busy_pct=frac("P","busy")*100,
                   p_forward_pct=frac("P","forward")*100, d_busy_pct=d*100,
                   d_target_pct=100*target, d_draft_pct=100*frac("D","draft"),
                   p_low_pct=conditional("P","0-4"), d_low_pct=conditional("D","0-4"),
                   p_high_pct=conditional("P","5+"), d_high_pct=conditional("D","5+"))
        shares = {}
        for role, keys, units in [("P", ("forward","other","empty"), 1),
                                  ("D", ("target","draft","helper","other","empty"), nd)]:
            for key in keys:
                shares[role+"_"+key] = frac(role, key)*units/(1+nd)
        assert isclose(sum(shares.values()), 1., abs_tol=1.e-7)
        for kind in ("total","output"):
            unit = 1e6 / float(m[kind])
            row[kind+"_us"] = unit
            row.update({kind+"_"+k+"_us": unit*v for k, v in shares.items()})
        v = interpolate(vr, float(m["p90"]))
        hourly = float(m["seconds"]) >= 3599
        ratio = float(m["total"])/(v*TPU/VR) if v and hourly else None
        row["fill_d_only_pct"] = 100*(1/d-1)
        row["d_target_cut_after_full_fill_pct"] = 100*max(0,d-ratio)/target if ratio else None
        row["d_target_cut_constant_busy_pct"] = 100*max(0,1-ratio)*d/target if ratio else None
        row["chip_us_gap"] = row["total_us"]*(1-ratio) if ratio else None
        for k in ("empty","after","active","left","earlier","busy","issue","gap","compute"):
            row["slot_seconds_"+k] = sum(float(x[k]) for x in s) if s else None
        if s:
            for key, components in [("empty",["after","active","left"]),
                                    ("active",["earlier","busy","issue","gap","compute"])]:
                assert isclose(row["slot_seconds_"+key],
                               sum(row["slot_seconds_"+i] for i in components), abs_tol=.001)
        out.append(row)
    return out


def main(base, out):
    out.mkdir(parents=True, exist_ok=True)
    hours = load(base, "PP8_HOURS_JAN02.csv")
    trees = load(base, "PP8_TREES_JAN02.csv")
    assert len(set(a["job"] for a in hours)) == len(hours)
    assert Counter(x["revision"] for x in hours) == {x["rev"]:int(x["hour_count"]) for x in trees}
    assert all(float(a["seconds"]) >= 3599 and int(a["error_drops"]) == 0 and
               int(a["reserved"]) >= int(a["active"]) > 0 for a in hours)
    vr = sorted((float(i["p90"]),float(i["tokens_per_gpu"])) for i in load(base, "VR200_DEC19.csv"))
    assert len(vr) == len(set(i[0] for i in vr)) == 6
    front = local_front(hours, vr)
    save(out, "PP8_FRONT_JAN02.csv", front)
    data = device(load(base, "PP8_PROFILE_JAN02.csv"),
                  load(base, "PP8_DEVICE_RANKS_JAN02.csv"),
                  load(base, "PP8_DEVICE_QUEUE_JAN02.csv"),
                  load(base, "PP8_STAGE_STEP_JAN01.csv"), vr)
    save(out, "PP8_COSTS_JAN02.csv", data)
    for r in hours:
        if 250 <= float(r["p90"]) <= 400:
            assert float(r["total"]) < interpolate(vr, float(r["p90"]))*TPU/VR
    print(len(hours), "hours,", len(front), "cluster-local points,", len(data), "profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    main(a.base, a.out)
