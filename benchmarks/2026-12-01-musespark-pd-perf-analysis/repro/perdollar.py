#!/usr/bin/env python3
"""perdollar.py <inferencex benchmarks json> : per-dollar comparison of the TPU7x curves with the GPU P/D curves.

TPU aggregated = devjain-tp-best (four jobs on dash d-98daa381-510e-4d1f-8641), extended past its last point with the
public tpuv7 aggregated points of the InferenceX file. TPU P/D = the best line of PD_VS_AGGREGATED_GAP.md (edit PD
below when it changes). Lines are straight between points; below a curve's first point its first value is used
(a point with a higher p90 and that throughput dominates); past its last point there is no value.
Prices per accelerator-hour (team convention): TPU7x 1.03, GB300 2.31, VR200 3.61.
"""
import json, sys

PRICE = {"tpu": 1.03, "gb300": 2.31, "vr200": 3.61}
AGG = [(113.1, 41528), (221.9, 29601), (252.8, 25462), (342.6, 17915)]
# Aggregated engine at 32 lanes with a capped batch (my runs, image muse-submission-dcc5fd2f60): cap 12 at intervals
# 64 and 128; caps 16, 12, 8, 7, 6, 5 at interval 256 (4-token verify); caps 4 and 3 at interval 512 and cap 1 at
# interval 256 (8-token verify). TTFT mean 8 to 13 s below p90 170, 23 to 71 s above p90 215.
AGGT = [(129.9, 42140), (167.0, 39511), (215.5, 33225), (220.4, 33329), (233.6, 33123), (250.0, 32222), (283.1, 30955),
        (313.0, 28538), (388.5, 25020), (488.1, 21263), (575.4, 14565)]
PD = [(131.0, 34004), (156.3, 32990), (168.6, 30894), (174.2, 30745), (200.0, 28951), (210.6, 28569), (236.4, 26558),
      (237.6, 26672), (270.6, 25438), (298.0, 25061), (301.8, 24432), (327.3, 22031), (400.5, 18733), (407.2, 18638),
      (413.6, 7836)]


def at(curve, x):
    if x <= curve[0][0]:
        return curve[0][1]
    for (a, y0), (b, y1) in zip(curve, curve[1:]):
        if x <= b:
            return y0 + (y1 - y0) * (x - a) / (b - a)
    return None


def mtok(tps, price):
    return tps * 3600 / 1e6 / price


d = json.load(open(sys.argv[1]))
rows = d if isinstance(d, list) else d.get("data") or d.get("benchmarks") or d.get("results") or []
pub = sorted((r["metrics"]["p90_intvty"], r["metrics"]["tput_per_gpu"]) for r in rows if r.get("hardware") == "tpuv7")
agg_ext = AGG + [p for p in pub if p[0] > AGG[-1][0]]
print("public tpuv7 aggregated points:", ", ".join(f"{t:,.0f} at {p:.1f}" for p, t in pub))
print("| GPU curve, p90 | P:D GPUs | Lanes | tok/s per GPU | M tok/$ | devjain-tp-best there (tok/s per chip) | M tok/$ | vs GPU | TPU P/D there | M tok/$ | vs GPU | Aggregated small-cap there | M tok/$ | vs GPU | Best TPU vs GPU |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for hw, fw in (("vr200", "dynamo-trt"), ("gb300", "dynamo-trt"), ("gb300", "dynamo-sglang")):
    sel = [r for r in rows if r.get("hardware") == hw and r.get("framework") == fw and r.get("disagg")]
    for r in sorted(sel, key=lambda r: r["metrics"]["p90_intvty"]):
        m = r["metrics"]; p = m["p90_intvty"]; t = m["tput_per_gpu"]
        if p > 540:
            continue
        g = mtok(t, PRICE[hw]); a = at(agg_ext, p); q = at(PD, p); u = at(AGGT, p)
        am = mtok(a, PRICE["tpu"]) if a else None; qm = mtok(q, PRICE["tpu"]) if q else None
        um = mtok(u, PRICE["tpu"]) if u else None
        ext = " (public points)" if a and p > AGG[-1][0] else ""
        best = max(x for x in (am, qm, um) if x is not None) if (am or qm or um) else None
        f = lambda x, n=1: "" if x is None else f"{x:,.{n}f}"
        print(f"| {hw.upper()} {fw}, {p:.1f} | {r.get('num_prefill_gpu')}:{r.get('num_decode_gpu')} | {r.get('conc')} | {t:,.0f} | {g:.1f} | {f(a,0)}{ext} | {f(am)} | {'' if am is None else f'{am/g:.2f}x'} | {f(q,0)} | {f(qm)} | {'' if qm is None else f'{qm/g:.2f}x'} | {f(u,0)} | {f(um)} | {'' if um is None else f'{um/g:.2f}x'} | {'' if best is None else f'{best/g:.2f}x'} |")
