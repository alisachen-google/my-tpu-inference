#!/usr/bin/env python3
"""A small closed-loop model of the Muse Spark P/D pairing, used for the predictions in PLAN.md.

One lane (one of the `c` concurrent trajectories) cycles through
    think  ->  prefill side (bootstrap, prefill queue, pipeline, hand-over)  ->  decode queue  ->  decode
so requests per second X = c / (Z + T_pre + T_dq + D), with
    D     = K_D * step(n)            decode residence, n = mean running requests = X * D
    step  = 8.5 + 1.18 n  ms         megakernel v2 decode, 4-token verify (journal entry 24)
    T_dq  = KAPPA * ErlangC wait     waiting for one of `cap` decode slots
Z (think time between a response and the lane's next request) and T_pre are inputs.

K_D and KAPPA are fitted on the best run (c48, 76 GB, cap 16). Everything else is a check or a prediction.
Run it: python3 cycle_model.py
"""
import math

STEP = lambda n: 8.5 + 1.18 * n  # ms


def erlang_c_wait(servers, load, service):
    """Mean wait of an M/M/c queue: `load` in erlangs (= mean busy servers), `service` in seconds."""
    if load >= servers:
        return float("inf")
    s = sum(load**k / math.factorial(k) for k in range(servers))
    top = load**servers / math.factorial(servers) * servers / (servers - load)
    p_wait = top / (s + top)
    return p_wait * service / (servers - load)


def solve(c, cap, think, t_pre, k_d, kappa, step_scale=1.0):
    """Fixed point of the cycle. Returns (X, n, D, T_dq)."""
    lo, hi = 0.01, 5.0
    for _ in range(80):
        x = (lo + hi) / 2
        # n = x * D(n), D = k_d * step(n) * step_scale / 1000
        a = x * k_d * step_scale
        if 1 - a * 1.18 <= 0:
            hi = x
            continue
        n = a * 8.5 / (1 - a * 1.18)
        d = n / x
        t_dq = kappa * erlang_c_wait(cap, n, d)
        if c / (think + t_pre + t_dq + d) > x:
            lo = x
        else:
            hi = x
    return x, n, d, t_dq


def fit(c, cap, think, t_pre, x, n, t_dq):
    k_d = (n / x) / STEP(n)
    kappa = t_dq / erlang_c_wait(cap, n, n / x)
    return k_d, kappa


def main():
    # The best run, from regime.py: 48 lanes, cap 16, X 1.463, think 14.6, TTFT 10.4 of which decode queue 0.97,
    # mean running 11.46.
    base = dict(c=48, cap=16, think=14.6, t_pre=10.4 - 0.97)
    k_d, kappa = fit(x=1.463, n=11.46, t_dq=0.97, **base)
    print(f"fitted on the best run: K_D = {k_d:.4f} s per ms of step, KAPPA = {kappa:.2f} x Erlang C")
    x0, n0, d0, q0 = solve(k_d=k_d, kappa=kappa, **base)
    print(f"  reproduces it: X {x0:.3f}, running {n0:.2f}, decode {d0:.2f} s, decode queue {q0:.2f} s\n")

    print("checks on other runs (think time and prefill-side TTFT of each run are inputs; X, running and decode queue are predicted)")
    print(f"{'run':18s} {'X meas':>7s} {'X model':>8s} {'err':>6s} {'run meas':>8s} {'model':>6s} {'dq meas':>7s} {'model':>6s}")
    checks = [  # label, c, cap, think, measured TTFT, measured decode queue, measured X, measured running
        ("c32 76GB", 32, 16, 17.2, 6.1, 0.02, 1.134, 5.59),
        ("c40 76GB", 40, 16, 16.5, 7.2, 0.30, 1.313, 8.85),
        ("c40 60GB", 40, 16, 16.6, 7.15, 0.40, 1.314, 8.84),
        ("c48 60GB", 48, 16, 13.9, 14.9, 1.04, 1.344, 9.33),
        ("c48 60GB", 48, 16, 14.1, 15.1, 1.19, 1.327, 9.27),
        ("c48 60GB", 48, 16, 14.3, 16.7, 1.09, 1.279, 8.32),
        ("c48 60GB 8192", 48, 16, 13.0, 21.0, 0.54, 1.198, 7.33),
        ("c48 76GB cap12", 48, 12, 14.6, 9.0 + 3.09, 3.09, 1.413, 9.72),
    ]
    for label, c, cap, think, ttft, dq, x, n in checks:
        xm, nm, dm, qm = solve(c, cap, think, ttft - dq, k_d, kappa)
        print(f"{label:18s} {x:7.3f} {xm:8.3f} {100*(xm/x-1):+5.1f}% {n:8.2f} {nm:6.2f} {dq:7.2f} {qm:6.2f}")

    def show(label, **kw):
        args = dict(base)
        scale = kw.pop("step_scale", 1.0)
        cut = kw.pop("cut", 0.0)
        args.update(kw)
        args["t_pre"] -= cut
        res = []
        for kap in (kappa * 0.6, kappa, kappa * 1.5):  # the decode-queue fit is the weakest part
            x, n, d, q = solve(k_d=k_d, kappa=kap, step_scale=scale, **args)
            res.append((x, n, d, q))
        x, n, d, q = res[1]
        lo, hi = min(r[0] for r in res), max(r[0] for r in res)
        tput = lambda v: 27219 * v / x0
        print(f"{label:46s} X {x:.3f} ({100*(x/x0-1):+5.1f}%, {100*(lo/x0-1):+.1f} to {100*(hi/x0-1):+.1f})  "
              f"{tput(x):6.0f} tok/s/chip  running {n:5.2f}  decode queue {q:4.2f} s  at-cap rate {3060/STEP(args['cap'])/scale:5.1f} tok/s")

    print("\npredictions at the best point (48 lanes, 76 GB pool). Range: decode-queue factor x0.6 to x1.5")
    for s in (0.5, 1, 2, 3, 4, 6, 8):
        show(f"prefill-side TTFT -{s} s", cut=s)
    print()
    for f in (0.97, 0.95, 0.90, 0.80):
        show(f"decode step x{f}", step_scale=f)
    print()
    show("cap 14", cap=14)
    show("cap 18", cap=18)
    show("cap 20", cap=20)
    print()
    show("TTFT -4 s and decode step x0.95", cut=4, step_scale=0.95)
    show("TTFT -4 s and decode step x0.90, cap 18", cut=4, step_scale=0.90, cap=18)
    show("TTFT -6 s and decode step x0.80, cap 20", cut=6, step_scale=0.80, cap=20)
    print()
    for dz in (-0.7, 0.7):
        show(f"think time {dz:+.1f} s (sensitivity)", think=base["think"] + dz)
    for c in (44, 52):
        show(f"{c} lanes, same think and prefill-side TTFT", c=c)


if __name__ == "__main__":
    main()
