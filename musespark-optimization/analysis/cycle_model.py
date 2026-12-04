#!/usr/bin/env python3
"""Closed-loop model of the Muse Spark P/D pairing behind the predictions in PLAN.md (version 2.1).

It reads regime-2026-12-03.json (written by regime.py) and needs nothing else.

Structure:
    cycle = lanes / requests per second = A + B x response            (1) the client, fitted on the runs
    response = landing + decode queue + decode time                   (2) arrival until the last token
    decode time  = K_D x step(running), step = 8.5 + 1.18 x running ms, running = requests per second x decode time
    decode queue = a function of the decode's load, two forms         (3) the weak part, so both are carried

(1) is an empirical line over the runs with 32 to 56 lanes. A fixed think time would give B = 1. The runs give
B well under 1: a second of response time costs a lane less than a second of its cycle. The client replays
trajectories with subagent streams and with join turns that fire at the later of a recorded deadline and the
children's completion, so part of a slow response is absorbed. A and B are properties of the trace replay.

(3) Form "erlang": KAPPA x the Erlang C wait for `cap` slots. Form "power": C_P x decode time x u^3 / (1 - u),
u = running / cap. Each has one constant, fitted on the best run. Erlang is too steep (it overshoots the cap-12
run), the power form is flatter. Predictions are given for both.

Landing (arrival until the KV is on the decode) is an input: this model does not predict the prefill side.

Run it: python3 cycle_model.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = lambda n: 8.5 + 1.18 * n  # ms, megakernel v2 decode, 4-token verify (journal entry 24)
ACCEPT = 3.06  # tokens per step and request (simulated acceptance of the 4-token verify)


def erlang_c_wait(servers, load, service):
    if load >= servers:
        return float("inf")
    s = sum(load**k / math.factorial(k) for k in range(servers))
    top = load**servers / math.factorial(servers) * servers / (servers - load)
    return top / (s + top) * service / (servers - load)


def queue_wait(form, const, cap, n, d):
    if n >= cap:
        return float("inf")
    if form == "erlang":
        return const * erlang_c_wait(cap, n, d)
    u = n / cap
    return const * d * u**3 / (1 - u)


def solve(lanes, cap, landing, a, b, k_d, form, const, step_scale=1.0):
    """Fixed point: requests per second, running, decode time, decode queue."""
    lo, hi = 0.01, 5.0
    for _ in range(100):
        x = (lo + hi) / 2
        g = x * k_d * step_scale
        if 1 - g * 1.18 <= 0:
            hi = x
            continue
        n = g * 8.5 / (1 - g * 1.18)
        d = n / x
        q = queue_wait(form, const, cap, n, d)
        if lanes / (a + b * (landing + q + d)) > x:
            lo = x
        else:
            hi = x
    return x, n, d, q


def fit_line(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    return my - b * mx, b


def main():
    runs = json.load(open(os.path.join(HERE, "regime-2026-12-03.json")))
    best = next(r for r in runs if "BEST" in r["label"])

    # (1) the client: cycle against response, runs with 32 to 56 lanes.
    fit_runs = [r for r in runs if r["lanes"] <= 56]
    a, b = fit_line([(r["response"], r["cycle"]) for r in fit_runs])
    print(f"(1) cycle = {a:.2f} + {b:.3f} x response   (least squares, {len(fit_runs)} runs with 32 to 56 lanes)")
    print(f"{'run':16s} {'response':>8s} {'cycle':>6s} {'line':>6s} {'error':>6s}")
    for r in runs:
        line = a + b * r["response"]
        mark = "" if r in fit_runs else "   (not in the fit)"
        print(f"{r['label']:16s} {r['response']:8.2f} {r['cycle']:6.1f} {line:6.1f} {100 * (line / r['cycle'] - 1):+5.1f}%{mark}")
    # how much the slope moves with the choice of runs
    slopes = []
    for skip in fit_runs:
        slopes.append(fit_line([(r["response"], r["cycle"]) for r in fit_runs if r is not skip])[1])
    a_all, b_all = fit_line([(r["response"], r["cycle"]) for r in runs])
    print(f"    slope with one run left out: {min(slopes):.3f} to {max(slopes):.3f}; with the 64-lane runs included: {b_all:.3f}")

    # (2), (3): decode constants from the best run.
    k_d = best["decode"] / STEP(best["running"])
    kappa = best["dec_queue"] / erlang_c_wait(best["cap"], best["running"], best["decode"])
    u = best["running"] / best["cap"]
    c_p = best["dec_queue"] / (best["decode"] * u**3 / (1 - u))
    forms = (("erlang", kappa), ("power", c_p))
    print(f"\n(2) K_D = {k_d:.4f} s of decode per ms of step; (3) KAPPA = {kappa:.2f}, C_P = {c_p:.3f}  (best run)")
    # shift A so that the model reproduces the best run exactly; the line misses it by the error printed above
    a0 = best["cycle"] - b * best["response"]
    print(f"    A re-anchored on the best run for the predictions: {a0:.2f} (line: {a:.2f})")

    print("\nchecks: only lanes, cap and landing of each run are inputs; A, B, K_D and the queue constants are global")
    print(f"{'run':16s} {'req/s':>6s} | {'erlang':>7s} {'err':>6s} {'queue':>5s} | {'power':>7s} {'err':>6s} {'queue':>5s} | {'queue meas':>10s} {'running':>7s} {'model':>6s}")
    worst = {"erlang": 0.0, "power": 0.0}
    for r in runs:
        if r is best:
            continue
        cells = []
        for form, const in forms:
            x, n, d, q = solve(r["lanes"], r["cap"], r["landing"], a, b, k_d, form, const)
            err = 100 * (x / r["x"] - 1)
            if r["lanes"] <= 56:
                worst[form] = max(worst[form], abs(err))
            cells.append(f"{x:7.3f} {err:+5.1f}% {q:5.2f}")
        print(f"{r['label']:16s} {r['x']:6.3f} | {cells[0]} | {cells[1]} | {r['dec_queue']:10.2f} {r['running']:7.2f} {n:6.2f}")
    print(f"    largest error at 32 to 56 lanes: erlang {worst['erlang']:.1f}%, power {worst['power']:.1f}%")

    base = dict(lanes=best["lanes"], cap=best["cap"], landing=best["landing"])
    x0 = best["x"]
    rate0 = best["p90"]  # p90 interactivity of the best run; scales with the step at the cap

    def show(label, step_scale=1.0, **kw):
        args = dict(base)
        cut = kw.pop("cut", 0.0)
        args.update(kw)
        args["landing"] -= cut
        res = [solve(a=a0, b=b, k_d=k_d, form=f, const=c, step_scale=step_scale, **args) for f, c in forms]
        res += [solve(a=best["cycle"] - bb * best["response"], b=bb, k_d=k_d, form=f, const=c, step_scale=step_scale, **args)
                for bb in (min(slopes), max(slopes)) for f, c in forms]
        gains = [100 * (r[0] / x0 - 1) for r in res]
        mid = (gains[0] + gains[1]) / 2
        p90 = rate0 * STEP(best["cap"]) / (STEP(args["cap"]) * step_scale)
        tput = best["tok_s_chip"] * (1 + mid / 100)
        print(f"{label:44s} {mid:+5.1f}%  ({min(gains):+.1f} to {max(gains):+.1f})  {tput:6.0f} tok/s/chip  p90 about {p90:5.1f}  "
              f"running {res[0][1]:5.2f}/{res[1][1]:5.2f}  decode queue {res[0][3]:4.2f}/{res[1][3]:4.2f} s")

    print("\npredictions at the best point. Middle of the two queue forms; range over both forms and the slope range")
    for s in (0.4, 1, 2, 3, 4, 6):
        show(f"landing -{s} s", cut=s)
    print()
    for f in (0.99, 0.98, 0.97, 0.95, 0.90, 0.80):
        show(f"decode step x{f}", step_scale=f)
    print()
    for cap in (14, 18, 20):
        show(f"cap {cap}", cap=cap)
    print()
    for lanes, add in ((52, 0.0), (52, 0.5), (56, 0.0), (56, 1.0), (60, 1.5), (64, 2.0)):
        show(f"{lanes} lanes, landing {add:+.1f} s", lanes=lanes, cut=-add)
    print()
    show("56 lanes, landing +1.0 s, cap 18", lanes=56, cut=-1.0, cap=18)
    show("56 lanes, landing +1.0 s, decode step x0.97", lanes=56, cut=-1.0, step_scale=0.97)
    show("landing -2 s and decode step x0.97", cut=2, step_scale=0.97)
    show("landing -2 s, 56 lanes (+1.0 s), step x0.97", lanes=56, cut=1.0, step_scale=0.97)
    print()
    ceiling = best["tok_s_chip"] * best["out_at_cap"] / best["out_mean"]
    print(f"ceiling of this decode pod at cap {best['cap']}: {best['out_at_cap']:.0f} tok/s of output at the cap against "
          f"{best['out_mean']:.0f} on average today -> {ceiling:.0f} tok/s/chip ({100 * (ceiling / best['tok_s_chip'] - 1):+.1f}%) if it never idles")

if __name__ == "__main__":
    main()
