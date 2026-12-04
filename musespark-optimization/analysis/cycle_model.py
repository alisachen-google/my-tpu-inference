#!/usr/bin/env python3
"""Closed-loop model of the Muse Spark P/D pairing behind the predictions in PLAN.md (version 2.2).

Inputs, both in this directory:
    runs-2026-12-03.json     the client's published result of every run (requests per second, mean end-to-end
                             latency, tokens per request ...), read from the bench logs by fetch_results.py
    regime-2026-12-03.json   the decode pod's state per run (running requests, decode queue), from regime.py

Structure:
    cycle = lanes / requests per second = A + B x e2e                 (1) the client: a line fitted over the runs
    e2e   = P + decode queue + decode time                            (2) P = everything before the decode queue
    decode time  = K_D x step(running), step = 8.5 + 1.18 x running ms, running = requests per second x decode time
    decode queue = a function of the decode's load, in two forms      (3) the weak part, so both forms are carried

(1) is measured by the client alone (both sides of it). Its slope has a second, independent measurement: across
the runs, the time a lane has at least one request in flight grows 0.73 s per second of latency, because requests
of one lane overlap, and a lane's idle time per request is constant at 18 to 20 s (reqstats.py).
(3) "erlang": KAPPA x the Erlang C wait for `cap` slots. "power": C_P x decode time x u^3 / (1 - u), u = running / cap.
One constant each, fitted on the best run.

P is an input. The model does not predict the prefill side, and it works in requests per second: tokens per
request depend on the number of lanes (see the last table), so a change of lanes needs that factor too.

Run it: python3 cycle_model.py
"""
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = lambda n: 8.5 + 1.18 * n  # ms, megakernel v2 decode, 4-token verify (journal entry 24)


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


def solve(lanes, cap, p, a, b, k_d, form, const, step_scale=1.0):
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
        qw = queue_wait(form, const, cap, n, d)
        if lanes / (a + b * (p + qw + d)) > x:
            lo = x
        else:
            hi = x
    return x, n, d, qw


def fit_line(pts):
    mx = st.mean(p[0] for p in pts)
    my = st.mean(p[1] for p in pts)
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    return my - b * mx, b


def main():
    runs = json.load(open(os.path.join(HERE, "runs-2026-12-03.json")))
    reg = {r["job"]: r for r in json.load(open(os.path.join(HERE, "regime-2026-12-03.json")))}
    for r in runs:
        r["x"] = r["request_throughput"]
        r["e2e"] = r["mean_e2el_ms"] / 1e3
        r["cycle"] = r["lanes"] / r["x"]
        r["label"] = f"{r['lanes']} lanes, {r['pool_gb']} GB" + (f", cap {r['cap']}" if r["cap"] != 16 else "") + (", 8192 chunks" if "8192" in r["note"] else "")
    best = next(r for r in runs if r["note"] == "best")

    # (1) the client's line. Fitted on the runs read before 2026-12-03 22:00 PST, checked on the ones read after.
    old = [r for r in runs if not r["note"].startswith("new") and r["lanes"] <= 56]
    new = [r for r in runs if r["note"].startswith("new")]
    a_old, b_old = fit_line([(r["e2e"], r["cycle"]) for r in old])
    print(f"(1) cycle = {a_old:.2f} + {b_old:.3f} x e2e, fitted on the {len(old)} runs with 32 to 56 lanes that were known when the line was first drawn")
    print(f"{'run':30s} {'e2e':>6s} {'cycle':>6s} {'line':>6s} {'error':>6s}")
    for r in runs:
        line = a_old + b_old * r["e2e"]
        mark = "  <- not in the fit" if r not in old else ""
        print(f"{r['label']:30s} {r['e2e']:6.2f} {r['cycle']:6.2f} {line:6.2f} {100 * (line / r['cycle'] - 1):+5.1f}%{mark}")
    errs = [abs(100 * ((a_old + b_old * r["e2e"]) / r["cycle"] - 1)) for r in new]
    print(f"    runs read afterwards ({len(new)}): largest error {max(errs):.1f}%, mean {st.mean(errs):.1f}%")
    fitset = [r for r in runs if r["lanes"] <= 56]
    a, b = fit_line([(r["e2e"], r["cycle"]) for r in fitset])
    slopes = [fit_line([(r["e2e"], r["cycle"]) for r in fitset if r is not skip])[1] for skip in fitset]
    print(f"    refit on all {len(fitset)} runs with 32 to 56 lanes: cycle = {a:.2f} + {b:.3f} x e2e; slope with one run left out {min(slopes):.3f} to {max(slopes):.3f}")

    # (2), (3): decode constants from the best run.
    g = reg[best["job"]]
    n0, q0 = g["running"], g["dec_queue"]
    d0 = n0 / best["x"]
    k_d = d0 / STEP(n0)
    kappa = q0 / erlang_c_wait(best["cap"], n0, d0)
    u = n0 / best["cap"]
    c_p = q0 / (d0 * u**3 / (1 - u))
    p0 = best["e2e"] - q0 - d0
    forms = (("erlang", kappa), ("power", c_p))
    print(f"\n(2) best run: e2e {best['e2e']:.2f} s = P {p0:.2f} + decode queue {q0:.2f} + decode {d0:.2f}; K_D = {k_d:.4f}; (3) KAPPA = {kappa:.2f}, C_P = {c_p:.3f}")
    a0 = best["cycle"] - b * best["e2e"]
    print(f"    A re-anchored on the best run for the predictions: {a0:.2f} (line: {a:.2f})")

    print("\nchecks: lanes, cap and P of each run are inputs (P = its e2e minus its decode queue and decode time); the rest is global")
    print(f"{'run':30s} {'req/s':>6s} | {'erlang':>7s} {'err':>6s} {'queue':>5s} | {'power':>7s} {'err':>6s} {'queue':>5s} | {'queue meas':>10s} {'running':>7s} {'model':>6s}")
    worst = {"erlang": 0.0, "power": 0.0}
    for r in runs:
        if r is best or r["job"] not in reg:
            continue
        gg = reg[r["job"]]
        p = r["e2e"] - gg["dec_queue"] - gg["running"] / r["x"]
        cells = []
        for form, const in forms:
            x, n, d, qw = solve(r["lanes"], r["cap"], p, a, b, k_d, form, const)
            err = 100 * (x / r["x"] - 1)
            if r["lanes"] <= 56:
                worst[form] = max(worst[form], abs(err))
            cells.append(f"{x:7.3f} {err:+5.1f}% {qw:5.2f}")
        print(f"{r['label']:30s} {r['x']:6.3f} | {cells[0]} | {cells[1]} | {gg['dec_queue']:10.2f} {gg['running']:7.2f} {n:6.2f}")
    print(f"    largest error at 32 to 56 lanes: erlang {worst['erlang']:.1f}%, power {worst['power']:.1f}%")

    base = dict(lanes=best["lanes"], cap=best["cap"], p=p0)

    def show(label, step_scale=1.0, **kw):
        args = dict(base)
        cut = kw.pop("cut", 0.0)
        args.update(kw)
        args["p"] -= cut
        res = [solve(a=a0, b=b, k_d=k_d, form=f, const=c, step_scale=step_scale, **args) for f, c in forms]
        res += [solve(a=best["cycle"] - bb * best["e2e"], b=bb, k_d=k_d, form=f, const=c, step_scale=step_scale, **args)
                for bb in (min(slopes), max(slopes)) for f, c in forms]
        gains = [100 * (r[0] / best["x"] - 1) for r in res]
        mid = (gains[0] + gains[1]) / 2
        p90 = best["p90_interactivity_tok_s"] * STEP(best["cap"]) / (STEP(args["cap"]) * step_scale)
        print(f"{label:34s} {mid:+5.1f}%  ({min(gains):+.1f} to {max(gains):+.1f})  {best['token_throughput_per_chip'] * (1 + mid / 100):6.0f} tok/s/chip  p90 about {p90:5.1f}  "
              f"running {res[0][1]:5.2f}/{res[1][1]:5.2f}  decode queue {res[0][3]:4.2f}/{res[1][3]:4.2f} s")

    print("\npredictions at the best point, 48 lanes. Middle of the two queue forms; range over both forms and the slope range")
    for s in (0.3, 0.5, 1, 2, 3, 4):
        show(f"time before the decode queue -{s} s", cut=s)
    print()
    for f in (0.99, 0.98, 0.97, 0.95, 0.90, 0.80):
        show(f"decode step x{f}", step_scale=f)
    print()
    for cap in (14, 18):
        show(f"cap {cap}", cap=cap)
    print()
    show("-2 s and decode step x0.98", cut=2, step_scale=0.98)
    show("-4 s and decode step x0.98", cut=4, step_scale=0.98)

    print("\nlanes are measured, not predicted (76 GB pool, cap 16)")
    print(f"{'lanes':>5s} {'req/s':>7s} {'tokens/request':>14s} {'tok/s/chip':>10s} {'p90':>6s} {'e2e':>6s} {'cache read / theoretical':>25s}")
    for r in runs:
        if r["pool_gb"] == 76 and r["cap"] == 16:
            print(f"{r['lanes']:5d} {r['x']:7.3f} {(r['mean_input_tokens'] + r['mean_output_tokens']) / 1e3:13.1f}K {r['token_throughput_per_chip']:10.0f} {r['p90_interactivity_tok_s']:6.1f} {r['e2e']:6.2f} {r['cache_read_pct']:12.2f} / {r['theoretical_hit_pct']:.2f}")
    ceiling = best["token_throughput_per_chip"] * g["out_at_cap"] / g["out_mean"]
    print(f"\nceiling of this decode pod at cap {best['cap']}: {g['out_at_cap']:.0f} tok/s of output at the cap against {g['out_mean']:.0f} on average "
          f"-> {ceiling:.0f} tok/s/chip ({100 * (ceiling / best['token_throughput_per_chip'] - 1):+.1f}%) if it never idles")


if __name__ == "__main__":
    main()
