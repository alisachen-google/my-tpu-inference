"""mixsplit.py: split the P/D-to-aggregated gap in tok/s per chip into requests per chip-second and tokens per
request, at equal p90 interactivity. The aggregated line is interpolated linearly in p90 between measured runs.

Inputs are the run summaries (successful requests / window, total tok/s, chips), read with ubres.sh / gscres.sh.
"""
# name, p90, tok/s per chip, requests per s, chips
AGG = [  # capped aggregated engine, 32 lanes, 4 chips, gsc, one hour
    ("j-fe801e78-3f84-4bc1-98e2", 95.0, 43754, 1.075, 4),
    ("j-f3c00dd2-fd79-4752-9caa", 120.4, 43247, 1.047, 4),
    ("j-a6575990-b481-42b6-8d94", 129.9, 42140, 1.020, 4),
    ("j-d184d1dd-3d62-46f2-bb47", 167.0, 39511, 0.954, 4),
    ("j-d97a042b-a84a-474c-8c0f", 233.6, 33122, 0.764, 4),
    ("j-fd303136-27a7-4427-a2ca", 250.0, 32222, 0.749, 4),
    ("j-76688717-9e5d-493d-b655", 283.1, 30955, 0.716, 4),
    ("j-c8544531-c2f5-4035-8804", 313.0, 28538, 0.655, 4),
]
PD = [  # 1P:1D, 8 chips, nap, 2,700 s, draft kernels on; (name, cap, lanes, p90, tok/s per chip, requests per s)
    ("fw24c56", 24, 56, 102.8, 35751, 2.021),
    ("fw20c56", 20, 56, 115.2, 35838, 1.950),
    ("fw16c", 16, 56, 144.1, 37122, 1.961),
    ("df16on", 16, 56, 146.5, 37890, 1.996),
    ("fw12c", 12, 50, 169.4, 35354, 1.812),
    ("df12on", 12, 50, 171.6, 35571, 1.827),
    ("df10on", 10, 46, 186.0, 33671, 1.673),
    ("df8on", 8, 42, 220.3, 30358, 1.585),
    ("df6on", 6, 36, 257.0, 27338, 1.369),
]


def agg_at(p90):
    for (_, p0, t0, r0, c0), (_, p1, t1, r1, c1) in zip(AGG, AGG[1:]):
        if p0 <= p90 <= p1:
            f = (p90 - p0) / (p1 - p0)
            return t0 + f * (t1 - t0), (r0 + f * (r1 - r0)) / c0
    raise ValueError(p90)


print("| P/D run | Cap, lanes | p90 | tok/s per chip, P/D / aggregated | Gap | Requests per chip-second, P/D / aggregated | Gap | Tokens per request, P/D / aggregated | Gap |")
print("|---|---|---|---|---|---|---|---|---|")
gt, gr, gm = [], [], []
for n, cap, lanes, p90, tok, rps in PD:
    at, ar = agg_at(p90)
    r = rps / 8
    m, am = tok / r, at / ar
    gt.append(tok / at - 1); gr.append(r / ar - 1); gm.append(m / am - 1)
    print(f"| `{n}` | {cap}, {lanes} | {p90:.1f} | {tok:,} / {at:,.0f} | {gt[-1]*100:+.1f}% | {r:.4f} / {ar:.4f} | {gr[-1]*100:+.1f}% | {m/1e3:.1f}K / {am/1e3:.1f}K | {gm[-1]*100:+.1f}% |")
s = lambda v: sorted(v)[len(v) // 2]
print(f"\nmedian gap: tok/s {s(gt)*100:+.1f}%, requests per chip-second {s(gr)*100:+.1f}%, tokens per request {s(gm)*100:+.1f}%")
print(f"range: tok/s {min(gt)*100:+.1f}% to {max(gt)*100:+.1f}%, requests {min(gr)*100:+.1f}% to {max(gr)*100:+.1f}%, mix {min(gm)*100:+.1f}% to {max(gm)*100:+.1f}%")

# The designated aggregated target: the four `devjain-tp-best` jobs (4 chips each), measured points only.
# (lanes, job, p90, tok/s per chip, requests per s)
TARGET = [
    (32, "j-c4ff0378-70df-4de9-9a9c", 113.1, 41528, 1.010),
    (22, "j-70831c76-1413-4fe6-9bb7", 221.9, 29601, 0.765),
    (16, "j-a9854b16-951f-4748-8d6c", 252.8, 25462, 0.677),
]
print("\n| Target job (lanes) | Target: tok/s per chip at p90; requests per chip-second; tokens per request | Nearest P/D run | P/D | tok/s gap | Request-rate gap |")
print("|---|---|---|---|---|---|")
for lanes, job, p90, tok, rps in TARGET:
    n, cap, pl, pp, ptok, prps = min(PD, key=lambda r: abs(r[3] - p90))
    r, pr = rps / 4, prps / 8
    print(f"| `{job}` ({lanes}) | {tok:,} at {p90}; {r:.4f}; {tok/r/1e3:.1f}K | `{n}` (cap {cap}, {pl} lanes) | {ptok:,} at {pp}; {pr:.4f}; {ptok/pr/1e3:.1f}K | {(ptok/tok-1)*100:+.1f}% | {(pr/r-1)*100:+.1f}% |")
