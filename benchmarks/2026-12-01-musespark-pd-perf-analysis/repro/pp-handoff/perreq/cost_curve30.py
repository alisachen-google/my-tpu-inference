"""Plot measured AgentX results by serving chip against the current internal cost rule.

Source CSVs use unrounded client metrics. Points from independent workloads
are shown separately. Only the VR200 reference is interpolated.
"""

import argparse
import bisect
import csv
import math
from pathlib import Path

TPU, GPU = 1.03, 3.61
REFERENCE = "j-a5022a69-466a-45a4-aadc"


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def linear(x, y, p):
    if len(x) != len(y) or any(a >= b for a, b in zip(x, x[1:])):
        raise ValueError("Expected increasing P90 values")
    if not x[0] <= p <= x[-1]:
        raise ValueError("No extrapolation")
    i = min(len(x) - 1, bisect.bisect_right(x, p))
    return y[i - 1] + (p - x[i - 1]) * (y[i] - y[i - 1]) / (x[i] - x[i - 1])


def per_dollar(rate, price):
    return 3600 * rate / price / 1e6


def compare(root):
    gpu = read(root / "VR200_DEC19.csv")
    assert len(gpu) == 6 and {r["date"] for r in gpu} == {"2026-12-19"}
    x, y = zip(
        *sorted((float(g["p90"]), float(g["tokens_per_gpu"]) * TPU / GPU) for g in gpu)
    )
    assert all(a > b > 0 for a, b in zip(y, y[1:]))
    points = []
    data = read(root / "PP8_PD_COST_DEC30.csv")
    assert len({r["job"] for r in data}) == len(data)
    for r in data:
        p = float(r["p90"])
        t = float(r["tokens_per_active_chip"])
        active = int(r["active"])
        reserved = int(r["reserved"])
        assert 250 <= p <= 450 and 0 < active <= reserved
        assert int(r["errors"]) == 0 and float(r["seconds"]) >= 3599
        assert all(math.isfinite(k) and k > 0 for k in (p, t))
        target = linear(x, y, p)
        print(
            r["job"],
            r["cluster"],
            *(
                round(i, 2)
                for i in (
                    p,
                    t,
                    per_dollar(t, TPU),
                    target,
                    per_dollar(target, TPU),
                    100 * (t / target - 1),
                    100 * (target / t - 1),
                    per_dollar(t * active / reserved, TPU),
                )
            ),
        )
        points.append((p, t, r))
    for p in [250, 275, 300, 325, 350, 375, 400, 425, 450]:
        t = linear(x, y, p)
        print("threshold", p, round(t, 2), round(per_dollar(t, TPU), 2))
    _, t, _ = next(i for i in points if i[2]["job"] == REFERENCE)
    print("P90 at anchor throughput", round(linear(tuple(-v for v in y), x, -t), 3))
    measured = [(p, t) for p, t in zip(x, y) if 250 <= p <= 450]
    for basis in ("active", "reserved"):
        candidates = [
            (s, v * int(r["active"]) / int(r[basis]), r["job"]) for s, v, r in points
        ]
        print(
            basis, "best relative to interpolation",
            max((v / linear(x, y, s), name) for s, v, name in candidates),
        )
        for p, rate in measured:
            eligible = [(v / rate, name) for s, v, name in candidates if s >= p]
            print(
                basis, "at or above measured P90", p, "TPU threshold", rate,
                "best ratio and job", max(eligible, default=None),
            )
    return x, y, points


def draw(root, path, preview=None):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": False,
            "axes.axisbelow": True,
        }
    )
    x, y, points = compare(root)
    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    fig.subplots_adjust(left=0.092, right=0.968, bottom=0.22, top=0.79)
    text, sub, grid, vr, pp, ex = (
        "#152747",
        "#415773",
        "#e3eaf2",
        "#ad4c17",
        "#165cc5",
        "#007d76",
    )
    fig.text(
        0.045,
        0.925,
        "Muse Spark Open    /    AgentX cost comparison",
        weight="bold",
        fontsize=19,
        color=text,
    )
    fig.text(
        0.045,
        0.868,
        "PP8 prefill + TP8 decode    ·    1 hour, zero error drops    ·    Higher and farther right is better",
        color=sub,
        fontsize=12,
    )
    fig.text(
        0.045,
        0.815,
        "Million total tokens per dollar",
        color=sub,
        fontsize=10.5,
        weight="bold",
    )
    ax.set_xlim(246, 454)
    ax.set_ylim(60, 152)
    ax.set_xticks([250, 275, 300, 325, 350, 375, 400, 425, 450])
    ax.set_yticks(range(60, 151, 15))
    ax.tick_params(color="white", length=0, labelcolor=sub, pad=7)
    ax.grid(axis="both", color=grid, linewidth=0.85)
    ax.set_xlabel(
        "P90 interactivity  ·  output tokens/s per user",
        color=sub,
        fontsize=11,
        labelpad=8,
    )
    xx = [250] + [v for v in x if 250 < v < 450] + [450]
    yy = [per_dollar(linear(x, y, p), TPU) for p in xx]
    ax.plot(xx, yy, color=vr, zorder=2, linewidth=2, linestyle=(0, (5, 3)))
    for p, t in zip(x, y):
        if 250 <= p <= 450:
            ax.scatter(
                p,
                per_dollar(t, TPU),
                s=74,
                marker="D",
                color=vr,
                edgecolors="white",
                linewidth=1.35,
                zorder=5,
            )
    ax.text(273, 141.4, "VR200  ·  19 Dec", color=vr, weight="bold", fontsize=11)
    layout = {
        REFERENCE: (8, -3, "CC80  ·  253.69"),
        "j-4ca4689d-ae00-402f-8248": (21, -3, "250.39"),
        "j-c01f6e21-7008-4dea-b9d9": (-10, 9, "336.49"),
        "j-d820cea8-c5a9-4b32-a47f": (5, 9, "340.30"),
        "j-188c5088-3c58-4e6e-bd98": (7, -4, "346.94"),
        "j-e23d273d-7958-4a10-b1e7": (6, -15, "297.87"),
        "j-7c5ec4c6-9d82-4f2f-a22a": (-8, 6, "297.57"),
        "j-c3f05618-31d4-4d5b-a63c": (-8, 9, "397.00"),
        "j-853eb555-0e3a-46a7-8951": (-8, 7, "444.86"),
        "j-70a68afd-1219-49f5-886a": (-8, 5, "388.95"),
        "j-0111413c-03e3-4bd5-bb6a": (-8, 7, "361.59"),
    }
    symbols = {"West8": ("o", pp), "Exos": ("s", ex), "DC": ("^", "#793391")}
    for p, t, r in points:
        rate = per_dollar(t, TPU)
        mark, col = symbols[r["cluster"]]
        focus = r["job"] == REFERENCE
        if focus:
            ax.plot(
                [p, p],
                [rate, per_dollar(linear(x, y, p), TPU)],
                color=col,
                linewidth=1.45,
            )
            ax.scatter(p, rate, s=248, color="#d0e6ff", linewidth=0, zorder=3)
        ax.scatter(
            p,
            rate,
            s=117 if focus else (40 if 297.8 <= p < 297.9 else 75),
            marker=mark,
            color=col,
            edgecolors="white",
            linewidth=1.35,
            zorder=4,
        )
        if r["job"] in layout:
            dx, dy, title = layout[r["job"]]
            ax.annotate(
                title,
                (p, rate),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                weight="bold",
                fontsize=10,
                color=col,
            )
    print("plotted", len(points))
    handles = [
        Line2D(
            [0], [0], label="PP8 on " + k, color=c, marker=m, linestyle="", markersize=8
        )
        for k, (m, c) in symbols.items()
        if any(r["cluster"] == k for _, _, r in points)
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.8,
        labelcolor=text,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.065,
        "TPU7x USD 1.03 / active chip-hour    ·    VR200 USD 3.61 / GPU-hour    ·    West8 1P2D uses 12 of 16 allocated chips",
        color=sub,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.027,
        "The dashed line interpolates between InferenceX measurements. Each PP8 marker is an independent CDK run.",
        color=sub,
        fontsize=10,
    )
    fig.savefig(path, dpi=158, metadata={"Software": "Matplotlib"})
    if preview:
        fig.savefig(preview, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preview", type=Path)
    opts = ap.parse_args()
    if opts.out:
        draw(opts.directory, opts.out, opts.preview)
    else:
        compare(opts.directory)
