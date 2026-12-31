"""Draw measured HBM budgets and TTFT-window matched prefix tiers from aggregated input."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw(d, dst):
    ink, gray, pp, sp = "#162e43", "#52697c", "#007579", "#b14a1b"
    fig = plt.figure(figsize=(13.2, 8.5), dpi=152, facecolor="#fbfcfe")

    def label(x, y, t, size, color=ink, **args):
        fig.text(x, y, t, fontsize=size, color=color, **args)

    label(0.057, 0.936, "Muse Spark   /   Where prefix KV lives", 21, weight="bold")
    label(
        0.057,
        0.896,
        "PP8 and SP+EP have the same physical HBM. Their usable KV budgets differ.",
        12,
        gray,
    )
    label(
        0.057, 0.827, "01    Memory per rank after loading the model", 14, weight="bold"
    )
    label(
        0.057,
        0.792,
        "Exos startup logs, GiB. Two different runs used for memory accounting only.",
        10.5,
        gray,
    )
    ax = fig.add_axes([0.135, 0.585, 0.79, 0.175], facecolor="none")
    budgets = np.array(d["memory_gib"])
    colors = ["#35556c", "#94adbf", "#bb8238", "#4e8799", "#a6d7d1"]
    y = [1, 0]
    left = np.zeros(2)
    for a, b, c in zip(budgets.T, d["layers"], colors, strict=True):
        ax.barh(
            y,
            a,
            left=left,
            height=0.60,
            color=c,
            edgecolor="white",
            linewidth=1,
            label=b,
        )
        for n, m, h in zip(left, a, y, strict=True):
            if m > 3.5:
                ax.text(
                    n + m / 2,
                    h,
                    f"{m:.2f}",
                    ha="center",
                    va="center",
                    color=ink if c in (colors[1], colors[4]) else "white",
                    fontsize=10.5,
                    weight="bold",
                )
            elif m > 1:
                ax.annotate(
                    f"{m:.2f}",
                    (n + m / 2, h + 0.30),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    color=ink,
                    size=9,
                )
        left += a
    ax.set(
        yticks=y,
        yticklabels=["PP0", "SP+EP"],
        ylim=(-0.44, 1.62),
        xlim=(0, 95.2),
        xticks=[],
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=5,
        fontsize=9.8,
        frameon=False,
        columnspacing=1.6,
    )
    label(
        0.057,
        0.470,
        "02    Share of cached prefix tokens served from HBM",
        14,
        weight="bold",
    )
    label(
        0.057,
        0.437,
        "West8 CC66, same 916 turns. Both runs had equal cached and output lengths, with prompt lengths within 8 tokens.",
        10.3,
        gray,
    )
    bx = fig.add_axes([0.090, 0.138, 0.58, 0.253], facecolor="none")
    x = np.arange(5)
    row = np.array(d["paired"])
    for i, (offset, c, t) in enumerate([(-0.185, pp, "PP8"), (0.185, sp, "SP+EP")]):
        bx.bar(x + offset, row[:, i + 1], 0.35, color=c, label=t)
        for xpos, h in zip(x + offset, row[:, i + 1], strict=True):
            bx.text(
                xpos,
                h + 2.35,
                f"{h:.1f}",
                size=9.5,
                color=c,
                weight="bold",
                ha="center",
            )
    bx.set_axisbelow(True)
    bx.grid(axis="y", linewidth=0.7, color="#dfe6ec")
    bx.set(
        ylim=(0, 102),
        yticks=[0, 25, 50, 75, 100],
        xticks=x,
        xticklabels=[
            f"{s}\nn={int(n)}" for s, n in zip(d["ranges"], row[:, 0], strict=True)
        ],
    )
    bx.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bx.legend(loc="upper right", frameon=False, ncol=2, fontsize=10, handlelength=1.2)
    for a in (ax, bx):
        for spine in a.spines.values():
            spine.set_visible(False)
        a.tick_params(axis="both", length=0, labelsize=10, colors=ink, pad=7)
    label(0.091, 0.064, "Cached prefix length in tokens  ·  1K = 1,024", 9.6, gray)
    p = sum(row[3:, 3]) / sum(row[:, 3])
    label(0.726, 0.356, f"{p:.1%}", 24, pp, weight="bold")
    label(0.726, 0.318, "of excess PP host-hit tokens", 10.4, ink, weight="bold")
    label(0.726, 0.284, "came from prefixes ≥ 256K.", 10.5, ink)
    label(0.726, 0.213, "Both sides hit the same prefix.", 10.5, ink)
    label(0.726, 0.181, "The difference was its location.", 10.5, ink)
    label(0.726, 0.113, "Single-sequence subset only.", 9.6, gray)
    label(0.726, 0.084, "Logical hits can differ from DMA.", 9.6, gray)
    fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
