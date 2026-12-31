"""Render the PP-only frontier per model. Uses only the survey CSV."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator


def draw(data, out):
    rows = list(csv.DictReader(Path(data).open()))
    groups = sorted({r["model"] for r in rows})
    if len(groups) != 5:
        raise ValueError("Layout expects five models")
    ink = "#172d41"
    gray = "#51687e"
    line = "#8799ab"
    hot = "#bb471a"
    blue = "#006b78"
    fig, panels = plt.subplots(3, 2, figsize=(13.3, 11.7), dpi=145)
    fig.patch.set_facecolor("#fbfcfd")
    fig.subplots_adjust(
        left=0.073, right=0.965, top=0.856, bottom=0.096, wspace=0.225, hspace=0.55
    )
    fig.text(
        0.072,
        0.953,
        "TPU7x   /   AgentX   /   Pipeline-parallel prefill",
        color=ink,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.072,
        0.918,
        "Total tokens per second per physical chip  (thousands)    •    P90 decode interactivity  (tokens/s/user)",
        color=gray,
        fontsize=12,
    )
    for ax, model in zip(panels.flat, groups):
        arm = sorted(
            [r for r in rows if r["model"] == model], key=lambda r: float(r["p90"])
        )
        keep = [r for r in arm if r["pp_frontier"] == "True"]
        xx = lambda r: float(r["p90"])
        yy = lambda r: float(r["total_per_chip"]) / 1000
        left = max(0, min(xx(a) for a in arm) - 35)
        if model.startswith("Qwen3.8"):
            left = 175
        right = max(
            max(xx(a) for a in arm) * 1.07, 410 if model.startswith("GLM") else 305
        )
        if model.startswith("Kimi"):
            right = 293
        ax.set_xlim(left, right)
        ax.set_ylim(0, 1.22 * max(yy(r) for r in arm))
        ax.axvspan(200, 400, color="#fcefe3", zorder=0)
        ax.plot(
            [xx(a) for a in keep],
            [yy(a) for a in keep],
            color=line,
            lw=1.4,
            ls=(0, (3, 2)),
            zorder=2,
        )
        for a in arm:
            x = xx(a)
            y = yy(a)
            highlight = 200 <= x <= 400
            color = hot if highlight else blue
            face = color if a in keep else "white"
            ax.scatter(
                x,
                y,
                marker="o" if a["pp"] == "8" else "s",
                s=48,
                facecolor=face,
                edgecolor=color,
                linewidth=1.6,
                zorder=4,
            )
            if highlight:
                label = f"{a['P']}P{a['D']}D · c{a['cc']}"
                offset = (
                    -14
                    if (a["point"] in ("449611", "449864", "449867", "449668"))
                    else 12
                )
                align = "center"
                if a["point"] == "449867":
                    align = "right"
                if a["point"] == "447346":
                    align = "left"
                ax.annotate(
                    label,
                    (x, y),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    color=hot,
                    fontsize=8.5,
                    weight="bold",
                )
        ax.xaxis.set_major_locator(
            MaxNLocator(6, steps=[1, 2, 2.5, 5, 10], integer=True)
        )
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(axis="y", lw=0.65, color="#dae2e9")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=6, color=gray, labelcolor=gray)
        ax.set_title(model, loc="left", fontsize=13, color=ink, weight="bold", pad=11)
        ax.set_title(
            f"{arm[0]['framework']}   /   {len(arm)} points",
            loc="right",
            fontsize=9,
            color=gray,
            pad=11,
        )
    ax = panels.flat[-1]
    ax.set_axis_off()
    ax.text(
        0,
        0.96,
        "Reading these curves",
        color=ink,
        fontsize=14,
        weight="bold",
        transform=ax.transAxes,
    )
    keys = [
        Patch(color="#fcefe3", label="Target band, P90 200–400"),
        Line2D(
            [],
            [],
            lw=1.2,
            ls="--",
            color=line,
            marker="o",
            mfc=blue,
            mec=blue,
            label="Frontier within each PP family",
        ),
        Line2D(
            [],
            [],
            ls="None",
            marker="o",
            color=blue,
            mfc="white",
            label="Dominated measurement",
        ),
        Line2D(
            [],
            [],
            ls="None",
            marker="s",
            color=hot,
            label="PP4  ·  circles indicate PP8",
        ),
    ]
    ax.legend(
        handles=keys,
        frameon=False,
        labelcolor=gray,
        fontsize=10,
        loc="upper left",
        bbox_to_anchor=(-0.02, 0.88),
    )
    ax.text(
        0,
        0.14,
        "P and D count workers.  c is client concurrency.\nPanel scales and model costs differ. Compare within a panel.",
        color=gray,
        fontsize=10,
        linespacing=1.6,
        transform=ax.transAxes,
    )
    fig.text(
        0.072,
        0.027,
        "Source   InferenceX public API   /   TPU7x disaggregated AgentX   /   30 measurements through 2026-12-18   /   retrieved 2026-12-31",
        fontsize=9.2,
        color=gray,
    )
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw(*sys.argv[1:])
