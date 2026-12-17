"""Capacity and training-time figure of the simulated-counts experiment (toy_capacity.pdf).

The other five figures of the experiment are written by simulated_data_revised.ipynb. This one needs longer training
runs and larger networks, which are run with run_models.py: results/main.json, small_20k.json and large.json.
Each panel plots a per-dimension statistic of the generated samples against the real one
(median over training runs, bar = interquartile range), in the style of the main-text figure.

  python capacity_figure.py [output directory, default ../simulated_data_figures]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "simulated_data_figures")
INK, MUTED, GRID = "#191919", "#666666", "#E4E4E4"
MODELS = [("CountsDiff", "cd_cos", "#00008B", "o"), ("Gaussian", "g_lin_eps_raw", "#BF00BF", "s"), ("Masked", "masked_pm", "#3F9BEA", "^")]
W = 6.75  # ICML text width in inches; text sizes are in points at that width
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "font.family": "DejaVu Sans", "savefig.dpi": 230,
                     "pdf.fonttype": 42})
FILES = {("small", 4000): "main.json", ("small", 20000): "small_20k.json", ("large", 4000): "large.json", ("large", 20000): "large.json"}


def rows(cap, steps):
    """Result rows of one setting."""
    return [r for r in json.load(open(os.path.join(HERE, "results", FILES[(cap, steps)]))) if r["cap"] == cap and r["n_steps"] == steps]


def panel(ax, R, key, lo, hi, ticks, ticklabels, xticks, lin=2e-3):
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    for _, arm, color, marker in MODELS:
        runs = [r for r in R if r["arm"] == arm]
        x = np.array(runs[0]["real_" + key])
        Y = np.array([r[key] for r in runs])
        med = np.median(Y, 0)
        q1, q3 = np.percentile(Y, [25, 75], axis=0)
        ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt=marker, ms=4.8, color=color, mec="white", mew=0.5, elinewidth=0.8, alpha=0.95, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=lin, linscale=0.35)   # zero is drawn at the bottom of the axis
    ax.set_xlim(lo, hi); ax.set_ylim(-lin * 0.25, hi)
    labels = dict(zip(ticks, ticklabels))
    ax.set_xticks(xticks); ax.set_xticklabels([labels[t] for t in xticks])   # fewer labels on the narrow x axes
    ax.set_yticks(ticks); ax.set_yticklabels(ticklabels)
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.5, zorder=0)


def toy_capacity():
    settings = [("small", 4000, "1 layer of 48\n4k steps"), ("small", 20000, "1 layer of 48\n20k steps"),
                ("large", 4000, "3 layers of 256\n4k steps"), ("large", 20000, "3 layers of 256\n20k steps")]
    fig, axes = plt.subplots(2, 4, figsize=(W, 4.6), sharex="row", sharey="row")
    for c, (cap, steps, title) in enumerate(settings):
        R = rows(cap, steps)
        panel(axes[0, c], R, "nz_per_dim", 6e-3, 1.25, [0, 0.01, 0.1, 1], ["0", "1%", "10%", "100%"], [0.01, 0.1])
        panel(axes[1, c], R, "var_per_dim", 6e-3, 400, [0, 0.01, 0.1, 1, 10, 100], ["0", "0.01", "0.1", "1", "10", "100"], [0.01, 1, 100])
        axes[0, c].set_title(title, color=INK, pad=5)
        by_arm = {a: [r for r in R if r["arm"] == a] for _, a, _, _ in MODELS}
        print(f"{cap:5s} {steps:6d}: runs {[len(v) for v in by_arm.values()]} parameters {[v[0].get('n_params') for v in by_arm.values()]} "
              f"masked hidden width {by_arm['masked_pm'][0].get('hidden')}")
    axes[0, 0].set_ylabel("Generated non-zero share"); axes[1, 0].set_ylabel("Generated variance")
    axes[0, 1].set_xlabel("Real non-zero share", x=1.06)   # centred under the four panels
    axes[1, 1].set_xlabel("Real variance", x=1.06)
    hs = [plt.Line2D([], [], marker=mk, ls="", color=col, mec="white", mew=0.5, ms=7, label=name) for name, _, col, mk in MODELS]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5525, 1.0), handletextpad=0.2, columnspacing=1.4)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.83, bottom=0.105, hspace=0.5, wspace=0.12)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "toy_capacity.pdf"))
    plt.close(fig)
    print("wrote", os.path.join(OUT, "toy_capacity.pdf"))


if __name__ == "__main__":
    toy_capacity()
