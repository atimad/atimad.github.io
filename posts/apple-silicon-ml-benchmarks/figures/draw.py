"""Render the article charts from the released mlx-m5-bench evidence."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("evidence", type=Path, help="Path to mlx-m5-bench/docs/evidence")
source = parser.parse_args().evidence
out = Path(__file__).parent
tasks = ("classification", "regression")


def load(relative_path):
    return json.loads((source / relative_path).read_text())


def setup(title, ylabel):
    fig, ax = plt.subplots(figsize=(4.55, 3.05), layout="constrained")
    ax.set_title(title, loc="left", fontweight="bold", pad=13)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(out / f"{name}-{theme}.svg")
    fig.savefig(out / f"{name}-{theme}.png", dpi=180)
    plt.close(fig)


def log_ticks(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def ratios(ax, rows, key, metric=None):
    ax.axhline(1, color=muted, linewidth=1, linestyle=(0, (4, 3)))
    for task, color, marker in zip(tasks, (blue, teal), ("o", "s"), strict=True):
        selected = sorted((r for r in rows if r["task"] == task), key=lambda r: r[key])
        samples = [[p["cpu_over_metal"] for p in (r[metric] if metric else r)["passes"]]
                   for r in selected]
        centers = [median(s) for s in samples]
        spread = [[m - min(s) for m, s in zip(centers, samples)],
                  [max(s) - m for m, s in zip(centers, samples)]]
        ax.errorbar([r[key] for r in selected], centers, yerr=spread,
                    label=task.capitalize(), c=color, marker=marker, markersize=3,
                    lw=1.4, elinewidth=.75, capsize=1.4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))


baseline = load("xgboost-baseline/timing/summary.json")
training = load("xgboost-training-sweep/comparison.json")
queries = load("xgboost-query-sweep/comparison.json")
features = load("xgboost-feature-sweep/comparison.json")

for theme, colors in {
    "light": ("#f5f8fb", "#182e43", "#455f74", "#c9d6e0", "#3158a4", "#00776d"),
    "dark": ("#17232e", "#e9f1fa", "#a9c0d2", "#35495a", "#99b9ff", "#53d6c0"),
}.items():
    bg, ink, muted, grid, blue, teal = colors
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": ink, "axes.labelcolor": ink, "xtick.color": muted,
        "ytick.color": muted, "figure.facecolor": bg, "axes.facecolor": bg,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.spines.bottom": False, "grid.color": grid, "legend.frameon": False,
    })

    fig, ax = setup("When training shifts to Metal", "CPU time ÷ Metal time")
    ratios(ax, training, "train_rows", "train_s")
    log_ticks(ax, [3, 32, 256, 2048, 16384, 75000])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Training rows")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "training-scale")

    fig, ax = setup("Near the training crossover", "CPU time ÷ Metal time")
    ratios(ax, [r for r in training if 160 <= r["train_rows"] <= 512], "train_rows", "train_s")
    ax.set_xticks([192, 256, 352, 448, 512])
    ax.set_xlabel("Training rows")
    ax.text(204, 1.18, "208 rows", color=teal, fontsize=9)
    ax.text(451, .85, "464 rows", color=blue, fontsize=9, ha="right")
    for x, color, task, offset in [(208, teal, "regression", (204, 1.174)),
                                    (464, blue, "classification", (450, .865))]:
        row = next(r for r in training if r["task"] == task and r["train_rows"] == x)
        y = median(p["cpu_over_metal"] for p in row["train_s"]["passes"])
        ax.annotate("", xy=(x, y), xytext=offset, arrowprops={"arrowstyle": "-", "color": color})
    save(fig, "training-detail")

    for metric, title, label in [
        ("train_s", "Training", "baseline-train"),
        ("predict_s", "Warmed prediction", "baseline-predict"),
    ]:
        fig, ax = setup(title, "Latency (ms)")
        for engine, offset, color, name in [
            ("cpu", -0.18, blue, "CPU XGBoost"), ("metal", .18, teal, "Metal"),
        ]:
            values = [next(r[metric]["median"] for r in baseline
                           if r["task"] == task and r["engine"] == engine) * 1000
                      for task in tasks]
            bars = ax.bar([x + offset for x in range(2)], values, width=.32, color=color, label=name)
            ax.bar_label(bars, labels=[f"{v:.1f}" if metric == "train_s" else f"{v:.2f}"
                                      for v in values], padding=3, fontsize=9)
        ax.set_xticks([0, 1], ["Classification", "Regression"])
        ax.set_ylim(0, 335 if metric == "train_s" else 4.7)
        ax.legend(loc="upper center", ncols=2, fontsize=8)
        save(fig, label)

    for detail in (False, True):
        fig, ax = setup("Near the prediction crossover" if detail else "From single rows to batches",
                        "CPU time ÷ Metal time")
        ratios(ax, [r for r in queries if 3072 <= r["query_rows"] <= 4096] if detail else queries,
               "query_rows")
        if detail:
            ax.set_xticks([3072, 3360, 3648, 4096], ["3,072", "3,360", "3,648", "4,096"])
            ax.axvline(3360, lw=.8, ls=":", color=muted)
        else:
            log_ticks(ax, [1, 16, 128, 512, 4096, 25000])
            ax.axvline(512, lw=.8, ls=":", color=muted)
            ax.legend(loc="upper left", fontsize=9)
        ax.set_xlabel("Rows per prediction call")
        save(fig, "query-detail" if detail else "query-scale")

    for task in tasks:
        for metric, operation, code in [
            ("train_s", "training", "train"), ("predict_s", "warmed prediction", "predict"),
        ]:
            fig, ax = setup(f"{task.capitalize()} · {operation}", "Latency (ms)")
            selected = sorted((r for r in features if r["task"] == task), key=lambda r: r["features"])
            for engine, color, marker, name in [
                ("cpu", blue, "o", "CPU XGBoost"), ("metal", teal, "s", "Metal"),
            ]:
                ax.plot([r["features"] for r in selected], [r[metric][f"{engine}_ms"] for r in selected],
                        color=color, marker=marker, ms=3.4, lw=1.55, label=name,
                        linestyle="--" if engine == "cpu" else "-")
            log_ticks(ax, [32, 64, 128, 256, 512])
            if code == "train":
                ax.set_yscale("log")
                ax.set_yticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
            else:
                ax.set_ylim(0, 7)
            ax.set_xlabel("Features")
            ax.legend(loc="upper left", fontsize=8)
            save(fig, f"features-{task}-{code}")
