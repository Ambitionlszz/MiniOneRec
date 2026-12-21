"""Rebuild the README figures with Python and matplotlib."""
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK, MUTED, BLUE, TEAL = "#142f43", "#445f73", "#2457b4", "#007665"


def trace():
    run = json.loads((RESULTS / "trace.json").read_text())
    first = run["items"][0]
    tokens = ["Catalog", *re.findall("<[^>]+>", first["sid"])]
    fig, ax = plt.subplots(figsize=(10.8, 3.38))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    fig.set_facecolor("#f3f7fb")
    ax.text(.04, .845, "From a three-item history to one prediction", fontsize=18,
            weight="bold", color=INK)
    history = "  /  ".join(str(x["item"]) for x in run["history"])
    ax.text(.04, .73, f"Input IDs:  {history}       Beam width: 50       Seed: {run['seed']}       Graph: {run['graph']}",
            fontsize=11.8, color=MUTED)
    xs = [.135, .38, .62, .865]
    for i, (x, token, n) in enumerate(zip(xs, tokens, first["prefix_cardinality"])):
        color = INK if i == 0 else TEAL if i == 3 else BLUE
        ax.text(x, .546, token, color=color, size=15, ha="center", va="center",
                family="DejaVu Sans Mono", weight="bold")
        ax.text(x, .385, f"{n:,} item" + ("s" if n > 1 else ""), size=13.5, color=color, ha="center")
        if i:
            ax.annotate("", (x-.077, .49), (xs[i-1]+.077, .49),
                        arrowprops=dict(arrowstyle="->", color="#8499ac", lw=1.7, mutation_scale=15))
    ax.axhline(.266, .04, .96, color="#cddae4", lw=1)
    ax.text(.04, .11, f"#{first['item']}", size=13, weight="bold", color=TEAL)
    ax.text(.148, .11, first["title"], size=12.4, color=INK)
    fig.savefig(HERE / "decoding.png", dpi=180)
    plt.close(fig)


def ablation():
    with (RESULTS / "paired.csv").open() as handle:
        rows = {r["contrast"]:r for r in csv.DictReader(handle) if r["metric"] == "NDCG@10"}
    compares = [
        ("teacher_pg vs multi", "Multi-task SFT"),
        ("teacher_pg vs single", "Single-task SFT"),
        ("teacher_pg vs continue", "Continued SFT"),
        ("teacher_pg vs legal_pg", "Without soft labels"),
        ("teacher_pg vs teacher", "Without GRPO"),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 4.45))
    fig.subplots_adjust(left=.24, right=.865, bottom=.14, top=.75)
    fig.text(.04, .877, "Which training decisions move NDCG@10?", color=INK, fontsize=18, weight="bold")
    fig.text(.04, .79, "Full model minus each alternative  /  Paired 95% intervals over 1,987 users",
             color=MUTED, fontsize=12)
    for i, (contrast, label) in enumerate(compares):
        row = rows[contrast]
        x, lo, hi = [float(row[key]) for key in ("delta", "lower95", "upper95")]
        color = BLUE if i < 3 else TEAL
        ax.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt="o", c=color, capsize=5,
                    linewidth=2.3, capthick=2, markersize=8)
        ax.text(.01345, i, f"{x:+.5f}", ha="left", va="center", size=12,
                weight="bold", color=color)
    ax.set(xlim=(-.00085, .013), ylim=(4.55, -.55))
    ax.set_yticks(range(len(compares)), [label for _,label in compares])
    ax.set_xticks([.003*i for i in range(5)], ["0", ".003", ".006", ".009", ".012"])
    ax.axvline(0, color=MUTED, lw=1.1)
    ax.grid(axis="x", color="#dee6ee")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0, labelsize=12, pad=7)
    fig.savefig(HERE / "ablation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    trace()
    ablation()
