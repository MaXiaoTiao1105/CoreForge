#!/usr/bin/env python3
"""Plot one matmul box from nine task-level best recorded speedups.

Input is read-only. Each task contributes exactly ONE value: the ratio of
same-round reference/candidate medians for its retained-best source SHA.
The box describes variation across tasks, not timing repeats or search rounds.
Requires Python 3, numpy and matplotlib; run from any working directory.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np

# Input, columns, filtering and transformation are explicit and frozen.
DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = DIRECTORY.parents[1] / "assets" / "l1_four_round_snapshot.json"
TASK_IDS = (2, 3, 4, 6, 7, 9, 10, 11, 15)
SELECT_BY = "best_relative_source_sha256"
NUMERATOR_COLUMN = "reference_ns"   # same-round median, nanoseconds
DENOMINATOR_COLUMN = "candidate_ns" # same-round median, nanoseconds
FIGURE_SIZE_IN = (3.35, 2.5)
DPI = 300
PDF_PATH = DIRECTORY / "l1_matmul_speedup.pdf"
PNG_PATH = DIRECTORY / "l1_matmul_speedup.png"
# Restrained, colorblind-friendly blue/orange with black box statistics.
FILL = "#79ADBF"
EDGE = "#283B45"
POINT = "#2D566A"
BASELINE = "#D55E00"


def load_best_values():
    snapshot = json.loads(INPUT_PATH.read_text())
    tasks = {row["problem"]: row for row in snapshot["completed"]}
    rows = []
    for problem in TASK_IDS:
        task = tasks[problem]
        retained = [row for row in task["stages"]
                    if row["source_sha256"] == task[SELECT_BY]]
        if len(retained) != 1:
            raise ValueError(f"L1/{problem:02d}: expected exactly one retained source")
        row = retained[0]
        if row["status"] != "passed" or not row["arm_verified"]:
            raise ValueError(f"L1/{problem:02d}: unverified result")
        numerator, denominator = row[NUMERATOR_COLUMN], row[DENOMINATOR_COLUMN]
        if numerator <= 0 or denominator <= 0:
            raise ValueError("Timing medians must be positive")
        speedup = numerator / denominator
        all_scores = [s[NUMERATOR_COLUMN] / s[DENOMINATOR_COLUMN]
                      for s in task["stages"]]
        if not np.isclose(speedup, max(all_scores), rtol=1e-12, atol=0):
            raise ValueError("Retained source differs from the recorded best score")
        rows.append((problem, row["stage"], task["run"], speedup))
    return rows


def main():
    rows = load_best_values()
    values = np.array([row[3] for row in rows])
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.20, top=0.82)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#D2D6D8", linewidth=0.6, linestyle="--")
    ax.boxplot([values], positions=[1], widths=0.36, patch_artist=True,
               whis=1.5, showfliers=False,
               boxprops={"facecolor": FILL, "edgecolor": EDGE, "linewidth": 1.0},
               whiskerprops={"color": EDGE, "linewidth": 1.0},
               capprops={"color": EDGE, "linewidth": 1.0},
               medianprops={"color": "#111111", "linewidth": 1.3})
    ax.axhline(1, color=BASELINE, linestyle="--", linewidth=1.15, zorder=2)
    # Stable offsets make all nine task-level values visible, including outliers.
    offsets = np.array([-0.11, 0.04, -0.03, 0.10, -0.09, 0.06, -0.01, 0.12, -0.06])
    ax.scatter(1 + offsets, values, s=20, facecolor=POINT, edgecolor="white",
               linewidth=0.65, zorder=4)
    ax.set_xlim(0.62, 1.38)
    ax.set_ylim(0, 4.05)
    ax.set_xticks([1], ["matmul"])
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_ylabel("Speedup over PyTorch CPU")
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", width=0.8, length=3)
    fig.legend(handles=[
        Patch(facecolor=FILL, edgecolor=EDGE, label="CoreForge-CPU"),
        Line2D([0], [0], color=BASELINE, linestyle="--", linewidth=1.15,
               label="PyTorch CPU = 1"),
    ], loc="upper center", bbox_to_anchor=(0.55, 0.985), ncol=2,
        frameon=False, fontsize=7.5, handlelength=1.5, columnspacing=1.1)
    fig.text(0.57, 0.055, "9 tasks; one retained-best score per task",
             ha="center", fontsize=7)
    fig.savefig(PDF_PATH, metadata={"Title": "Matmul task-level best speedup",
                                  "Author": "CoreForge"})
    fig.savefig(PNG_PATH, dpi=DPI)
    plt.close(fig)
    for problem, stage, run, value in rows:
        print(f"L1/{problem:02d}  {run}  round={stage}  speedup={value:.9f}")
    print(f"n={len(values)}; median={np.median(values):.9f}; "
          f"range=[{values.min():.9f}, {values.max():.9f}]; "
          f"above_1={int(np.sum(values > 1))}/{len(values)}")
    print(PDF_PATH)
    print(PNG_PATH)


if __name__ == "__main__":
    main()
