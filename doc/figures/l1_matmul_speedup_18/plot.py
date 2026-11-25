#!/usr/bin/env python3
"""Publication-style boxplot of the 18 L1 matmul task-level best speedups.

Each task contributes exactly one value: reference median / candidate median
for the retained-best source recorded by the workflow. Search rounds and
repeated timing samples are not separate boxplot observations.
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

ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = ROOT / "doc/assets/l1_18_four_round_snapshot.json"
PDF_PATH = Path(__file__).resolve().parent / "l1_matmul_speedup_18.pdf"
PNG_PATH = Path(__file__).resolve().parent / "l1_matmul_speedup_18.png"
FIGURE_SIZE_IN = (3.35, 2.5)
DPI = 300
TASK_COUNT = 18
FILL = "#79ADBF"       # restrained, colorblind-safe blue
EDGE = "#283B45"
POINT = "#2D566A"
BASELINE = "#D55E00"


def load_values():
    snapshot = json.loads(INPUT_PATH.read_text())
    rows = snapshot["tasks"]
    if len(rows) != TASK_COUNT:
        raise ValueError(f"expected {TASK_COUNT} tasks, got {len(rows)}")
    values = []
    for row in rows:
        best_sha = row["state_best_relative_source_sha256"]
        candidates = [x for x in row["stages"] if x["source_sha256"] == best_sha]
        if len(candidates) != 1:
            raise ValueError(f"L1/{row['problem']:02d}: best source is not unique")
        best = candidates[0]
        if best["speedup"] is None or best["status"] not in ("passed", "confirmed_candidate"):
            raise ValueError(f"L1/{row['problem']:02d}: best result is not timed")
        if not best["target_sha_match"]:
            raise ValueError(f"L1/{row['problem']:02d}: source SHA mismatch")
        measured = [x["speedup"] for x in row["stages"] if x["speedup"] is not None]
        if not np.isclose(best["speedup"], max(measured), rtol=1e-12, atol=0):
            raise ValueError(f"L1/{row['problem']:02d}: retained result is not task maximum")
        values.append((row["problem"], best["stage"], best["speedup"]))
    return values


def main():
    rows = load_values()
    values = np.array([x[2] for x in rows], dtype=float)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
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
    # Deterministic offsets keep all task-level observations visible.
    offsets = np.linspace(-0.13, 0.13, len(values))
    ax.scatter(1 + offsets, values, s=17, facecolor=POINT, edgecolor="white",
               linewidth=0.55, zorder=4)
    ax.set_xlim(0.62, 1.38)
    ax.set_ylim(0, 4.15)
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
    fig.text(0.57, 0.055, "18 tasks; one retained-best score per task",
             ha="center", fontsize=7)
    fig.savefig(PDF_PATH, metadata={"Title": "L1 matmul task-level best speedup",
                                    "Author": "CoreForge"})
    fig.savefig(PNG_PATH, dpi=DPI)
    plt.close(fig)
    print("n=18; median=%.9f; mean=%.9f; range=[%.9f, %.9f]; above_1=%d/18" %
          (np.median(values), np.mean(values), np.min(values), np.max(values), np.sum(values > 1)))
    print(PDF_PATH)
    print(PNG_PATH)


if __name__ == "__main__":
    main()
