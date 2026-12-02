"""Dumbbell plot of BatteryManager vs. FNIRSI FNB58 mean power per load level (valid windows only).

Offline analysis script (no phone or smart plug required).

Usage:
    python validation/plot_dumbbell.py <validation_summary.csv> [--out <dir>]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})
import matplotlib.pyplot as plt
import numpy as np

LEVELS = {
    "riposo": "Idle",
    "c1_75": "1 core, 75%",
    "c1_100": "1 core, 100%",
    "c3_100": "3 cores",
    "c4_100": "4 cores",
    "c6_100": "6 cores",
}
C_BM = "#4a90c2"
C_FNB = "#9b2226"


def plot_dumbbell(summary_csv, out_dir):
    with open(summary_csv) as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "OK"]
    bm, fnb = [], []
    for key in LEVELS:
        sel = [r for r in rows if r["level"] == key]
        bm.append(np.mean([float(r["P_internal_W"]) for r in sel]))
        fnb.append(np.mean([float(r["P_fnb58_W"]) for r in sel]))
    bm, fnb = np.array(bm), np.array(fnb)
    pct = 100 * (fnb - bm) / bm
    print(f"n={len(rows)} " + " ".join(f"{k}={p:+.1f}%" for k, p in zip(LEVELS, pct)))

    y = np.arange(len(LEVELS))[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.hlines(y, bm, fnb, color="#b0b8c1", lw=1.6, zorder=1)
    ax.scatter(bm, y, s=28, color=C_BM, edgecolors="white", linewidths=0.6, zorder=3, label="BatteryManager")
    ax.scatter(fnb, y, s=28, color=C_FNB, edgecolors="white", linewidths=0.6, zorder=3, label="FNB58")
    for yi, x, p in zip(y, fnb, pct):
        ax.annotate(f"{p:+.1f}%", xy=(x, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(LEVELS.values())
    ax.set_xlim(0, 6.6)
    ax.set_ylim(-0.6, len(LEVELS) - 0.4)
    ax.set_xlabel("Mean power (W)")
    ax.tick_params(length=2.5, width=0.6)
    ax.grid(True, axis="x", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, frameon=False,
              handletextpad=0.1, columnspacing=1.2, borderaxespad=0.3)

    fig.subplots_adjust(left=0.4, right=0.97, top=0.88, bottom=0.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "validation_dumbbell.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"Saved: {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out or (args.summary_csv.parent / "plots")
    plot_dumbbell(args.summary_csv, out_dir)


if __name__ == "__main__":
    main()
