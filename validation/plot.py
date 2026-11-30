"""Plot BatteryManager vs. FNIRSI FNB58 validation traces and linear calibration.

Offline analysis script (no phone or smart plug required).

Usage:
    python validation/plot.py <battery_dir> <bypass_dir> [--out <dir>]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import read_windows
from config import BYPASS_MAX_A

BATTERY_TAG = "BatteryMgr:DataCollectionService: stats =>"
PALETTE = ["#6c757d", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]


def load_fnb58(path):
    ts, p_w = [], []
    with open(path) as f:
        for line in f:
            cols = line.split()
            if len(cols) == 9 and cols[0][0].isdigit():
                ts.append(float(cols[0]))
                p_w.append(float(cols[2]) * float(cols[3]))
    return np.array(ts), np.array(p_w)


def load_logcat(path):
    ts, i_a, p_w, temp_c = [], [], [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if BATTERY_TAG in line:
                parts = line.split("stats => ")[1].strip().split(",")
                t = int(parts[0]) / 1000.0
                i = abs(int(parts[1])) / 1e6
                v = int(parts[2]) / 1000.0
                ts.append(t)
                i_a.append(i)
                p_w.append(i * v)
                temp_c.append(int(parts[4]) / 10.0)
    ts = np.array(ts)
    return ts - ts[0], np.array(p_w), np.array(i_a), np.array(temp_c)


def plot_calibration(battery_dir, bypass_dir, out_dir):
    batt_windows = {(w["level"], w["rep"]): w for w in read_windows(battery_dir)}
    byp_windows = read_windows(bypass_dir)
    ts_fnb, p_fnb = load_fnb58(bypass_dir / "fnb58.txt")

    points = []
    for w in byp_windows:
        key = (w["level"], w["rep"])
        if key not in batt_windows:
            continue
        _, p_int, _, _ = load_logcat(battery_dir / f"logcat_{w['level']}_{w['rep']}.txt")
        _, _, i_byp, _ = load_logcat(bypass_dir / f"logcat_{w['level']}_{w['rep']}.txt")
        mask = (ts_fnb >= w["start"]) & (ts_fnb <= w["end"])
        p_ext = float(np.mean(p_fnb[mask]))
        valid = float(np.mean(i_byp)) <= BYPASS_MAX_A
        points.append((w["level"], float(np.mean(p_int)), p_ext, valid))

    valid_pts = [p for p in points if p[3]]
    x = np.array([p[1] for p in valid_pts])
    y = np.array([p[2] for p in valid_pts])
    a, b = np.polyfit(x, y, 1)
    r_val = float(np.corrcoef(x, y)[0, 1])

    levels = list(dict.fromkeys(p[0] for p in points))
    colors = {lvl: PALETTE[i % len(PALETTE)] for i, lvl in enumerate(levels)}

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    seen = set()
    for lvl, pi, pe, ok in points:
        lbl = lvl if (ok and lvl not in seen) else None
        if ok:
            seen.add(lvl)
        ax.scatter(
            pi, pe,
            color=colors[lvl],
            marker="o" if ok else "x",
            s=70,
            alpha=0.95 if ok else 0.45,
            edgecolors="black" if ok else None,
            linewidths=0.6 if ok else 1.2,
            label=lbl,
            zorder=3,
        )

    lim = max(float(np.max(x)), float(np.max(y))) * 1.15
    xs = np.linspace(0, lim, 100)
    ax.plot(xs, xs, color="#888888", ls=":", lw=1.2, label="Identity (y = x)")
    ax.plot(xs, a * xs + b, color="#111111", ls="--", lw=1.4,
            label=f"Fit: y = {a:.3f}x + {b:.3f} W (r = {r_val:.4f}, R² = {r_val**2:.4f})")

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Internal BatteryManager power [W]")
    ax.set_ylabel("External FNIRSI FNB58 power [W]")
    ax.set_title("Sensor validation: FNIRSI FNB58 vs. Android BatteryManager")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "validation_calibration.pdf"
    out_png = out_dir / "validation_calibration.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved: {out_pdf} and {out_png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("battery_dir", type=Path)
    parser.add_argument("bypass_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out or (args.bypass_dir / "plots")
    plot_calibration(args.battery_dir, args.bypass_dir, out_dir)


if __name__ == "__main__":
    main()
