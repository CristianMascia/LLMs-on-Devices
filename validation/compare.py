"""Compare internal BatteryManager power against external FNIRSI FNB58 power.

Offline analysis script (no phone or smart plug required).

Usage:
    python validation/compare.py <battery_dir> <bypass_dir> [--strict] [--csv OUT.csv]
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from config import BYPASS_MAX_A  # noqa: E402
from log_parsers import parse_battery_log  # noqa: E402


def read_windows(session_dir):
    with open(Path(session_dir) / "finestre.csv") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({
                "level": r["livello"],
                "rep": r["rip"],
                "start": float(r["inizio"]),
                "end": float(r["fine"]),
            })
    return rows


def fnb58_mean_power(path, start, end):
    watts = []
    with open(path) as f:
        for line in f:
            cols = line.split()
            if len(cols) == 9 and cols[0][0].isdigit() and start <= float(cols[0]) <= end:
                watts.append(float(cols[2]) * float(cols[3]))
    if not watts:
        raise RuntimeError(f"no FNB58 samples in {path} [{start}, {end}]")
    return statistics.mean(watts)


def internal_stats(session_dir, level, rep):
    res = parse_battery_log(str(Path(session_dir) / f"logcat_{level}_{rep}.txt"), 1, 0.0)  # token count unused here (energy_per_token ignored)
    if res["avg_voltage"] == 0:
        raise RuntimeError(f"no BatteryManager samples for {level} rep {rep}")
    return res["avg_power"], res["avg_current"], res["average_temperature"]


def compare(battery_dir, bypass_dir, strict=False, csv_out=None):
    ref = {(w["level"], w["rep"]): internal_stats(battery_dir, w["level"], w["rep"]) for w in read_windows(battery_dir)}
    rows = []
    for w in read_windows(bypass_dir):
        key = (w["level"], w["rep"])
        if key not in ref:
            raise RuntimeError(f"missing window in {battery_dir}: {key}")
        _, i_byp, t_byp = internal_stats(bypass_dir, *key)
        if strict and i_byp > BYPASS_MAX_A:
            raise RuntimeError(f"bypass exceeded in {key}: |I_batt| = {i_byp:.3f} A")
        p_ext = fnb58_mean_power(Path(bypass_dir) / "fnb58.txt", w["start"], w["end"])
        p_int, _, t_bat = ref[key]
        status = "OK" if i_byp <= BYPASS_MAX_A else "SUPPLEMENT"
        rows.append((w["level"], int(w["rep"]), p_int, p_ext, i_byp, p_ext / p_int, t_bat, t_byp, status))

    print(f"{'level':<10} {'rep':>3} {'P_int_W':>8} {'P_fnb_W':>8} {'I_byp_A':>8} {'ratio':>6} {'T_bat':>6} {'T_byp':>6} {'status'}")
    for lvl, rep, pi, pe, ib, ratio, tb, tby, st in rows:
        print(f"{lvl:<10} {rep:>3} {pi:8.3f} {pe:8.3f} {ib:8.4f} {ratio:6.3f} {tb:6.1f} {tby:6.1f} {st}")

    valid = [r for r in rows if r[8] == "OK"]
    if len(valid) >= 2:
        x = np.array([r[2] for r in valid])
        y = np.array([r[3] for r in valid])
        a, b = np.polyfit(x, y, 1)
        r_val = float(np.corrcoef(x, y)[0, 1])
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rho = float(np.corrcoef(rx, ry)[0, 1])
        print(f"\nValid bypass windows: {len(valid)}/{len(rows)}")
        print(f"P_fnb = {a:.4f} * P_int + {b:.4f} W   r = {r_val:.4f}   R^2 = {r_val**2:.4f}   Spearman = {rho:.4f}")

    if csv_out:
        Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["level", "rep", "P_internal_W", "P_fnb58_W", "I_bypass_A", "ratio", "T_battery_C", "T_bypass_C", "status"])
            w.writerows(rows)
        print(f"Saved: {csv_out}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("battery_dir", type=Path)
    parser.add_argument("bypass_dir", type=Path)
    parser.add_argument("--strict", action="store_true", help="abort if any window exceeds BYPASS_MAX_A")
    parser.add_argument("--csv", type=Path, default=None, help="optional CSV output path")
    args = parser.parse_args()
    compare(args.battery_dir, args.bypass_dir, strict=args.strict, csv_out=args.csv)


if __name__ == "__main__":
    main()
