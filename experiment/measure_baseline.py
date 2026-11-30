"""Measure idle battery current subtracted from every run.

Usage:
    python experiment/measure_baseline.py --minutes 120 [--charge] [--save baseline.txt]
"""

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from power import battery_state, charge_to_full, phone_on_external_power
from settings import BATTERY_FIELDS, COMPANION_SERVICE, adb, load_settings

TAG = "BatteryMgr:DataCollectionService: stats =>"


def check_ready(settings, min_level=95):
    adb(settings, "shell", "input", "keyevent", "KEYCODE_WAKEUP")
    time.sleep(2)
    power = adb(settings, "shell", "dumpsys", "power", capture_output=True, text=True).stdout
    level = int(battery_state(settings)["level"])
    problems = []
    if phone_on_external_power(settings):
        problems.append("phone is still on external power")
    if level < min_level:
        problems.append(f"battery is {level}% (expected >= {min_level}%)")
    if "mWakefulness=Awake" not in power:
        problems.append("screen is not awake")
    if problems:
        sys.exit("Not measuring: " + "; ".join(problems))
    return level


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=120, help="recording length in minutes (paper: 120)")
    parser.add_argument("--sample-rate", type=int, default=1000, help="sampling interval in ms")
    parser.add_argument("--charge", action="store_true", help="charge to 100% before measuring (smart plug or manual, see use_charger)")
    parser.add_argument("--pause-minutes", type=float, default=3, help="settle time after charging")
    parser.add_argument("--save", type=Path, default=None, help="optional path to save raw samples")
    args = parser.parse_args()
    settings = load_settings()

    if args.charge:
        print(f"[{datetime.now():%H:%M:%S}] Charging to 100%...", flush=True)
        charge_to_full(settings)
        print(f"[{datetime.now():%H:%M:%S}] Unplugged. Waiting {args.pause_minutes:g} min...", flush=True)
        time.sleep(args.pause_minutes * 60)
        level = check_ready(settings)
        print(f"[{datetime.now():%H:%M:%S}] Ready at {level}%.", flush=True)

    adb(settings, "logcat", "-G", "16M")
    adb(settings, "shell", "logcat", "-c")
    adb(settings, "shell", "settings", "put", "system", "screen_off_timeout", "2147483647")
    adb(settings, "shell", "am", "start-foreground-service", "-n", COMPANION_SERVICE,
        "--ei", "sampleRate", str(args.sample_rate), "--es", "dataFields", BATTERY_FIELDS, "--ez", "toCSV", "False")

    print(f"Recording idle current for {args.minutes:g} min...", flush=True)
    try:
        time.sleep(args.minutes * 60)
    finally:
        adb(settings, "shell", "am", "stopservice", COMPANION_SERVICE)
        adb(settings, "shell", "settings", "put", "system", "screen_off_timeout", "120000")

    dump = adb(settings, "shell", "logcat", "-d", capture_output=True, text=True, errors="ignore").stdout
    lines = [line for line in dump.splitlines() if TAG in line]
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("\n".join(lines) + "\n")

    amps, watts = [], []
    for line in lines:
        parts = line.split("stats => ")[1].strip().split(",")
        current_a, voltage_v = abs(int(parts[1])) / 1e6, int(parts[2]) / 1000
        amps.append(current_a)
        watts.append(current_a * voltage_v)

    if not amps:
        sys.exit("No samples found. Run experiment/prepare_device.py and try again.")
    print(f"samples={len(amps)}  mean current={statistics.mean(amps):.4f} A  mean power={statistics.mean(watts):.4f} W")
    print(f"Set in experiment/config.ini:  baseline_current_a = {statistics.mean(amps):.4f}")


if __name__ == "__main__":
    main()
