"""Check that the phone, charging control, and storage are ready before a measurement session.

Usage:
    python experiment/preflight_check.py [--backend cpu]
"""

import argparse
import sys
from pathlib import Path

from power import phone_on_external_power, set_charging, use_charger
from settings import MODEL_RUN_IDS, adb, get_backend, load_settings

MIN_BATTERY_PCT = 20
MAX_BATTERY_TEMP_C = 40


def run_adb(settings, *args):
    res = adb(settings, *args, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout


def check_adb(settings):
    state = run_adb(settings, "get-state").strip()
    if state != "device":
        raise RuntimeError(f"adb state is '{state}', expected 'device'")
    return f"{settings.get('device', 'device_id')} reachable"


def check_battery(settings):
    out = run_adb(settings, "shell", "dumpsys", "battery")
    vals = {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in out.splitlines())}
    level, temp_c, status = int(vals["level"]), int(vals["temperature"]) / 10, vals["status"]
    if level < MIN_BATTERY_PCT:
        raise RuntimeError(f"level {level}% < {MIN_BATTERY_PCT}%")
    if temp_c > MAX_BATTERY_TEMP_C:
        raise RuntimeError(f"temperature {temp_c:.1f} C > {MAX_BATTERY_TEMP_C} C")
    return f"level {level}%, temp {temp_c:.1f} C, status {status}"


def check_charger(settings):
    initial = phone_on_external_power(settings)
    try:
        set_charging(settings, False)
        set_charging(settings, True)
    finally:
        set_charging(settings, initial)
    return f"charging toggled ok (restored {'on' if initial else 'off'})"


def check_storage(settings, backend):
    remote_dir = get_backend(backend)["remote_dir"]
    model_dir = Path(settings.get("paths", "model_dir")).expanduser()
    present = {m: (model_dir / m).stat().st_size for m in MODEL_RUN_IDS if (model_dir / m).is_file()}
    if not present:
        raise RuntimeError(f"no registered .gguf files found in {model_dir}")
    run_adb(settings, "shell", "mkdir", "-p", remote_dir)
    free_kb = int(run_adb(settings, "shell", "df", "-k", remote_dir).strip().splitlines()[-1].split()[3])
    available = free_kb * 1024
    largest = max(present, key=present.get)
    summary = f"{available / 2**30:.1f} GiB free in {remote_dir}, largest local model {largest} ({present[largest] / 2**30:.1f} GiB)"
    if present[largest] > available:
        raise RuntimeError(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "i8mm", "gpu"])
    args = parser.parse_args()
    settings = load_settings()

    checks = [
        ("adb", lambda: check_adb(settings)),
        ("battery", lambda: check_battery(settings)),
        ("storage", lambda: check_storage(settings, args.backend)),
    ]
    if use_charger(settings):
        checks.insert(2, ("charger", lambda: check_charger(settings)))
    failed = []
    for name, fn in checks:
        try:
            print(f"  [ok] {name}: {fn()}")
        except Exception as e:
            print(f"  [FAILED] {name}: {e}")
            failed.append(name)
            if name == "adb":
                break
    if failed:
        sys.exit(f"\nFailed: {', '.join(failed)}")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
