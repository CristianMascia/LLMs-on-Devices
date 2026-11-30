"""Run paired battery and USB-bypass validation sessions.

Usage:
    python validation/run_session.py battery|bypass|all
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from config import (
    FNB58_LOGGER,
    LEVEL_SECONDS,
    LEVELS,
    MIN_BATTERY_PCT,
    PAUSE_BETWEEN_SESSIONS_S,
    REPETITIONS,
)
from device import (
    SETTINGS,
    battery_pct,
    battery_temp_c,
    check_load_binary,
    launch_foreground_app,
    prepare_screen,
    run_level,
    sh,
    start_logger_service,
    stop_logger_service,
    wait_for_bypass,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from power import phone_on_external_power, set_charging  # noqa: E402
from settings import adb  # noqa: E402

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "data" / "validation"


def start_fnb58(out_path, retries=3):
    for attempt in range(1, retries + 1):
        fh = open(out_path, "a")
        proc = subprocess.Popen([sys.executable, "-u", os.path.expanduser(FNB58_LOGGER)], stdout=fh)
        deadline = time.time() + 8
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            if os.path.exists(out_path) and os.path.getsize(out_path) > 300:
                with open(out_path) as chk:
                    n = sum(1 for l in chk if len(l.split()) == 9 and l.split()[0][0].isdigit())
                if n >= 10:
                    print(f"FNB58 logger active ({n} initial samples)", flush=True)
                    return proc, fh
            time.sleep(0.5)
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)
        fh.close()
        print(f"FNB58 attempt {attempt}/{retries} failed, retrying...", flush=True)
        time.sleep(2)
    raise RuntimeError("FNB58 logger produced no samples after retries")


def run_session(mode):
    check_load_binary()
    if battery_pct() < MIN_BATTERY_PCT:
        raise RuntimeError(f"battery below {MIN_BATTERY_PCT}% ({battery_pct()}%)")

    out_dir = RESULTS_ROOT / f"{time.strftime('%Y%m%d_%H%M%S')}_carico_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_screen()
    launch_foreground_app()

    if mode == "bypass":
        sh("settings", "put", "system", "adaptive_fast_charging", "0")
        sh("settings", "put", "system", "super_fast_charging", "0")
        if not phone_on_external_power(SETTINGS):
            set_charging(SETTINGS, True)
        wait_for_bypass()
    else:
        set_charging(SETTINGS, False)

    logger, fnb_fh, started = None, None, False
    windows = []
    try:
        fnb_path = out_dir / "fnb58.txt"
        if mode == "bypass":
            logger, fnb_fh = start_fnb58(fnb_path)
        start_logger_service()
        started = True

        for rep in range(REPETITIONS):
            for name, pct, threads in LEVELS:
                if logger and logger.poll() is not None:
                    fnb_fh.close()
                    logger, fnb_fh = start_fnb58(fnb_path)
                t0, t1 = run_level(pct, threads, LEVEL_SECONDS)
                with open(out_dir / f"logcat_{name}_{rep}.txt", "w") as f:
                    adb(SETTINGS, "shell", "logcat", "-d", stdout=f, check=True)
                windows.append((name, rep, t0, t1))
                print(f"[{mode}] {name} rep {rep} done (T={battery_temp_c():.1f} C, batt={battery_pct()}%)", flush=True)
                time.sleep(5)
    finally:
        adb(SETTINGS, "shell", "pkill", "-x", "carico", capture_output=True)
        adb(SETTINGS, "shell", "pkill", "-x", "yes", capture_output=True)
        if started:
            stop_logger_service()
        if logger:
            logger.terminate()
            logger.wait(timeout=5)
        if fnb_fh:
            fnb_fh.close()
        if windows:
            with open(out_dir / "finestre.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["livello", "rip", "inizio", "fine"])
                w.writerows(windows)
    return out_dir


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("battery", "bypass", "all"):
        sys.exit("usage: python validation/run_session.py battery|bypass|all")
    mode = sys.argv[1]
    if mode == "all":
        batt_dir = run_session("battery")
        print(f"Cooling down {PAUSE_BETWEEN_SESSIONS_S} s before bypass session...", flush=True)
        time.sleep(PAUSE_BETWEEN_SESSIONS_S)
        byp_dir = run_session("bypass")
        subprocess.run([sys.executable, str(Path(__file__).with_name("compare.py")), str(batt_dir), str(byp_dir)])
        subprocess.run([sys.executable, str(Path(__file__).with_name("plot.py")), str(batt_dir), str(byp_dir)])
    else:
        run_session(mode)


if __name__ == "__main__":
    main()
