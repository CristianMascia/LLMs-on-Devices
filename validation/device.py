"""ADB device helpers for validation sessions."""

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from power import battery_state  # noqa: E402
from config import BYPASS_MAX_A, BYPASS_TIMEOUT_S, FOREGROUND_APP, LOAD_BIN, WARMUP_SECONDS  # noqa: E402
from settings import BATTERY_FIELDS, COMPANION_PACKAGE, COMPANION_SERVICE, adb, load_settings  # noqa: E402

SETTINGS = load_settings()


def sh(*args):
    return adb(SETTINGS, "shell", *args, capture_output=True, text=True, check=True).stdout


def adb_popen(cmd):
    adb_bin = SETTINGS.get("device", "adb_path")
    device_id = SETTINGS.get("device", "device_id")
    return subprocess.Popen([adb_bin, "-s", device_id, "shell", cmd])


def battery_pct():
    return int(battery_state(SETTINGS)["level"])


def battery_temp_c():
    return int(battery_state(SETTINGS)["temperature"]) / 10.0


def battery_current_a():
    return abs(int(sh("cat", "/sys/class/power_supply/battery/current_now"))) / 1e6


def prepare_screen():
    sh("settings", "put", "system", "screen_off_timeout", "2147483647")
    sh("input", "keyevent", "KEYCODE_WAKEUP")
    time.sleep(1)
    if "mWakefulness=Awake" not in sh("dumpsys", "power"):
        raise RuntimeError("screen failed to wake")


def launch_foreground_app():
    sh("monkey", "-p", FOREGROUND_APP, "-c", "android.intent.category.LAUNCHER", "1")
    time.sleep(3)
    top = [r for r in sh("dumpsys", "activity", "activities").splitlines() if "topResumedActivity" in r]
    if not top or FOREGROUND_APP not in top[0]:
        raise RuntimeError(f"{FOREGROUND_APP} is not in foreground")


def start_logger_service():
    adb(SETTINGS, "logcat", "-G", "16M", check=True)
    sh("logcat", "-c")
    sh("am", "start-foreground-service", "-n", COMPANION_SERVICE, "--ei", "sampleRate", "100",
       "--es", "dataFields", BATTERY_FIELDS, "--ez", "toCSV", "False")
    time.sleep(2)


def stop_logger_service():
    adb(SETTINGS, "shell", "am", "stopservice", COMPANION_SERVICE, capture_output=True)
    adb(SETTINGS, "shell", "am", "force-stop", COMPANION_PACKAGE, capture_output=True)


def wait_for_bypass():
    samples = []
    deadline = time.time() + BYPASS_TIMEOUT_S
    while True:
        cur = battery_current_a()
        samples.append(cur)
        if len(samples) > 5:
            samples.pop(0)
        if len(samples) == 5 and (sum(samples) / 5) < max(BYPASS_MAX_A, 0.08) and max(samples) < 0.25:
            return
        if time.time() > deadline:
            raise RuntimeError(f"bypass not active after {BYPASS_TIMEOUT_S}s (last samples: {[round(x, 3) for x in samples]})")
        time.sleep(2)


def check_load_binary():
    if adb(SETTINGS, "shell", f"[ -x {LOAD_BIN} ]").returncode != 0:
        raise RuntimeError(f"{LOAD_BIN} missing on phone")


def run_level(pct, threads, seconds, warmup_s=WARMUP_SECONDS):
    if pct == 0:
        time.sleep(warmup_s)
        sh("logcat", "-c")
        t0 = time.time()
        time.sleep(seconds)
        return t0, time.time()

    cmd = "yes > /dev/null" if pct < 0 else f"{LOAD_BIN} {pct} {seconds + warmup_s} {threads}"
    proc = adb_popen(cmd)
    try:
        time.sleep(warmup_s)
        sh("logcat", "-c")
        t0 = time.time()
        if pct < 0:
            time.sleep(seconds)
        else:
            proc.wait()
        t1 = time.time()
    finally:
        adb(SETTINGS, "shell", "pkill", "-x", "yes" if pct < 0 else "carico", capture_output=True)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return t0, t1
