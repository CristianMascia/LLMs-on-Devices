"""Phone charging control: Tapo smart plug (use_charger = true) or manual cable handling (use_charger = false)."""

import time

from settings import adb, load_settings


def use_charger(settings=None):
    return (settings or load_settings()).getboolean("run", "use_charger")


def battery_state(settings):
    out = adb(settings, "shell", "dumpsys", "battery", capture_output=True, text=True, timeout=15, check=True).stdout
    return {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in out.splitlines())}


def phone_on_external_power(settings):
    return any(v == "true" for k, v in battery_state(settings).items() if k.endswith("powered"))


def set_charging(settings, on):
    if use_charger(settings):
        import charger

        (charger.start_charge if on else charger.stop_charge)()
        return
    input(f"Manual charging: {'connect' if on else 'disconnect'} the power cable, then press Enter...")
    deadline = time.time() + 20
    while time.time() < deadline:
        if phone_on_external_power(settings) == on:
            return
        time.sleep(1)
    raise RuntimeError(f"Phone still reports powered={not on} 20 s after the manual step")


def charge_to_full(settings):
    if use_charger(settings):
        import charger

        charger.charge_to_full()
        return
    set_charging(settings, True)
    while not (battery_state(settings).get("level") == "100" and battery_state(settings).get("status") == "5"):
        time.sleep(30)
    set_charging(settings, False)
