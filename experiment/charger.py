import asyncio
import subprocess
import sys
import time
from os.path import dirname, realpath

from kasa import (Credentials, Device, DeviceConfig, DeviceConnectionParameters,
                  DeviceEncryptionType, DeviceFamily)

sys.path.insert(0, dirname(realpath(__file__)))
from settings import load_settings


_s = load_settings()
HOST = _s.get("charger", "host")
USER = _s.get("charger", "username")
PASS = _s.get("charger", "password")
ADB = _s.get("device", "adb_path")
DEVICE_ID = _s.get("device", "device_id")


async def _connect():
    config = DeviceConfig(
        host=HOST, credentials=Credentials(USER, PASS), timeout=5,
        connection_type=DeviceConnectionParameters(
            device_family=DeviceFamily.SmartTapoPlug,
            encryption_type=DeviceEncryptionType.Tpap, login_version=2))
    return await Device.connect(config=config)


async def _set_plug(on):
    plug = await _connect()
    try:
        await (plug.turn_on() if on else plug.turn_off())
        await plug.update()
        return plug.is_on
    finally:
        await plug.disconnect()


def _battery():
    out = subprocess.run([ADB, "-s", DEVICE_ID, "shell", "dumpsys", "battery"],
                         capture_output=True, text=True, timeout=15).stdout
    return {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in out.splitlines())}


def phone_on_external_power():
    return any(v == "true" for k, v in _battery().items() if k.endswith("powered"))


def _set_charging(on, retries=3, verify_timeout_s=20):
    for attempt in range(1, retries + 1):
        try:
            if asyncio.run(_set_plug(on)) == on:
                break
            err = RuntimeError(f"plug reports is_on={not on}, expected {on}")
        except Exception as e:
            err = e
        time.sleep(2 * attempt)
    else:
        raise RuntimeError(f"Could not switch plug {'on' if on else 'off'}: {err}")
    deadline = time.time() + verify_timeout_s
    while time.time() < deadline:
        if phone_on_external_power() == on:
            return
        time.sleep(1)
    raise RuntimeError(f"Plug switched, but phone still reports powered={not on} "
                       f"after {verify_timeout_s:.0f}s")


def start_charge(retries=3, verify_timeout_s=20):
    _set_charging(True, retries, verify_timeout_s)


def stop_charge(retries=3, verify_timeout_s=20):
    _set_charging(False, retries, verify_timeout_s)


def charge_to_full():
    start_charge()
    while not (_battery().get("level") == "100" and _battery().get("status") == "5"):
        time.sleep(30)
    stop_charge()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "on":
        start_charge()
    elif cmd == "off":
        stop_charge()
    elif cmd == "full":
        charge_to_full()
    elif cmd != "status":
        sys.exit("usage: charger.py on|off|full|status")
    print(f"phone on external power: {phone_on_external_power()}")
