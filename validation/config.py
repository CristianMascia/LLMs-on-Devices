"""Configuration for BatteryManager vs. FNIRSI FNB58 power validation."""

FOREGROUND_APP = "com.termux"
FNB58_LOGGER = "~/fnirsi-usb-power-data-logger/fnirsi_logger.py"

LEVEL_SECONDS = 150
REPETITIONS = 3
WARMUP_SECONDS = 5
PAUSE_BETWEEN_SESSIONS_S = 600

MIN_BATTERY_PCT = 35
BYPASS_MAX_A = 0.05
BYPASS_TIMEOUT_S = 120

LOAD_BIN = "/data/local/tmp/carico"

# (name, duty_pct_0_100 or -1 for prime-core `yes`, threads)
LEVELS = [
    ("riposo", 0, 1),
    ("c1_75", 75, 1),
    ("c1_100", 100, 1),
    ("c3_100", 100, 3),
    ("c4_100", 100, 4),
    ("c6_100", 100, 6),
    ("c_prime", -1, 1),
]
