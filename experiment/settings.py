"""Shared configuration, model registry, tasks, and backends for experiment/ and analysis/."""

import configparser
import subprocess
from os.path import dirname, realpath
from pathlib import Path

ROOT_DIR = Path(dirname(realpath(__file__)))
CONFIG_FILE = ROOT_DIR / "config.ini"

MODEL_RUN_IDS = {
    "qwen2-0_5b-instruct-q4_k_m.gguf":          "1_qwen2-0_5b_Q4_K_M",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf":        "2_qwen2.5-1.5b_Q4_K_M",
    "phi-2.Q4_K_M.gguf":                        "3_phi-2_Q4_K_M",
    "qwen2.5-3b-instruct-q4_k_m.gguf":          "4_qwen2.5-3b_Q4_K_M",
    "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf":    "5_OLMoE_Q4_K_M",
    "qwen2.5-7b-instruct-q4_k_m.gguf":          "6_qwen2.5-7b_Q4_K_M",
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf":   "7_llama_Q4_K_M",
    "gemma-2-9b-it-Q4_K_M.gguf":                "8_gemma_Q4_K_M",
    "Qwen2-0.5b-instruct-iq4_xs.gguf":          "9_qwen2-0_5b_IQ4_XS",
    "Qwen2.5-1.5B-Instruct-IQ4_XS.gguf":        "10_qwen2.5-1.5b_IQ4_XS",
    "Phi-2-iq4_xs.gguf":                        "11_phi-2_IQ4_XS",
    "Qwen2.5-3B-Instruct-IQ4_XS.gguf":          "12_qwen2.5-3b_IQ4_XS",
    "OLMoE-1B-7B-0125-Instruct-i1-IQ4_XS.gguf": "13_OLMoE_IQ4_XS",
    "Qwen2.5-7B-Instruct-IQ4_XS.gguf":          "14_qwen2.5-7b_IQ4_XS",
    "Meta-Llama-3.1-8B-Instruct-IQ4_XS.gguf":   "15_llama_IQ4_XS",
    "gemma-2-9b-it-IQ4_XS.gguf":                "16_gemma_IQ4_XS",
    "granite-4.0-h-tiny-Q4_K_M.gguf":           "17_granite_Q4_K_M",
    "LFM2-8B-A1B-Q4_K_M.gguf":                  "18_lfm2_Q4_K_M",
    "granite-4.0-h-tiny-IQ4_XS.gguf":           "19_granite_IQ4_XS",
    "LFM2-8B-A1B-IQ4_XS.gguf":                  "20_lfm2_IQ4_XS",
    "qwen2-0_5b-instruct-f16.gguf":             "21_qwen2-0_5b_F16",
    "qwen2.5-1.5b-instruct-f16.gguf":           "22_qwen2.5-1.5b_F16",
    "phi-2.f16.gguf":                           "23_phi-2_F16",
    "qwen2.5-3b-instruct-f16.gguf":             "24_qwen2.5-3b_F16",
    "OLMoE-1B-7B-0125-Instruct-F16.gguf":       "25_OLMoE_F16",
    "granite-4.0-h-tiny-F16.gguf":              "26_granite_F16",
    "qwen2.5-7b-instruct-f16.gguf":             "27_qwen2.5-7b_F16",
    "Meta-Llama-3.1-8B-Instruct-F16.gguf":      "28_llama_F16",
    "LFM2-8B-A1B-F16.gguf":                     "29_lfm2_F16",
    "gemma-2-9b-it-F16.gguf":                   "30_gemma_F16",
}

MODEL_LABELS = {
    "qwen2-0_5b-instruct-q4_k_m.gguf":          "Qwen2-0.5B-Q4_K_M",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf":        "Qwen2.5-1.5B-Q4_K_M",
    "phi-2.Q4_K_M.gguf":                        "Phi-2-2.8B-Q4_K_M",
    "qwen2.5-3b-instruct-q4_k_m.gguf":          "Qwen2.5-3B-Q4_K_M",
    "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf":    "OLMoE-6.9B-Q4_K_M",
    "qwen2.5-7b-instruct-q4_k_m.gguf":          "Qwen2.5-7.6B-Q4_K_M",
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf":   "Llama3.1-8B-Q4_K_M",
    "gemma-2-9b-it-Q4_K_M.gguf":                "Gemma2-9B-Q4_K_M",
    "Qwen2-0.5b-instruct-iq4_xs.gguf":          "Qwen2-0.5B-IQ4_XS",
    "Qwen2.5-1.5B-Instruct-IQ4_XS.gguf":        "Qwen2.5-1.5B-IQ4_XS",
    "Phi-2-iq4_xs.gguf":                        "Phi-2-2.8B-IQ4_XS",
    "Qwen2.5-3B-Instruct-IQ4_XS.gguf":          "Qwen2.5-3B-IQ4_XS",
    "OLMoE-1B-7B-0125-Instruct-i1-IQ4_XS.gguf": "OLMoE-6.9B-IQ4_XS",
    "Qwen2.5-7B-Instruct-IQ4_XS.gguf":          "Qwen2.5-7.6B-IQ4_XS",
    "Meta-Llama-3.1-8B-Instruct-IQ4_XS.gguf":   "Llama3.1-8B-IQ4_XS",
    "gemma-2-9b-it-IQ4_XS.gguf":                "Gemma2-9B-IQ4_XS",
    "granite-4.0-h-tiny-Q4_K_M.gguf":           "Granite4.0-H-Tiny-Q4_K_M",
    "LFM2-8B-A1B-Q4_K_M.gguf":                  "LFM2-8B-A1B-Q4_K_M",
    "granite-4.0-h-tiny-IQ4_XS.gguf":           "Granite4.0-H-Tiny-IQ4_XS",
    "LFM2-8B-A1B-IQ4_XS.gguf":                  "LFM2-8B-A1B-IQ4_XS",
    "qwen2-0_5b-instruct-f16.gguf":             "Qwen2-0.5B-F16",
    "qwen2.5-1.5b-instruct-f16.gguf":           "Qwen2.5-1.5B-F16",
    "phi-2.f16.gguf":                           "Phi-2-2.8B-F16",
    "qwen2.5-3b-instruct-f16.gguf":             "Qwen2.5-3B-F16",
    "OLMoE-1B-7B-0125-Instruct-F16.gguf":       "OLMoE-6.9B-F16",
    "granite-4.0-h-tiny-F16.gguf":              "Granite4.0-H-Tiny-F16",
    "qwen2.5-7b-instruct-f16.gguf":             "Qwen2.5-7.6B-F16",
    "Meta-Llama-3.1-8B-Instruct-F16.gguf":      "Llama3.1-8B-F16",
    "LFM2-8B-A1B-F16.gguf":                     "LFM2-8B-A1B-F16",
    "gemma-2-9b-it-F16.gguf":                   "Gemma2-9B-F16",
}

BACKENDS = {
    "cpu": {
        "remote_dir": "/data/local/tmp",
        "build_key": "cpu_build_dir",
        "ld_path": ".",
        "extra_flags": "",
    },
    "i8mm": {
        "remote_dir": "/data/local/tmp/i8mm",
        "build_key": "i8mm_build_dir",
        "ld_path": ".",
        "extra_flags": "",
    },
    "gpu": {
        "remote_dir": "/data/local/tmp/gpu",
        "build_key": "gpu_build_dir",
        "ld_path": ".:/system/lib64:/vendor/lib64",
        "extra_flags": "-ngl 99",
    },
}

TASKS = {
    "summarization": (
        "Summarize the following text.",
        "The World Wide Web (WWW) was invented by British scientist Tim Berners-Lee "
        "in 1989. He was working at CERN, the European Organization for Nuclear "
        "Research, near Geneva, Switzerland. Berners-Lee created the Web to meet "
        "the demand for automatic information-sharing between scientists in "
        "universities and institutes around the world.",
        "summarization_",
    ),
    "translation": (
        "Translate the following Italian text into English.",
        "Come avrà letto sui giornali o sentito alla televisione, in Sri Lanka si sono "
        "verificati numerosi assassinii ed esplosioni di ordigni. Una delle vittime più "
        "recenti è stato Kumar Ponnambalam, che qualche mese fa era venuto in visita qui "
        "al Parlamento europeo.",
        "translation_",
    ),
}

COMPANION_PACKAGE = "com.example.batterymanager_utility"
COMPANION_SERVICE = f"{COMPANION_PACKAGE}/{COMPANION_PACKAGE}.DataCollectionService"
BATTERY_FIELDS = "BATTERY_PROPERTY_CURRENT_NOW,EXTRA_VOLTAGE,BATTERY_PROPERTY_CAPACITY,EXTRA_TEMPERATURE"


def get_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown BACKEND {backend!r}, expected one of {sorted(BACKENDS)}")
    return BACKENDS[backend]


def get_task(task):
    if task not in TASKS:
        raise ValueError(f"Unknown TASK {task!r}, expected one of {sorted(TASKS)}")
    return TASKS[task]


def task_run_files(runs_dir, task, backend):
    """Per-run CSV tables for a (backend, task) pair in run-ID order."""
    get_backend(backend)
    prefix = f"{backend}_{get_task(task)[2]}"
    files = [f for f in Path(runs_dir).glob(f"{prefix}*.csv")]
    return sorted(files, key=lambda f: int(f.stem[len(prefix):].split("_")[0]))


def load_settings():
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"{CONFIG_FILE} not found. Copy experiment/config.example.ini to experiment/config.ini and edit it."
        )
    parser = configparser.ConfigParser()
    parser.read(CONFIG_FILE)
    return parser


def adb(settings, *args, **kwargs):
    cmd = [settings.get("device", "adb_path"), "-s", settings.get("device", "device_id"), *args]
    return subprocess.run(cmd, **kwargs)
