"""Unified Experiment-Runner configuration for CPU, i8mm, and OpenCL GPU backends.

Usage:
    BACKEND=cpu TASK=summarization MODEL=qwen2-0_5b-instruct-q4_k_m.gguf \\
        python ../experiment-runner/experiment-runner/ experiment/RunnerConfig.py
"""

import glob
import os
import re
import subprocess
import sys
import time
from os.path import dirname, realpath

from ConfigValidator.Config.Models.FactorModel import FactorModel
from ConfigValidator.Config.Models.OperationType import OperationType
from ConfigValidator.Config.Models.RunnerContext import RunnerContext
from ConfigValidator.Config.Models.RunTableModel import RunTableModel
from EventManager.EventSubscriptionController import EventSubscriptionController
from EventManager.Models.RunnerEvents import RunnerEvents
from ProgressManager.Output.OutputProcedure import OutputProcedure as output

sys.path.insert(0, dirname(realpath(__file__)))
from power import charge_to_full  # noqa: E402
from log_parsers import parse_run  # noqa: E402
from settings import (  # noqa: E402
    BACKENDS,
    BATTERY_FIELDS,
    COMPANION_PACKAGE,
    COMPANION_SERVICE,
    MODEL_RUN_IDS,
    ROOT_DIR,
    get_backend,
    get_task,
    load_settings,
)

SETTINGS = load_settings()
BACKEND = os.environ["BACKEND"]
BACKEND_CFG = get_backend(BACKEND)
MODEL = os.environ["MODEL"]
TASK_INSTRUCTION, TASK_TEXT, TASK_PREFIX = get_task(os.environ["TASK"])
DEBUG = os.environ.get("DEBUG", "0") == "1"

TEMPLATES = {
    "gemma": (
        "<start_of_turn>user\n{i}\nText: {t}<end_of_turn>\n<start_of_turn>model\n",
        [107],
    ),
    "phi-2": ("{i}\n{t}\nOutput:", [50256]),
    "llama-3": (
        "<|start_header_id|>user<|end_header_id|>\n\n{i}\nText: {t}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        [128009],
    ),
    "olmoe": ("<|endoftext|><|user|>\n{i}\nText: {t}\n<|assistant|>\n", [50279]),
    "qwen": (
        "<|im_start|>user\n{i}\nText: {t}\n<|im_end|>\n<|im_start|>assistant\n",
        [151643, 151645],
    ),
    "granite": (
        "<|start_of_role|>user<|end_of_role|>{i}\nText: {t}<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>",
        [100257],
    ),
    "lfm2-8b-a1b": (
        "<|im_start|>user\n{i}\nText: {t}<|im_end|>\n<|im_start|>assistant\n",
        [7],
    ),
}


def format_prompt(model, instruction, text):
    key = next((k for k in TEMPLATES if k in model.lower()), None)
    if key is None:
        raise ValueError(f"No chat template defined for {model}")
    template, stop_tokens = TEMPLATES[key]
    return template.format(i=instruction, t=text), stop_tokens


class RunnerConfig:
    ROOT_DIR = ROOT_DIR
    name = f"{BACKEND}_{TASK_PREFIX}{MODEL_RUN_IDS[MODEL]}"
    results_output_path = ROOT_DIR / "results"
    operation_type = OperationType.AUTO
    time_between_runs_in_ms = SETTINGS.getint("run", "cooldown_seconds") * 1000

    ADB_PATH = SETTINGS.get("device", "adb_path")
    DEVICE_ID = SETTINGS.get("device", "device_id")
    REMOTE_DIR = BACKEND_CFG["remote_dir"]
    LD_PATH = BACKEND_CFG["ld_path"]
    EXTRA_FLAGS = BACKEND_CFG["extra_flags"]
    BINARY_NAME = "llama-cli"

    LOCAL_LLAMA_BUILD = os.path.expanduser(
        os.environ["BUILD_DIR"] if "BUILD_DIR" in os.environ else SETTINGS.get("paths", BACKEND_CFG["build_key"])
    )
    LOCAL_MODEL_PATH = os.path.expanduser(SETTINGS.get("paths", "model_dir"))
    REPETITIONS = int(os.environ["REPS"] if "REPS" in os.environ else SETTINGS.getint("run", "repetitions"))
    BASELINE_CURRENT_A = SETTINGS.getfloat("run", "baseline_current_a")

    def __init__(self):
        EventSubscriptionController.subscribe_to_multiple_events([
            (RunnerEvents.BEFORE_EXPERIMENT, self.before_experiment),
            (RunnerEvents.START_RUN, self.start_run),
            (RunnerEvents.START_MEASUREMENT, self.start_measurement),
            (RunnerEvents.INTERACT, self.interact),
            (RunnerEvents.STOP_MEASUREMENT, self.stop_measurement),
            (RunnerEvents.POPULATE_RUN_DATA, self.populate_run_data),
            (RunnerEvents.AFTER_EXPERIMENT, self.after_experiment),
        ])
        self.run_table_model = None
        os.makedirs(self.results_output_path, exist_ok=True)

    def _adb(self, args, **kwargs):
        return subprocess.run(f"{self.ADB_PATH} -s {self.DEVICE_ID} {args}", shell=True, **kwargs)

    def create_run_table_model(self) -> RunTableModel:
        self.run_table_model = RunTableModel(
            factors=[FactorModel("model_file", [MODEL])],
            repetitions=self.REPETITIONS,
            data_columns=[
                "model_response",
                "input_token_count", "output_token_count", "total_token_count",
                "prompt_prefill_speed", "generation_decoder_speed",
                "prefill_latency", "generation_latency", "inference_latency", "time_to_first_token",
                "avg_current", "avg_voltage", "avg_power", "total_energy_consumption", "energy_per_token",
                "battery_capacity", "min_battery_capacity", "max_battery_capacity",
                "min_temperature", "max_temperature", "average_temperature",
                "peak_memory", "model_weight", "KV_cache", "context_RAM", "compute_RAM",
            ],
        )
        return self.run_table_model

    def before_experiment(self) -> None:
        output.console_log(f"--> [SETUP] {BACKEND} | {MODEL}")
        self._adb("shell logcat -c")
        self._adb("shell settings put system screen_off_timeout 2147483647")
        self._adb(f"shell mkdir -p {self.REMOTE_DIR}", check=True)

        # Reuse the model if already present in another backend folder, then clean stale GGUFs
        for other in (cfg["remote_dir"] for b, cfg in BACKENDS.items() if b != BACKEND):
            self._adb(f"shell '[ ! -f {other}/{MODEL} ] || mv {other}/{MODEL} {self.REMOTE_DIR}/'", check=True)
        self._adb(f"shell 'find {self.REMOTE_DIR} -maxdepth 1 -name \"*.gguf\" ! -name {MODEL} -delete'", check=True)

        local_model = os.path.join(self.LOCAL_MODEL_PATH, MODEL)
        if os.path.isfile(local_model):
            remote_model = f"{self.REMOTE_DIR}/{MODEL}"
            self._adb(
                f"shell '[ ! -f {remote_model} ] || [ $(stat -c %s {remote_model}) = {os.path.getsize(local_model)} ] || rm {remote_model}'",
                check=True,
            )

        files_to_sync = []
        if not os.path.exists(self.LOCAL_LLAMA_BUILD):
            raise FileNotFoundError(f"build path not found: {self.LOCAL_LLAMA_BUILD}")
        files_to_sync.extend(glob.glob(os.path.join(self.LOCAL_LLAMA_BUILD, "lib*.so")))
        files_to_sync.append(os.path.join(self.LOCAL_LLAMA_BUILD, self.BINARY_NAME))
        files_to_sync.append(local_model)

        for local_path in files_to_sync:
            filename = os.path.basename(local_path)
            remote_path = f"{self.REMOTE_DIR}/{filename}"
            if self._adb(f'shell [ -f "{remote_path}" ]', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
                output.console_log(f"    [PUSH] {filename}")
                self._adb(f'push "{local_path}" {self.REMOTE_DIR}/', check=True)

        if self._adb(f"shell [ -f {self.REMOTE_DIR}/{MODEL} ]").returncode != 0:
            raise RuntimeError(f"{MODEL} not on device")

        self._adb(f"push {self.ROOT_DIR / 'passthrough.jinja'} {self.REMOTE_DIR}/", check=True)
        self._adb(f"shell chmod +x {self.REMOTE_DIR}/{self.BINARY_NAME}")
        self._adb(f"shell pm grant {COMPANION_PACKAGE} android.permission.POST_NOTIFICATIONS")
        self._adb(f"shell dumpsys deviceidle whitelist +{COMPANION_PACKAGE}")

        output.console_log("--> [CHARGE] Charging to 100%...")
        charge_to_full(SETTINGS)
        self.wake_screen()

        # Warm-up inference followed by cool-down
        warmup_cmd = (
            f"cd {self.REMOTE_DIR} && LD_LIBRARY_PATH={self.LD_PATH} ./llama-cli "
            f"-m {MODEL} -p 'Instruct: {TASK_INSTRUCTION}\nText: {TASK_TEXT}\nOutput:' "
            f"-st -v -n 100 --ignore-eos -c 512 -t 8 --temp 0 {self.EXTRA_FLAGS} > /dev/null 2>&1"
        )
        self._adb(f'shell "{warmup_cmd}"')
        output.console_log(f"--> [WARMUP] Done, cooling down {self.time_between_runs_in_ms // 1000} s...")
        time.sleep(self.time_between_runs_in_ms / 1000)

    def screen_is_awake(self) -> bool:
        out = self._adb("shell dumpsys power", capture_output=True, text=True, check=True).stdout
        states = re.findall(r"mWakefulness=(\w+)", out)
        if not states:
            raise RuntimeError("mWakefulness not found in dumpsys power")
        return states[0] == "Awake"

    def wake_screen(self) -> None:
        self._adb("shell input keyevent KEYCODE_WAKEUP", check=True)
        time.sleep(1)
        if not self.screen_is_awake():
            raise RuntimeError("Screen is not awake after KEYCODE_WAKEUP")

    def start_run(self, context: RunnerContext) -> None:
        self.wake_screen()
        self._adb("shell logcat -c")

    def start_measurement(self, context: RunnerContext) -> None:
        self._adb(
            f'shell am start-foreground-service -n "{COMPANION_SERVICE}" '
            f'--ei sampleRate 100 --es "dataFields" "{BATTERY_FIELDS}" --ez toCSV False'
        )
        time.sleep(2)

    def interact(self, context: RunnerContext) -> None:
        model = context.execute_run["model_file"]
        remote_log = "/data/local/tmp/llama_output.txt"
        self._adb(f"shell rm -f {remote_log}")

        final_prompt, stop_tokens = format_prompt(model, TASK_INSTRUCTION, TASK_TEXT)
        bias_args = " ".join(f"--logit-bias {tok}-inf" for tok in stop_tokens)
        debug_flags = "--verbose-prompt --log-prompts-dir prompts " if DEBUG else ""
        if DEBUG:
            self._adb(f"shell rm -rf {self.REMOTE_DIR}/prompts", check=True)
            (context.run_dir / "prompt.txt").write_text(final_prompt)

        cmd = (
            f"cd {self.REMOTE_DIR} && LD_LIBRARY_PATH={self.LD_PATH} ./llama-cli "
            f"-m {model} -p '{final_prompt}' -st -v {debug_flags}"
            f"--chat-template-file passthrough.jinja -n 100 --ignore-eos {bias_args} "
            f"-c 512 -t 8 --temp 0 {self.EXTRA_FLAGS} > {remote_log} 2>&1"
        )
        self.dump_battery(context, "before")
        self._adb(f'shell "{cmd}"')
        self.dump_battery(context, "after")

        self._adb(f'pull {remote_log} "{context.run_dir / "llama_output.txt"}"')
        if DEBUG:
            self._adb(f'pull {self.REMOTE_DIR}/prompts "{context.run_dir}"', check=True)

    def dump_battery(self, context: RunnerContext, phase: str) -> None:
        run_dir = context.run_dir
        path = run_dir / f"{run_dir.parent.name}__{run_dir.name}__battery_{phase}.txt"
        with open(path, "w") as f:
            self._adb("shell dumpsys battery", stdout=f, check=True)

    def stop_measurement(self, context: RunnerContext) -> None:
        self._adb(f"shell am stopservice {COMPANION_SERVICE}")
        if not self.screen_is_awake():
            raise RuntimeError(f"Run {context.run_dir.name}: screen was off at end of run")
        with open(context.run_dir / "run_logcat.txt", "w") as f:
            self._adb("shell logcat -d", stdout=f)

    def populate_run_data(self, context: RunnerContext):
        data = parse_run(context.run_dir, self.BASELINE_CURRENT_A, log=output.console_log)
        if not data["output_token_count"]:
            raise RuntimeError(f"Run {context.run_dir.name}: no tokens generated, see llama_output.txt")
        return data

    def after_experiment(self):
        self._adb("shell logcat -c")
        self._adb(f"shell am force-stop {COMPANION_PACKAGE}")
