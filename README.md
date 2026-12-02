<p align="center">
  <img src="docs/assets/app_icon.png" alt="LLMs on Devices" width="180">
</p>

<h1 align="center">Sustainability Is Not Linear</h1>

<p align="center">
  <b>Quantifying Performance, Energy, and Privacy Trade-offs in On-Device Intelligence</b><br>
  Replication package: measurement pipeline, sensor validation, data, and analysis
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Android%2016-green.svg" alt="Android 16">
  <img src="https://img.shields.io/badge/root-not%20required-lightgrey.svg" alt="No root required">
</p>


This repository is the replication package of the paper. It contains the measurement pipeline that runs LLMs with `llama.cpp` on an **unrooted Samsung Galaxy S25+** and records latency, energy, and memory; the hardware validation of the energy sensor; all raw logs and per-run tables; the quality evaluation (BERTScore, G-Eval); and the scripts that regenerate every table and figure of the paper. The analysis can be re-run from the published data on any computer; repeating the experiments requires the phone and the equipment listed in [Requirements](#requirements).

**Contents:**
[Study at a glance](#study-at-a-glance) ·
[Repository organization](#repository-organization) ·
[Requirements](#requirements) ·
[Installation](#installation) ·
[Repeating the experiments](#repeating-the-experiments) ·
[Running the analysis](#running-the-analysis) ·
[Metric definitions](#metric-definitions) ·
[Known limitations](#known-limitations-and-caveats) ·
[Citation](#citation)

---

## Study at a glance

| Dimension | Coverage |
|---|---|
| **Device** | Samsung Galaxy S25+ (SM-S936B), Snapdragon 8 Elite, Adreno 830 GPU, 12 GB RAM, Android 16, unrooted |
| **Models (10)** | 7 dense (`Qwen2-0.5B`, `Qwen2.5-1.5B`, `Phi-2`, `Qwen2.5-3B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-2-9B`) and 3 Mixture-of-Experts (`OLMoE-1B-7B`, `Granite-4.0-H-Tiny`, `LFM2-8B-A1B`) |
| **Quantizations** | `Q4_K_M` and `IQ4_XS` for all 10 models (20 GGUF files); unquantized `F16` only for the 4 models ≤ 3B that fit in 12 GB RAM (`data/screening/f16_feasibility.tsv`) |
| **Tasks (2)** | English summarization (one paragraph on the invention of the Web) and Italian→English translation (two sentences, Europarl `en-it`, train rows 8–9); see `experiment/settings.py` |
| **Decoding** | `llama-cli`, 8 threads, context 512, greedy (`--temp 0`), exactly 100 generated tokens (`-n 100 --ignore-eos`, EOS tokens masked with `--logit-bias`), pass-through chat template |
| **Backends (3)** | `cpu` (baseline CPU build), `i8mm` (CPU build compiled for Armv8.6-A with `i8mm` and `dotprod`), `gpu` (Adreno OpenCL, `-ngl 99`; `Q4_K_M` and `F16`) |
| **Scale** | 116 configurations × 30 repetitions = **3,480 runs** (`cpu` 48, `i8mm` 40, `gpu` 28), 200 s cool-down between runs |
| **Energy** | Android `BatteryManager` sampled every 100 ms by a foreground companion app; idle baseline `0.0972 A` subtracted; trapezoidal integration |
| **Sensor validation** | `BatteryManager` vs. an external FNIRSI FNB58 USB power meter (USB-PD bypass): `P_fnb = 1.0468·P_int + 0.0248 W`, Pearson r = 0.9994, Spearman ρ = 0.9941 (16 valid windows) |
| **Quality** | BERTScore F1 (`roberta-large`) and G-Eval (Liu et al., EMNLP 2023; `gpt-4.1`, independent 1–5 scoring from token log-probabilities, rescaled to [0, 1]) |
| **Statistics** | Shapiro–Wilk, paired Wilcoxon signed-rank with rank-biserial r, Friedman omnibus with Holm–Bonferroni pairwise Wilcoxon, cross-backend output similarity |

### Configuration matrix (`data/runs/`, 116 CSVs, 3,480 runs)

| Backend | Summarization | Translation | Total |
|---|---:|---:|---:|
| `cpu` | 20 (4-bit) + 4 (`F16`) | 20 (4-bit) + 4 (`F16`) | 48 |
| `i8mm` | 20 (4-bit) | 20 (4-bit) | 40 |
| `gpu` | 10 (`Q4_K_M`) + 4 (`F16`) | 10 (`Q4_K_M`) + 4 (`F16`) | 28 |
| **Total** | **58** | **58** | **116** |


## Repository organization

```text
├── experiment/
│   ├── RunnerConfig.py          Experiment-Runner config (cpu / i8mm / gpu; 4-bit and F16): prompts, llama-cli command, round logic
│   ├── run_all.sh               Sequential sweep launcher (BACKEND, TASK, QUANT)
│   ├── settings.py              Model registry (30 file names → run IDs and labels), tasks, backends, ADB helper, config loader
│   ├── log_parsers.py           llama-cli and BatteryManager log parsers (baseline subtraction, trapezoidal energy)
│   ├── power.py                 Charging control: manual prompts or optional smart plug
│   ├── charger.py               Optional TP-Link Tapo smart-plug control (use_charger = true)
│   ├── measure_baseline.py      Idle current measurement
│   ├── prepare_device.py        Companion APK install, permissions, brightness
│   ├── preflight_check.py       ADB, battery, storage, charging pre-flight
│   ├── sanity_check.py          32-token log-format check
│   ├── probe_f16.py             F16 feasibility probe (CPU and GPU)
│   ├── config.example.ini       Configuration template
│   ├── passthrough.jinja        Pass-through chat template for llama-cli
│   ├── companion_app/           BatteryManager foreground logger (APK)
│   └── quantization/            IQ4_XS importance-matrix quantization notebook (Phi-2)
├── validation/                  Sensor validation against the FNIRSI FNB58 (load.c, run_session.py, compare.py, plot*.py)
├── analysis/
│   ├── reparse_raw_logs.py      Re-derives and verifies all 3,480 runs from data/raw/
│   ├── aggregate.py, stat_tests.py
│   ├── quality/                 bertscore.py, llm_judge.py (G-Eval)
│   └── figures/                 Scripts that regenerate every paper figure and table
├── data/
│   ├── baseline/                120-min idle recording and summary (0.0972 A, 7,172 samples)
│   ├── screening/               gpu_screening.tsv (20 4-bit models), f16_feasibility.tsv (10 F16 models)
│   ├── runs/                    116 per-configuration run tables (30 rows each)
│   ├── raw/                     6 archives <backend>_<task>.zip with llama_output.txt and run_logcat.txt of every run
│   ├── quality/                 Cleaned responses, cleaning audit, BERTScore, G-Eval scores and Batch API files
│   ├── aggregated/              6 per-(backend, task) summaries
│   └── validation/              Paired battery/bypass sessions, validation_summary.csv, plots/
├── requirements.txt, CITATION.cff, LICENSE
```

### Data dictionary

- `data/runs/<backend>_<task>_<id>_<model>_<quant>.csv` – 30 rows (one per repetition) with `__run_id`, `__done`, `model_file`, `model_response` (raw), and the columns defined in [Metric definitions](#metric-definitions).
- `data/aggregated/<backend>_<task>_final_results.csv` – one row per configuration: medians, IQRs, BERTScore, and G-Eval.
- `data/quality/*_evaluated_responses.csv` – cleaned response per configuration; `response_cleaning_audit.csv` – raw and cleaned text side by side.
- `data/validation/validation_summary.csv` – one row per load window: internal power, FNB58 power, residual battery current in bypass, ratio, temperatures, `OK` (valid) or `SUPPLEMENT`.


---

## Requirements

**Hardware**

| Item | Used in the study | Notes |
|---|---|---|
| Phone | Samsung Galaxy S25+ (SM-S936B), Snapdragon 8 Elite, 12 GB RAM, Android 16, **not rooted** | 12 GB RAM is needed for the 7–9B models; any other phone is a different device and gives different absolute numbers |
| Host computer | Linux x86-64 (Arch Linux) running the scripts, `adb`, and the Android NDK | macOS or WSL2 should also work but were not used |
| Network | Wi-Fi shared by host and phone; the phone is controlled with **wireless ADB** | Measurements must run without a USB cable (a cable charges the phone and corrupts battery readings). Avoid networks that block ADB |
| Power control | A charger cable that you plug and unplug when prompted, **or** the optional TP-Link Tapo smart plug ([charging control](#6-charging-control-manual-or-optional-smart-plug)) | The smart plug is not required and is not part of the paper's results |
| Sensor validation only | FNIRSI FNB58 USB power meter and a cable through the meter | [sensor validation](#8-validate-the-energy-sensor-optional) |

**Software**

- Python 3.10+, `git`, `cmake` ≥ 3.22, a C/C++ compiler, Android SDK Platform-Tools (`adb`).
- Android NDK **r29** (the `llama.cpp` binaries were built with Clang 21.0.0 for Android aarch64).
- [Experiment-Runner](https://github.com/S2-group/experiment-runner) (orchestrates the 30 repetitions of each configuration).
- `llama.cpp` **build 11753, commit `d8d92973c`**. This is the version printed in every `llama_output.txt` of `data/raw/` (`build 11753 (d8d92973c) with Clang 21.0.0 for Android aarch64`). Newer versions may print different log formats; `experiment/sanity_check.py` ([phone preparation](#3-prepare-the-phone)) checks that the lines needed by the parser are present.
- Accounts: a Hugging Face account with access to the gated `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it` if you quantize the models yourself; an OpenAI API key only if you re-run G-Eval.
- Disk: about 60 GB on the host; on the phone the largest model (`Gemma-2-9B Q4_K_M`) needs ≈ 6 GB. The pipeline keeps **one** model on the phone at a time.


## Installation

Run the commands of this section on the host computer. If you only want to re-run the analysis, cloning this repository and installing `requirements.txt` in a virtual environment is enough; Experiment-Runner, `llama.cpp`, and `adb` are needed only to repeat the experiments.

```bash
mkdir -p ~/llm_on_device && cd ~/llm_on_device
git clone https://github.com/CristianMascia/LLMs-on-Devices.git
git clone https://github.com/S2-group/experiment-runner.git
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git checkout d8d92973c && cd ..

python3 -m venv venv && source venv/bin/activate
pip install -r LLMs-on-Devices/requirements.txt
pip install -r experiment-runner/requirements.txt
adb version
```

`experiment/run_all.sh` expects Experiment-Runner at `../experiment-runner/experiment-runner/` relative to the repository (the layout above); set `RUNNER=/other/path/` to change it.


---

## Repeating the experiments

This section reproduces the measurements, from building `llama.cpp` to the sensor validation. To re-run only the analysis on the published data, skip to [Running the analysis](#running-the-analysis).

### 1. Build `llama.cpp` for Android

Three builds, each in its own folder under the `llama.cpp` checkout. All use the NDK toolchain, Android 28, `arm64-v8a`, Release, shared libraries, and no curl.

```bash
cd ~/llm_on_device/llama.cpp
export ANDROID_NDK=/path/to/android-ndk-r29
COMMON="-DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF"
OMP=$(find $ANDROID_NDK -path '*linux/aarch64/libomp.so' | head -n1)
```

**1. `cpu` – baseline CPU build** (reports `NEON = 1 | ARM_FMA = 1 | LLAMAFILE = 1` and no `MATMUL_INT8`/`DOTPROD` in `system_info`):

```bash
cmake -B build-android $COMMON
cmake --build build-android --config Release -j
cp "$OMP" build-android/bin/
git rev-parse HEAD > build-android/LLAMA_COMMIT.txt
```

**2. `i8mm` – CPU build compiled for Armv8.6-A with `i8mm` and `dotprod`** (reports `MATMUL_INT8 = 1 | DOTPROD = 1`):

```bash
cmake -B build-android-i8mm $COMMON -DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+dotprod
cmake --build build-android-i8mm --config Release -j
cp "$OMP" build-android-i8mm/bin/
```

Check after building that a run prints `MATMUL_INT8 = 1 | DOTPROD = 1` in the `system_info` line. `llama.cpp` repacks 4-bit weights at load time (`REPACK = 1`), and this happens inside the measured energy window.

**3. `gpu` – Adreno OpenCL build.** `llama.cpp`'s OpenCL backend needs the Khronos OpenCL headers and an ICD loader to link against; the phone uses its own vendor `libOpenCL.so` at run time.

```bash
mkdir -p ~/llm_on_device/ocl && cd ~/llm_on_device/ocl
git clone --depth 1 https://github.com/KhronosGroup/OpenCL-Headers
git clone --depth 1 https://github.com/KhronosGroup/OpenCL-ICD-Loader
cmake -S OpenCL-ICD-Loader -B OpenCL-ICD-Loader/build_ndk \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DOPENCL_ICD_LOADER_HEADERS_DIR=$PWD/OpenCL-Headers \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=24 -DANDROID_STL=c++_shared
cmake --build OpenCL-ICD-Loader/build_ndk -j

cd ~/llm_on_device/llama.cpp
cmake -B build-android-ocl $COMMON \
  -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON \
  -DOpenCL_INCLUDE_DIR=$HOME/llm_on_device/ocl/OpenCL-Headers \
  -DOpenCL_LIBRARY=$HOME/llm_on_device/ocl/OpenCL-ICD-Loader/build_ndk/libOpenCL.so
cmake --build build-android-ocl --config Release -j
cp "$OMP" build-android-ocl/bin/
```

Do **not** push the ICD loader's `libOpenCL.so` to the phone: the pipeline pushes every `lib*.so` found in the build's `bin/` folder, so remove it from `build-android-ocl/bin/` if the build copied it there; the run uses `LD_LIBRARY_PATH=.:/system/lib64:/vendor/lib64` to pick the vendor library. A successful GPU run prints `ggml_opencl: device: 'QUALCOMM Adreno(TM) 830 …'` in its log.

In all three cases `experiment/config.ini` points at the build's `bin/` folder ([configuration](#4-configure-the-pipeline)); the pipeline pushes `llama-cli` and every `lib*.so` there to `/data/local/tmp` (`cpu`), `/data/local/tmp/i8mm`, or `/data/local/tmp/gpu` on the phone.


### 2. Prepare the models

The pipeline expects these **exact file names** in one folder (`model_dir` in `config.ini`). The file name selects the chat template in `experiment/RunnerConfig.py` (substrings `gemma`, `phi-2`, `llama-3`/`llama`, `olmoe`, `qwen`, `granite`, `lfm2-8b-a1b`); if you rename a file, keep that part of the name. The complete file-name ↔ run-ID registry is in `experiment/settings.py` (`MODEL_RUN_IDS`).

| ID | Base model (Hugging Face) | `Q4_K_M` file | `IQ4_XS` file |
|---|---|---|---|
| 1 / 9 | `Qwen/Qwen2-0.5B-Instruct` | `qwen2-0_5b-instruct-q4_k_m.gguf` | `Qwen2-0.5b-instruct-iq4_xs.gguf` |
| 2 / 10 | `Qwen/Qwen2.5-1.5B-Instruct` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `Qwen2.5-1.5B-Instruct-IQ4_XS.gguf` |
| 3 / 11 | `microsoft/phi-2` | `phi-2.Q4_K_M.gguf` | `Phi-2-iq4_xs.gguf` |
| 4 / 12 | `Qwen/Qwen2.5-3B-Instruct` | `qwen2.5-3b-instruct-q4_k_m.gguf` | `Qwen2.5-3B-Instruct-IQ4_XS.gguf` |
| 5 / 13 | `allenai/OLMoE-1B-7B-0125-Instruct` | `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` | `OLMoE-1B-7B-0125-Instruct-i1-IQ4_XS.gguf` |
| 6 / 14 | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5-7b-instruct-q4_k_m.gguf` | `Qwen2.5-7B-Instruct-IQ4_XS.gguf` |
| 7 / 15 | `meta-llama/Llama-3.1-8B-Instruct` (gated) | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `Meta-Llama-3.1-8B-Instruct-IQ4_XS.gguf` |
| 8 / 16 | `google/gemma-2-9b-it` (gated) | `gemma-2-9b-it-Q4_K_M.gguf` | `gemma-2-9b-it-IQ4_XS.gguf` |
| 17 / 19 | `ibm-granite/granite-4.0-h-tiny` | `granite-4.0-h-tiny-Q4_K_M.gguf` | `granite-4.0-h-tiny-IQ4_XS.gguf` |
| 18 / 20 | `LiquidAI/LFM2-8B-A1B` | `LFM2-8B-A1B-Q4_K_M.gguf` | `LFM2-8B-A1B-IQ4_XS.gguf` |


**Quantize the models yourself** (shown for `Qwen2.5-3B-Instruct`; repeat for each model). Build the host tools once with `cmake -B build && cmake --build build --config Release -j` inside `llama.cpp`.

```bash
cd ~/llm_on_device
huggingface-cli login
huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir hf/Qwen2.5-3B-Instruct

# 1. FP16 GGUF (also the F16 model used for the unquantized baseline)
python llama.cpp/convert_hf_to_gguf.py hf/Qwen2.5-3B-Instruct --outfile f16/qwen2.5-3b-instruct-f16.gguf --outtype f16

# 2. Q4_K_M (no calibration data)
llama.cpp/build/bin/llama-quantize f16/qwen2.5-3b-instruct-f16.gguf models/qwen2.5-3b-instruct-q4_k_m.gguf Q4_K_M

# 3. IQ4_XS: importance matrix on WikiText-2 (train), then quantize with it
llama.cpp/build/bin/llama-imatrix -m f16/qwen2.5-3b-instruct-f16.gguf -f wiki.train.raw -o imatrix.dat
llama.cpp/build/bin/llama-quantize --imatrix imatrix.dat f16/qwen2.5-3b-instruct-f16.gguf models/Qwen2.5-3B-Instruct-IQ4_XS.gguf IQ4_XS
```


**F16 feasibility probe.** To check which F16 models load and generate on the phone (CPU and GPU), after the builds are pushed to the phone:

```bash
python experiment/probe_f16.py --model-dir ~/llm_on_device/models --out data/screening/f16_feasibility.tsv
```

Each F16 model is pushed, run for 32 tokens on each backend, and removed. Only `Qwen2-0.5B`, `Qwen2.5-1.5B`, `Phi-2`, and `Qwen2.5-3B` passed on both backends.


### 3. Prepare the phone

1. **Developer options.** *Settings → About phone → Software information*, tap *Build number* 7 times; enable *USB debugging* and *Wireless debugging*.
2. **Recommended background isolation** (reduces noise; not enforced by the scripts): disable auto-sync, automatic updates, Bluetooth, NFC, location, and mobile data; turn on *Do Not Disturb*; close all apps; remove the case and lay the phone flat at a stable room temperature.
3. **Connect over wireless ADB.** With the cable still attached, enable TCP/IP mode, then unplug and connect over Wi-Fi (on Android 11+ you can instead pair without a cable with *Wireless debugging → Pair device* and `adb pair`):
   ```bash
   adb tcpip 5555
   # unplug the USB cable
   adb connect <PHONE_IP>:5555
   adb devices          # must list <PHONE_IP>:5555   device
   ```
   If the phone is also visible through mDNS, always address it by the same `device_id` string; every script passes `-s <device_id>`.
4. **Install the companion app and set the screen.** The BatteryManager companion app (`experiment/companion_app/com.example.batterymanager_utility.apk`, adapted from [S2-group/batterymanager-companion](https://github.com/S2-group/batterymanager-companion) for Android 16 with a null-property crash fix in [eziyoo/batterymanager-companion](https://github.com/eziyoo/batterymanager-companion/tree/fix-battery-property-crash)) is installed with:
   ```bash
   python experiment/prepare_device.py --brightness-min
   ```
   It installs the APK (`-r -g`), grants `POST_NOTIFICATIONS`, whitelists the app from battery optimisation, enlarges the logcat buffer to 16 MB, and with `--brightness-min` disables adaptive brightness and sets minimum brightness (`screen_brightness_mode=0`, `screen_brightness=1`). Every line must end in `ok`.
5. **Pre-flight check** (ADB reachable, battery ≥ 20 % and ≤ 40 °C, enough free storage for the largest model, and, when the smart plug is enabled, that charging can be switched on and off):
   ```bash
   python experiment/preflight_check.py --backend cpu
   ```
6. **Sanity check.** Push the backend's `llama-cli`, its `lib*.so`, and one model to the phone's backend folder (the sweep launcher does this automatically; for a manual check use `adb push` into `/data/local/tmp`), then:
   ```bash
   python experiment/sanity_check.py --model qwen2-0_5b-instruct-q4_k_m.gguf --task summarization --backend cpu
   ```
   It runs a 32-token generation and verifies the six log lines the parser relies on (prompt-eval timings, eval timings, total time, `Parsed message`, KV-cache size, memory breakdown). Any `MISSING` line means your `llama.cpp` version prints a different format; use the pinned commit.


### 4. Configure the pipeline

```bash
cp experiment/config.example.ini experiment/config.ini     # git-ignored
```

`experiment/config.ini` (read by `experiment/settings.py`). **Write values without quotes.**

| Section / key | Meaning | Example |
|---|---|---|
| `[device] device_id` | ADB serial exactly as `adb devices` prints it | `192.168.43.162:5555` |
| `[device] adb_path` | `adb` executable | `adb` |
| `[paths] model_dir` | Folder with the GGUF files on the host | `~/llm_on_device/models` |
| `[paths] cpu_build_dir` | `bin/` of the `cpu` build | `~/llm_on_device/llama.cpp/build-android/bin` |
| `[paths] i8mm_build_dir` | `bin/` of the `i8mm` build | `~/llm_on_device/llama.cpp/build-android-i8mm/bin` |
| `[paths] gpu_build_dir` | `bin/` of the `gpu` (OpenCL) build | `~/llm_on_device/llama.cpp/build-android-ocl/bin` |
| `[run] repetitions` | Timed runs per configuration | `30` |
| `[run] cooldown_seconds` | Pause between consecutive runs and after the warm-up | `200` |
| `[run] use_charger` | **Required**, `true` or `false`: smart-plug automation or manual cable handling ([charging control](#6-charging-control-manual-or-optional-smart-plug)) | `false` |
| `[run] baseline_current_a` | Idle current in amperes measured in [baseline measurement](#5-measure-the-idle-baseline-current) (paper, Galaxy S25+: `0.0972`) | `0.0972` |
| `[charger] host`, `username`, `password` | Only read when `use_charger = true` | see the charging-control step |

The selected configuration is chosen by environment variables (`BACKEND`, `TASK`, `MODEL`) and not by `config.ini`; `REPS` and `BUILD_DIR` override `repetitions` and the build folder for one launch, and `DEBUG=1` additionally stores the prompt and llama.cpp prompt logs.


### 5. Measure the idle baseline current

Energy is reported **net of idle consumption**. Put the phone in exactly the state used during runs (screen awake at minimum brightness, unplugged, companion app running) and record the mean absolute battery current:

```bash
python experiment/measure_baseline.py --minutes 120 --charge --save data/baseline/baseline_idle.txt
```

`--charge` first charges the phone to 100 % (through the smart plug or manually, see the charging-control step), waits 3 minutes (`--pause-minutes`), checks that it is unplugged, ≥ 95 %, and awake, and then samples every 1000 ms for 120 minutes. The script prints `baseline_current_a = …`; copy it into `config.ini`. Our recording (`data/baseline/`) has 7,172 samples, mean current **0.0972 A**, mean power 0.4135 W. A different phone or battery needs its own baseline.


### 6. Charging control: manual or optional smart plug

Before each 30-run round the pipeline charges the phone to 100 % and disconnects power, so that every model starts under similar electrical conditions (battery voltage depends on the state of charge). `experiment/power.py` implements this in one of two ways, selected by `[run] use_charger`:

- **`use_charger = false` (default; what you need unless you want unattended runs).** The script asks you to connect the cable (`Manual charging: connect the power cable, then press Enter...`), waits until `dumpsys battery` reports level 100 and status 5 (full), then asks you to disconnect it and verifies within 20 s that the phone reports it is no longer on external power. This needs a person at the start of every round.
- **`use_charger = true` (optional, unattended).** `experiment/charger.py` switches a **TP-Link Tapo smart plug** that the phone's charger is plugged into. This is auxiliary equipment for convenience: it does not change what is measured (the phone is always unplugged during timed runs) and it is **not** part of the study's reported results.

  Setup for the smart plug:
  1. Install the library. The plug used (Tapo, TPAP protocol) is only reachable with the `python-kasa` branch `feature/tpap`:
     ```bash
     pip install "python-kasa @ git+https://github.com/python-kasa/python-kasa@feature/tpap"
     ```
  2. Put the plug on the same network as the host and fill the `[charger]` section of `config.ini` (`host` = plug IP, `username`/`password` = your Tapo account) and set `use_charger = true`. Keep `config.ini` out of version control: it is git-ignored.
  3. Test it:
     ```bash
     python experiment/charger.py status    # prints whether the phone is on external power
     python experiment/charger.py off       # switch the plug off, verify the phone reports unplugged
     python experiment/charger.py on        # switch it on, verify the phone is charging
     python experiment/charger.py full      # charge to 100 % (polls every 30 s), then switch off
     ```
     Each switch is retried 3 times and then verified through `dumpsys battery` for up to 20 s; a failure raises an error instead of continuing.

  `charger.py` is imported only when `use_charger = true`, so `python-kasa` is not needed for manual mode. With the plug enabled, `preflight_check.py` also toggles charging off and on and restores the initial state.


### 7. Run the measurement sweeps

`experiment/run_all.sh` runs every model of a `(BACKEND, TASK, QUANT)` combination sequentially, one Experiment-Runner experiment per model. `QUANT` is `4bit` (all 20 4-bit files), `q4` (the 10 `Q4_K_M`), `iq4` (the 10 `IQ4_XS`), or `f16` (the 4 feasible F16 files).

```bash
# 4-bit sweeps: 20 configurations each on cpu and i8mm, 10 Q4_K_M configurations on gpu
BACKEND=cpu  TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=cpu  TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=gpu  TASK=summarization QUANT=q4   ./experiment/run_all.sh
BACKEND=gpu  TASK=translation   QUANT=q4   ./experiment/run_all.sh

# Unquantized F16 (4 models <= 3B)
BACKEND=cpu  TASK=summarization QUANT=f16  ./experiment/run_all.sh
BACKEND=cpu  TASK=translation   QUANT=f16  ./experiment/run_all.sh
BACKEND=gpu  TASK=summarization QUANT=f16  ./experiment/run_all.sh
BACKEND=gpu  TASK=translation   QUANT=f16  ./experiment/run_all.sh
```

Run one configuration directly (for example to repeat a single model):

```bash
BACKEND=cpu TASK=summarization MODEL=qwen2-0_5b-instruct-q4_k_m.gguf \
  python3 ../experiment-runner/experiment-runner/ experiment/RunnerConfig.py
```

`run_all.sh` skips configurations whose `experiment/results/<BACKEND>_<TASK>_<ID>_<model>_<quant>/run_table.csv` is complete and aborts if it finds an incomplete result folder; move or delete that folder to repeat the configuration. Only **one** sweep can use the phone at a time; never launch two in parallel. One configuration takes about 2 hours (31 inferences, each followed by a 200 s cool-down), so a full replication of the 116 configurations takes roughly ten days of unattended time; the `repetitions` setting and the `REPS` variable allow smaller pilots.

**What happens in a round** (`experiment/RunnerConfig.py`):

1. *Setup (once per model).* Clears logcat, keeps the screen on (`screen_off_timeout` set to the maximum), moves a model already on the phone from another backend folder instead of copying it again, deletes every other `.gguf` in the backend folder, pushes `llama-cli`, the `lib*.so` files, the model (skipped when the size already matches), and `passthrough.jinja`; grants the companion app notification permission and whitelists it from battery optimisation; **charges to 100 %** and disconnects power ([charging control](#6-charging-control-manual-or-optional-smart-plug)); wakes the screen.
2. *Warm-up.* One unmeasured inference of 100 tokens followed by a 200 s cool-down.
3. *Each of the 30 runs* (separated by 200 s): wake the screen (verified through `dumpsys power`) and clear logcat → start the companion app's foreground service (`sampleRate 100` ms; fields current, voltage, capacity, temperature; `toCSV False`, so samples go to logcat only and do not compete for RAM with the model) and wait 2 s → `dumpsys battery` snapshot → run `llama-cli` on the phone → second `dumpsys battery` → pull `llama_output.txt` → stop the service, verify the screen is still awake, and dump logcat to `run_logcat.txt` → parse both logs into one row of the run table.
4. *Teardown.* Clears logcat and force-stops the companion app.

The `llama-cli` command is, for every timed run (the GPU backend adds `-ngl 99`):

```text
LD_LIBRARY_PATH=<.|.:/system/lib64:/vendor/lib64> ./llama-cli -m <model.gguf> -p '<prompt>' -st -v \
  --chat-template-file passthrough.jinja -n 100 --ignore-eos --logit-bias <eos>-inf [--logit-bias <eos2>-inf] \
  -c 512 -t 8 --temp 0 [-ngl 99]
```

The prompt is the model family's chat template wrapped around the instruction and text of the task (`TEMPLATES` in `RunnerConfig.py` and `TASKS` in `settings.py`), and `passthrough.jinja` makes `llama-cli` use it verbatim. The model-specific end-of-sequence token IDs are masked with `--logit-bias` so that generation always reaches 100 tokens, which makes all models produce the same amount of output; the trailing text after the answer is removed afterwards ([quality evaluation](#2-clean-the-responses-and-evaluate-quality)). With the pass-through template the input prompt is 78–89 tokens for summarization and 77–100 for translation depending on the tokenizer.

**The energy window** starts when the companion service is started and ends when it is stopped, so it covers the 2 s start-up wait, model loading (including the load-time weight repacking), prefill, generation, the two `dumpsys` calls, and pulling the output log. Latency, throughput, and memory metrics come from `llama.cpp`'s own timers and memory report; energy comes from the whole window.

**Where results go.** Each configuration writes `experiment/results/<BACKEND>_<TASK>_<ID>_<model>_<quant>/` containing `run_table.csv` and one `run_<k>_repetition_<r>/` folder per run with `llama_output.txt`, `run_logcat.txt`, and the two battery dumps. The published tables in `data/runs/` are those `run_table.csv` files renamed to `<folder name>.csv`, and `data/raw/<backend>_<task>.zip` hold the corresponding run folders (logcat reduced to the `BatteryMgr … stats =>` samples). To analyse your own measurements, place them in `data/runs/` and `data/raw/` with these names (or point the scripts at another copy of the data tree), then continue with [quality evaluation](#2-clean-the-responses-and-evaluate-quality) and [figures and tables](#4-regenerate-figures-and-latex-tables).


### 8. Validate the energy sensor (optional)

This reproduces the comparison of the phone's `BatteryManager` readings against an external FNIRSI FNB58 USB power meter. It needs the meter, the [fnirsi-usb-power-data-logger](https://github.com/baryluk/fnirsi-usb-power-data-logger) (path set in `validation/config.py` as `FNB58_LOGGER`, default `~/fnirsi-usb-power-data-logger/fnirsi_logger.py`), and the Termux app (the foreground app during the test, `FOREGROUND_APP`).

1. Cross-compile the load generator (example command with the NDK's clang; any equivalent arm64 build works) and push it:
   ```bash
   $ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang \
     -O2 -o carico validation/load.c -lpthread
   adb -s <device_id> push carico /data/local/tmp/carico
   adb -s <device_id> shell chmod +x /data/local/tmp/carico
   ```
   `load.c` generates a controlled CPU duty cycle (20 ms period) pinned to cores 0…5.
2. Put the FNB58 between charger and phone. Samsung's USB power delivery must be paused so that the phone is powered from the cable while the battery stays idle (**bypass**): the script sets `adaptive_fast_charging=0` and `super_fast_charging=0` for you. A window is *valid* when the residual battery current is ≤ 0.05 A (`BYPASS_MAX_A` in `validation/config.py`).
3. Run the paired sessions (battery-only first, then bypass; 600 s pause between them):
   ```bash
   python validation/run_session.py all        # or: battery | bypass
   ```
   There are 7 load levels (idle; 1 core at 75 % and 100 %; 3, 4, and 6 cores at 100 %; one core at full speed with `yes`), each held for 150 s after a 5 s warm-up, repeated 3 times → **21 windows** per session. The scripts require ≥ 35 % battery. Each session is written to `data/validation/<timestamp>_carico_<battery|bypass>/` with `finestre.csv` (window start/end times), `logcat_<level>_<rep>.txt`, and, for bypass, `fnb58.txt`.
4. Analyse with the commands of [Running the analysis, step 5](#5-sensor-validation). In our sessions (`20261128_173144_carico_batteria`, `20261129_015305_carico_bypass`), 16 of the 21 windows meet the bypass criterion (the five others, namely the three single-core full-speed `yes` windows, one idle window, and one 6-core window, leave a residual battery current above 0.05 A and are marked `SUPPLEMENT` in `validation_summary.csv`), and the fit over the 16 valid windows (0.46–5.57 W) is `P_fnb = 1.0468·P_int + 0.0248 W` (Pearson r = 0.9994, R² = 0.9988, Spearman ρ = 0.9941). The slope above 1 indicates that the phone's reading underestimates the power at the USB port; the difference is attributed to dissipation in the phone's power-management circuitry, which the battery gauge does not see.


---

## Running the analysis

The published data (`data/runs/`, `data/raw/`, `data/quality/`, `data/validation/`) are enough for all steps; after [repeating the experiments](#repeating-the-experiments) the same commands analyse your own measurements (place them in `data/` under the same names). Set up the environment first ([Installation](#installation)).

### 1. Verify the run tables against the raw logs

```bash
python analysis/reparse_raw_logs.py --backend all --task all
# expected: 3480 runs checked, 0 numeric mismatches, 0 unparsed responses
```

### 2. Clean the responses and evaluate quality

**Why cleaning is needed.** `--ignore-eos` forces 100 tokens, so most models continue after the answer with filler (offers to help, repeated text, new turns). Before computing quality metrics, each response is trimmed **by hand** at the natural end of the answer. There is no cleaning script; the raw-to-cleaned mapping for every configuration is preserved in `data/quality/response_cleaning_audit.csv` (`device`, `task`, `model`, `raw_response`, `cleaned_response`) so it can be inspected or redone, and the cleaned text is what the quality scripts read from `data/quality/<backend>_<task>_evaluated_responses.csv` (columns `device`, `task`, `model`, `response`). All quality metrics are computed on cleaned responses, never on raw ones. Decoding is deterministic, so the 30 repetitions of a configuration produce the same text and one response per configuration is evaluated.

**BERTScore** (`analysis/quality/bertscore.py`): F1 of `roberta-large` (`lang="en"`, no baseline rescaling) between the cleaned response and one English reference per task (the gold summary and the official Europarl English translation, defined in the script). Both tasks have English output, so one model is used for both.

```bash
python analysis/quality/bertscore.py --backend all --task all     # -> data/quality/<backend>_<task>_bertscore_scores.csv
```

**G-Eval** (`analysis/quality/llm_judge.py`): an implementation of Liu et al. (EMNLP 2023) with `gpt-4.1` (`temperature=0`, `max_tokens=1`, `logprobs=True`, `top_logprobs=20`). Each unique cleaned response (deduplicated across backends, models, and quantizations) is scored **independently**, one request per dimension, on a 1–5 scale. The score is the expectation over the probabilities of the tokens `1`…`5`,

```text
score = Σ k·p(k) / Σ p(k)  (k = 1..5),       score01 = (score − 1) / 4
```

- *Summarization*: Faithfulness, Relevance, Coherence, Conciseness (verbatim copying is penalised). Source text only; no reference.
- *Translation*: Adequacy, Fluency. The judge receives the Italian source and the candidate; no reference translation.
- `Overall_Quality` is the arithmetic mean of the task's dimensions.

The evaluation criteria, steps, and score anchors are written by hand in the script (they are not the original G-Eval prompts) and the score is rescaled to [0, 1]; these are deliberate deviations from Liu et al. Because of a ceiling effect on summarization, Faithfulness and Relevance are close to 1 for most configurations and Conciseness is the dimension that discriminates between them.

```bash
# (a) Offline: re-derive all scores from the saved OpenAI Batch API log-probabilities
python analysis/quality/llm_judge.py parse \
  --output data/quality/geval_batch/geval_output.jsonl --map data/quality/geval_batch/geval_map.json

# (b) Re-query the judge through the Batch API (requires an OpenAI account)
python analysis/quality/llm_judge.py prepare --out-dir data/quality/geval_batch
#   upload geval_input.jsonl as a Batch job (endpoint /v1/chat/completions), download the result as geval_output.jsonl, then run (a)

# (c) Or call the API directly (requires OPENAI_API_KEY; one request per item and dimension)
export OPENAI_API_KEY=...
python analysis/quality/llm_judge.py run
```

All variants write `data/quality/<backend>_<task>_llm_judge_scores.csv` and `data/quality/llm_judge_summary.csv`. A re-run against the live API can differ slightly from the published values because a hosted model is not guaranteed to stay unchanged; `parse` on the stored log-probabilities is the exact reproduction of the published numbers.

**Cross-backend output similarity** (RQ4; `analysis/figures/compute_rq4_similarity.py`) compares the cleaned response of `i8mm` and of `gpu` with the `cpu` response of the same model and quantization (exact match, chrF, normalised Levenshtein distance, BERTScore F1, G-Eval difference). It is restricted to the configurations present on every backend (F16 excluded; on `gpu` only the dense `Q4_K_M` models) and is run in the figures step.


### 3. Aggregate and run the statistical tests

```bash
python analysis/aggregate.py --backend all --task all          # -> data/aggregated/
python analysis/stat_tests.py --backend all --task all         # -> analysis/output/   (add --heatmaps for heatmaps)
```

### 4. Regenerate figures and LaTeX tables

```bash
python analysis/figures/prepare_data.py
python analysis/figures/compute_rq4_similarity.py
for s in analysis/figures/fig*.py analysis/figures/table*.py; do python "$s"; done
```

Figures go to `analysis/figures/output_figures/` (`figure_5`–`figure_9`, `figure_rq4_*`) and tables to `analysis/figures/output_tables/` (`tabella_2`–`tabella_4`, `tabella_rq4_feasibility`, as CSV and `.tex`). `analysis/output/`, `output_figures/`, and `output_tables/` are regenerated and therefore git-ignored.

The commands of steps 3 and 4 read `data/runs/`, `data/quality/`, and write `data/aggregated/`, `analysis/output/`, `analysis/figures/output_figures/`, and `analysis/figures/output_tables/`.

| Script | Output |
|---|---|
| `analysis/aggregate.py` | Per-(backend, task) CSV with the **median** (and IQR) of every metric over the 30 runs, merged with BERTScore and G-Eval → `data/aggregated/<backend>_<task>_final_results.csv` |
| `analysis/stat_tests.py` | Shapiro–Wilk; paired Wilcoxon `Q4_K_M` vs. `IQ4_XS` and `F16` vs. 4-bit with rank-biserial r; Friedman across models with Holm-corrected pairwise Wilcoxon → `analysis/output/<backend>_<task>/*.csv` |
| `analysis/figures/prepare_data.py`, `fig5_throughput.py`, `fig6_latency.py`, `fig7_ttft_energy.py`, `fig8_energy_violin.py`, `fig9_tradeoffs.py` | Figures 5–9 (efficiency figures are aggregated over the two tasks; quality is shown per task) |
| `analysis/figures/table2_quant_normality.py`, `table3_quant_wilcoxon.py`, `table4_model_ranking.py` | Tables 2–4 (`.csv` and `.tex`) |
| `analysis/figures/compute_rq4_similarity.py`, `fig_rq4_*.py`, `table_rq4_feasibility.py` | RQ4 backend comparison: feasibility table, efficiency ratios relative to `cpu`, output similarity |


### 5. Sensor validation

```bash
python validation/compare.py \
  data/validation/20261128_173144_carico_batteria \
  data/validation/20261129_015305_carico_bypass \
  --csv data/validation/validation_summary.csv
python validation/plot.py \
  data/validation/20261128_173144_carico_batteria \
  data/validation/20261129_015305_carico_bypass \
  --out data/validation/plots
python validation/plot_dumbbell.py data/validation/validation_summary.csv --out data/validation/plots
```

`compare.py` prints `Valid bypass windows: 16/21` and `P_fnb = 1.0468 * P_int + 0.0248 W   r = 0.9994   R^2 = 0.9988   Spearman = 0.9941`.

---

---

## Metric definitions

| Metric (CSV column) | Definition |
|---|---|
| `input_token_count`, `output_token_count`, `total_token_count` | Prompt tokens, generated tokens (always 100), their sum; from `llama.cpp` timers |
| `prompt_prefill_speed`, `generation_decoder_speed` | Prompt-evaluation and generation throughput in tokens/s from `llama.cpp` |
| `prefill_latency`, `generation_latency`, `inference_latency` | Prompt evaluation, generation, and `llama.cpp` total time, in seconds (`inference_latency` includes model load) |
| `time_to_first_token` | `prefill_latency` + milliseconds per generated token / 1000 (one decode step) |
| `avg_current` (A), `avg_voltage` (V), `avg_power` (W) | Means over the window of the net current `max(0, |I| − baseline)`, the voltage, and the net power `max(0, |I| − baseline)·V` |
| `total_energy_consumption` (J) | Trapezoidal integral of the net power over the window |
| `energy_per_token` (J/token) | `total_energy_consumption / output_token_count` (one energy value per window; there is no separate prefill/generation energy) |
| `battery_capacity`, `min_/max_battery_capacity` (%), `average_temperature`, `min_/max_temperature` (°C) | Battery level and battery temperature over the window |
| `peak_memory`, `model_weight`, `KV_cache`, `context_RAM`, `compute_RAM` (MiB) | `llama.cpp` memory report (total = model + context + compute) and KV-cache size |

---


## Citation

If you use this pipeline, data, or findings, please cite:

```bibtex
@article{ehsani2026sustainability,
  title  = {Sustainability Is Not Linear: Quantifying Performance, Energy, and Privacy Trade-offs in On-Device Intelligence},
  author = {Ehsani, Eziyo and Malavolta, Ivano and Giamattei, Luca and Mascia, Cristian and Pietrantuono, Roberto},
  year   = {2026}
}
```

## License

Released under the [MIT License](LICENSE). Third-party components (`llama.cpp`, Experiment-Runner, the BatteryManager companion app) keep their own licenses.
