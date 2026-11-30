<p align="center">
  <img src="docs/assets/app_icon.png" alt="LLMs on Devices" width="180">
</p>

<h1 align="center">Sustainability Is Not Linear</h1>

<p align="center">
  <b>Quantifying Performance, Energy, and Privacy Trade-offs in On-Device Intelligence</b><br>
  Replication package: measurement pipeline, hardware sensor validation, data, and analysis
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Android%2016-green.svg" alt="Android 16">
  <img src="https://img.shields.io/badge/root-not%20required-lightgrey.svg" alt="No root required">
</p>

---

Running Large Language Models (LLMs) directly on a smartphone enables offline execution and preserves user privacy, but is constrained by memory capacity, thermal throttling, and battery energy. This repository provides a **reproducible, non-intrusive measurement pipeline**, **hardware sensor validation**, and **all data and analysis scripts** for our empirical study on an **unrooted** Android flagship (**Samsung Galaxy S25+**, Snapdragon 8 Elite, 12 GB RAM, Android 16).

**Contents:** [Study Overview](#study-overview) · [How It Works](#how-it-works) · [Reproduce Results (No Phone Needed)](#reproduce-results-no-phone-needed) · [Run Experiments on a Phone](#run-experiments-on-a-phone) · [Repository & Data Layout](#repository--data-layout) · [Detailed Docs](#detailed-documentation) · [Citation](#citation)

---

## Study Overview

| Dimension | Coverage |
|---|---|
| **Device** | Samsung Galaxy S25+, Snapdragon 8 Elite, 12 GB RAM, Android 16 (unrooted) |
| **Models (10)** | 7 dense (`Qwen2-0.5B`, `Qwen2.5-1.5B`, `Phi-2`, `Qwen2.5-3B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-2-9B`) + 3 Mixture-of-Experts (`OLMoE-1B-7B`, `Granite-4.0-H-Tiny`, `LFM2-8B-A1B`) |
| **Quantizations** | 4-bit `Q4_K_M` and `IQ4_XS` across all 10 models + unquantized `F16` on the 4 models (≤ 3B) that fit in 12 GB RAM (`data/screening/f16_feasibility.tsv`) |
| **Tasks (2)** | English **summarization** and Italian-to-English **translation** (Europarl `en-it`, rows 8–9), greedy decoding (`--temp 0`), 100 generated tokens |
| **Backends (3)** | `llama.cpp` (`llama-cli`, 8 threads): baseline **CPU** (`cpu`), ARMv8.6-A **`i8mm` + `dotprod`** (`i8mm`), and **Adreno OpenCL GPU** (`gpu`, `-ngl 99`, `Q4_K_M` + `F16`) |
| **Scale** | **116 configurations × 30 repetitions = 3,480 runs** (`cpu` 48, `i8mm` 40, `gpu` 28), 200 s cool-down between runs |
| **Energy** | Android `BatteryManager` API at 100 ms via foreground companion app, `0.0972 A` idle baseline subtracted (120-min recording, 7,172 samples), trapezoidal integration |
| **Sensor Validation** | `BatteryManager` calibrated against an external **FNIRSI FNB58** USB power meter in USB-PD bypass mode (`P_fnb = 1.0468 · P_int + 0.0248 W`, Pearson `r = 0.9994`, `R² = 0.9988`, Spearman `ρ = 0.9941`) |
| **Quality** | **BERTScore** (`roberta-large`) and **G-Eval** (Liu et al., EMNLP 2023: `gpt-4.1`, independent 1–5 Likert scoring via token `logprobs`, linearly rescaled to `[0, 1]`) |
| **Statistics** | Shapiro-Wilk, paired Wilcoxon signed-rank + rank-biserial `r`, Friedman omnibus + Holm-Bonferroni pairwise Wilcoxon, cross-backend fidelity (`chrF`, edit distance, BERTScore, G-Eval delta) |

---

## How It Works

```text
Host computer                                    Unrooted Android phone (Galaxy S25+)
┌──────────────────────────────────┐  Wi-Fi ADB  ┌────────────────────────────────────────────┐
│ Experiment-Runner                │ ──────────► │ llama-cli (cpu / i8mm / gpu, 8 threads)    │
│  └ experiment/RunnerConfig.py    │             │ <model>.gguf + passthrough.jinja           │
│      ├ power.py (charging)       │ ◄────────── │ BatteryManager companion app (100 ms)      │
│      └ log_parsers.py (0.0972 A) │  pull logs  │ → logcat + dumpsys battery before/after    │
└──────────────────────────────────┘             └────────────────────────────────────────────┘
```

For each 30-run round: the host pushes only the model under test, recharges the phone to 100% (optionally through a smart plug, `use_charger` in `config.ini`; otherwise you plug and unplug the cable when prompted) and disconnects power, runs one unmeasured warm-up inference, then executes 30 timed inferences separated by 200 s cool-downs while logging power, temperature, latency, throughput, and memory breakdown.

---

## Reproduce Results (No Phone Needed)

All published tables, raw logs, quality artifacts, and validation recordings are included in `data/`.

### 1. Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify all 3,480 runs against raw logs

```bash
python analysis/reparse_raw_logs.py --backend all --task all
```

Extracts all 6 archives in `data/raw/*.zip`, re-parses every `llama_output.txt` and `run_logcat.txt` using `experiment/log_parsers.py` (`baseline_current_a = 0.0972`), and checks every column against `data/runs/*.csv` (expected: `3480 runs checked, 0 numeric mismatches, 0 unparsed responses`).

### 3. Reproduce quality metrics (BERTScore & G-Eval)

```bash
# Reference-based BERTScore (roberta-large) on all 116 configurations
python analysis/quality/bertscore.py --backend all --task all

# G-Eval (offline, zero API calls): re-derive all CSV scores from saved OpenAI logprobs
python analysis/quality/llm_judge.py parse \
  --output data/quality/geval_batch/geval_output.jsonl \
  --map data/quality/geval_batch/geval_map.json
```

To re-run G-Eval live against OpenAI (requires `OPENAI_API_KEY`):
```bash
# Batch API (50% cheaper): generates geval_input.jsonl + geval_map.json
python analysis/quality/llm_judge.py prepare --out-dir data/quality/geval_batch
# Or direct API calls:
python analysis/quality/llm_judge.py run
```

### 4. Aggregate summaries and run statistical tests

```bash
python analysis/aggregate.py --backend all --task all
python analysis/stat_tests.py --backend all --task all [--heatmaps]
```

Writes per-(backend, task) CSV summaries to `data/aggregated/` and all Shapiro-Wilk, Wilcoxon (`Q4_K_M` vs. `IQ4_XS` and `F16` vs. 4-bit), Friedman, and Holm-Bonferroni pairwise tables to `analysis/output/`.

### 5. Regenerate all paper figures and LaTeX tables

```bash
python analysis/figures/prepare_data.py
python analysis/figures/compute_rq4_similarity.py
for s in analysis/figures/fig*.py analysis/figures/table*.py; do
    python "$s"
done
```

Generates all PDF figures in `analysis/figures/output_figures/` (`figure_5`–`figure_9`, `figure_rq4_*`) and CSV + LaTeX tables in `analysis/figures/output_tables/` (`tabella_2`–`tabella_4`, `tabella_rq4_feasibility`).

### 6. Reproduce hardware power sensor validation

```bash
python validation/compare.py \
  data/validation/20261128_173144_carico_batteria \
  data/validation/20261129_015305_carico_bypass \
  --csv data/validation/validation_summary.csv

python validation/plot.py \
  data/validation/20261128_173144_carico_batteria \
  data/validation/20261129_015305_carico_bypass \
  --out data/validation/plots
```

---

## Run Experiments on a Phone

### 1. Configure host and prepare phone

Install [Experiment-Runner](https://github.com/S2-group/experiment-runner), cross-compile `llama.cpp` for Android (`cpu`, `i8mm`, `gpu`), connect the phone over wireless ADB (`adb tcpip 5555 && adb connect <PHONE_IP>:5555`), then:

```bash
cp experiment/config.example.ini experiment/config.ini   # set device_id, build dirs, model_dir, use_charger
python experiment/prepare_device.py --brightness-min     # installs companion APK, permissions, min brightness
python experiment/preflight_check.py --backend cpu       # verifies ADB, battery, charging control, free storage
python experiment/sanity_check.py --model qwen2-0_5b-instruct-q4_k_m.gguf --task summarization --backend cpu
```

### 2. Measure idle baseline current

```bash
python experiment/measure_baseline.py --minutes 120 --charge --save data/baseline/baseline_idle.txt
```

Record the printed `baseline_current_a` in `experiment/config.ini` (on our Galaxy S25+: `0.0972 A`).

### 3. Run measurement sweeps

```bash
# 4-bit sweeps (20 configs each on cpu and i8mm; 10 Q4_K_M configs each on gpu)
BACKEND=cpu  TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=cpu  TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=gpu  TASK=summarization QUANT=q4   ./experiment/run_all.sh
BACKEND=gpu  TASK=translation   QUANT=q4   ./experiment/run_all.sh

# Unquantized F16 feasibility probe and sweeps (4 feasible models <= 3B)
python experiment/probe_f16.py --model-dir ~/llm_on_device/models --out data/screening/f16_feasibility.tsv
BACKEND=cpu TASK=summarization QUANT=f16 ./experiment/run_all.sh
BACKEND=cpu TASK=translation   QUANT=f16 ./experiment/run_all.sh
BACKEND=gpu TASK=summarization QUANT=f16 ./experiment/run_all.sh
BACKEND=gpu TASK=translation   QUANT=f16 ./experiment/run_all.sh
```

`experiment/run_all.sh` automatically skips completed result folders and stops if an incomplete folder is detected. A single configuration can also be launched directly via `RunnerConfig.py`:
```bash
BACKEND=cpu TASK=summarization MODEL=qwen2-0_5b-instruct-q4_k_m.gguf \
  python ../experiment-runner/experiment-runner/ experiment/RunnerConfig.py
```

### 4. Run hardware power sensor validation (optional)

Cross-compile `validation/load.c` with the Android NDK and push it to `/data/local/tmp/carico`, connect the phone through an **FNIRSI FNB58** USB power meter with Samsung *Pause USB Power Delivery* enabled (`adaptive_fast_charging=0`, `super_fast_charging=0`), and run:

```bash
python validation/run_session.py all
```

---

## Repository & Data Layout

```text
├── experiment/
│   ├── RunnerConfig.py          Unified Experiment-Runner config (cpu / i8mm / gpu, 4-bit & F16)
│   ├── run_all.sh               Sequential sweep launcher (BACKEND, TASK, QUANT)
│   ├── settings.py              Model registry (30 IDs + labels), tasks, backends, ADB helper
│   ├── log_parsers.py           llama-cli + BatteryManager log parser (trapezoidal energy, 0.0972 A)
│   ├── power.py                 Charging control (manual prompts or optional smart plug)
│   ├── charger.py               Optional TP-Link Tapo smart-plug automation (use_charger = true)
│   ├── measure_baseline.py      Idle current measurement (with optional --charge)
│   ├── prepare_device.py        Companion APK install, permissions, brightness setup
│   ├── preflight_check.py       Pre-session ADB, battery, charging, and storage check
│   ├── sanity_check.py          32-token llama-cli output format verification
│   ├── probe_f16.py             F16 memory feasibility probe on CPU and GPU
│   ├── config.example.ini       Configuration template
│   ├── passthrough.jinja        Pass-through chat template for llama-cli
│   ├── companion_app/           Android BatteryManager foreground logger APK
│   └── quantization/            IQ4_XS importance-matrix quantization notebook
├── validation/
│   ├── load.c                   Controlled CPU duty-cycle step load (cores 0..5)
│   ├── config.py                Validation levels, durations, and bypass threshold (0.05 A)
│   ├── device.py                ADB helpers for validation runs
│   ├── run_session.py           Paired battery and USB-bypass session runner
│   ├── compare.py               Offline linear calibration, Pearson r, R², Spearman ρ
│   └── plot.py                  Offline calibration plot generator
├── analysis/
│   ├── reparse_raw_logs.py      Re-derives and verifies all 3,480 runs from data/raw/*.zip
│   ├── aggregate.py             Per-(backend, task) median + IQR CSV summaries
│   ├── stat_tests.py            Shapiro-Wilk, Wilcoxon, Friedman + Holm, and F16 comparisons
│   ├── quality/
│   │   ├── bertscore.py         BERTScore (roberta-large)
│   │   └── llm_judge.py         G-Eval (Liu et al., EMNLP 2023) with token logprobs
│   └── figures/                 17 scripts reproducing all paper figures (PDF) and tables (CSV/LaTeX)
├── data/
│   ├── baseline/                120-min idle baseline log + summary (0.0972 A, 7,172 samples)
│   ├── screening/               gpu_screening.tsv (20 4-bit models) & f16_feasibility.tsv (10 F16 models)
│   ├── runs/                    116 per-run CSVs: <backend>_<task>_<id>_<model>_<quant>.csv
│   ├── raw/                     6 split zip archives (<backend>_<task>.zip, all < 60 MB)
│   ├── quality/                 Cleaned responses, raw-to-cleaned audit, BERTScore, G-Eval CSVs & geval_batch/
│   ├── aggregated/              6 per-(backend, task) CSV summaries
│   └── validation/              Paired battery & bypass sessions, validation_summary.csv, plots/
└── docs/
    ├── METHODS.md               Full methodological specification
    └── REPRODUCE.md             Extended step-by-step guide
```

### Configuration Matrix (`data/runs/` — 116 CSVs, 3,480 runs)

| Backend | Summarization | Translation | Total |
|---|---:|---:|---:|
| `cpu` | 20 (4-bit) + 4 (`F16`) | 20 (4-bit) + 4 (`F16`) | 48 |
| `i8mm` | 20 (4-bit) | 20 (4-bit) | 40 |
| `gpu` | 10 (`Q4_K_M`) + 4 (`F16`) | 10 (`Q4_K_M`) + 4 (`F16`) | 28 |
| **Total** | **58** | **58** | **116** |

Each CSV in `data/runs/` contains 30 rows with: token counts (`input_token_count`, `output_token_count`, `total_token_count`), speeds (`prompt_prefill_speed`, `generation_decoder_speed` in tok/s), latencies (`prefill_latency`, `generation_latency`, `inference_latency`, `time_to_first_token` in s), net battery & energy (`avg_current` in A, `avg_voltage` in V, `avg_power` in W, `total_energy_consumption` in J, `energy_per_token` in J/tok), battery level (`%`) & temperature (`°C`), and `llama.cpp` memory breakdown (`peak_memory`, `model_weight`, `KV_cache`, `context_RAM`, `compute_RAM` in MiB).

---

## Detailed Documentation

- [`docs/METHODS.md`](docs/METHODS.md) — full experimental controls, companion app details, energy integration, sensor calibration, G-Eval formulation, and statistical tests.
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — extended step-by-step reproduction roadmap.

---

## Citation

If you use this pipeline, data, or findings, please cite:

```bibtex
@article{ehsani2026sustainability,
  title  = {Sustainability Is Not Linear: Quantifying Performance, Energy, and Privacy Trade-offs in On-Device Intelligence},
  author = {Ehsani, Eziyo and Malavolta, Ivano and Giamattei, Luca and Pietrantuono, Roberto},
  year   = {2026}
}
```

Citation metadata is also in [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE). Third-party components (`llama.cpp`, `Experiment-Runner`, `BatteryManager` companion app) keep their own licenses.
