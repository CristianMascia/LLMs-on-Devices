# Reproduction Guide

## Track A: Reproduce Analysis and Figures (No Phone Needed)

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify raw log integrity (3,480 runs)

```bash
python analysis/reparse_raw_logs.py --backend all --task all
```

Extracts each `data/raw/<backend>_<task>.zip`, re-parses every `llama_output.txt` and `run_logcat.txt` with `experiment/log_parsers.py` (`baseline_current_a = 0.0972`), and checks every numeric metric against `data/runs/*.csv`.

### 3. Recompute quality metrics

```bash
# Reference-based BERTScore (roberta-large)
python analysis/quality/bertscore.py --backend all --task all

# Re-derive G-Eval CSVs offline from the saved OpenAI Batch API logprobs
python analysis/quality/llm_judge.py parse \
  --output data/quality/geval_batch/geval_output.jsonl \
  --map data/quality/geval_batch/geval_map.json

# Or re-run G-Eval from scratch via OpenAI Batch API (or `llm_judge.py run` directly)
python analysis/quality/llm_judge.py prepare --out-dir data/quality/geval_batch
```

### 4. Aggregate results and run statistical tests

```bash
python analysis/aggregate.py --backend all --task all
python analysis/stat_tests.py --backend all --task all
```

### 5. Regenerate paper figures and LaTeX tables

```bash
python analysis/figures/prepare_data.py
python analysis/figures/compute_rq4_similarity.py
for s in analysis/figures/fig*.py analysis/figures/table*.py; do
    python "$s"
done
```

Outputs are written to `analysis/figures/output_figures/` (PDF) and `analysis/figures/output_tables/` (CSV + `.tex`).

### 6. Reproduce hardware sensor validation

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

## Track B: Run Experiments on an Android Phone

### 1. Prerequisites

- Host machine with Python 3.10+, `adb`, [Experiment-Runner](https://github.com/S2-group/experiment-runner), and Android NDK builds of `llama.cpp` (`cpu`, `i8mm`, `gpu`).
- Unrooted Android smartphone connected over wireless ADB (`adb tcpip 5555 && adb connect <PHONE_IP>:5555`).
- Optional TP-Link Tapo smart plug for unattended recharging between rounds (`use_charger = true`, needs `python-kasa`); without it the scripts prompt you to plug/unplug the cable.

### 2. Configure and prepare the device

```bash
cp experiment/config.example.ini experiment/config.ini   # edit device_id, build paths, use_charger
python experiment/prepare_device.py --brightness-min
python experiment/preflight_check.py --backend cpu
python experiment/sanity_check.py --model qwen2-0_5b-instruct-q4_k_m.gguf --task summarization --backend cpu
```

### 3. Measure idle baseline current

```bash
python experiment/measure_baseline.py --minutes 120 --charge --save data/baseline/baseline_idle.txt
```

Copy the reported `baseline_current_a` into `experiment/config.ini`.

### 4. Run measurement sweeps

```bash
# 4-bit models
BACKEND=cpu  TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=cpu  TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=summarization QUANT=4bit ./experiment/run_all.sh
BACKEND=i8mm TASK=translation   QUANT=4bit ./experiment/run_all.sh
BACKEND=gpu  TASK=summarization QUANT=q4   ./experiment/run_all.sh
BACKEND=gpu  TASK=translation   QUANT=q4   ./experiment/run_all.sh

# Unquantized F16 feasibility probe and sweep (4 feasible models <= 3B)
python experiment/probe_f16.py --model-dir ~/llm_on_device/models --out data/screening/f16_feasibility.tsv
BACKEND=cpu TASK=summarization QUANT=f16 ./experiment/run_all.sh
BACKEND=cpu TASK=translation   QUANT=f16 ./experiment/run_all.sh
BACKEND=gpu TASK=summarization QUANT=f16 ./experiment/run_all.sh
BACKEND=gpu TASK=translation   QUANT=f16 ./experiment/run_all.sh
```

### 5. Run hardware power validation (optional)

Cross-compile `validation/load.c` with the Android NDK to `/data/local/tmp/carico`, connect the FNIRSI FNB58 USB meter with Samsung *Pause USB Power Delivery* active (as in the README), and run:

```bash
python validation/run_session.py all
```
