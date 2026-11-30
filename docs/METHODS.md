# Methods in Detail

This document describes the experimental design, instrumentation, quality evaluation, and statistical analysis for the **Samsung Galaxy S25+** empirical study.

## 1. Device, Backends, and Models

- **Device**: Samsung Galaxy S25+ (Snapdragon 8 Elite, 12 GB RAM, Android 16, unrooted).
- **Inference engine**: `llama.cpp` (`llama-cli`), 8 threads, context window `512`, greedy decoding (`--temp 0`), exactly 100 generated tokens (`-n 100 --ignore-eos` with family-specific EOS stop tokens masked via `--logit-bias <id>-inf`), custom `passthrough.jinja` chat template.
- **Execution backends**:
  - **`cpu`**: baseline Android cross-compiled CPU build (`/data/local/tmp`).
  - **`i8mm`**: ARMv8.6-A `i8mm` + `dotprod` CPU build (`/data/local/tmp/i8mm`).
  - **`gpu`**: Adreno OpenCL GPU build with full layer offload (`-ngl 99`, `/data/local/tmp/gpu`). Screening of all 20 4-bit models (`data/screening/gpu_screening.tsv`) showed severe slowdown on `IQ4_XS` due to missing GPU kernels, so 4-bit GPU experiments evaluate `Q4_K_M` (10 models) alongside feasible `F16` models.
- **Models**: 10 open models spanning 0.5B–9B total parameters — 7 dense (`Qwen2-0.5B`, `Qwen2.5-1.5B`, `Phi-2`, `Qwen2.5-3B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-2-9B`) and 3 Mixture-of-Experts (`OLMoE-1B-7B`, `Granite-4.0-H-Tiny`, `LFM2-8B-A1B`).
- **Quantizations & unquantized baseline**:
  - `Q4_K_M` (block-wise mixed 4-bit) and `IQ4_XS` (importance-matrix codebook 4-bit).
  - Unquantized `F16`: feasibility probing (`experiment/probe_f16.py`, `data/screening/f16_feasibility.tsv`) showed that only the 4 models ≤ 3B (`Qwen2-0.5B`, `Qwen2.5-1.5B`, `Phi-2`, `Qwen2.5-3B`) fit in the 12 GB RAM without OOM on both `cpu` and `gpu`.

## 2. Tasks and Prompting

Two single-turn English-output tasks (`experiment/settings.py`):
1. **Summarization**: summarize a short Wikipedia-style paragraph on the invention of the World Wide Web.
2. **Translation**: translate two Italian sentences from Europarl (`en-it`, train rows 8–9) into English.

Because both tasks produce English output, reference-based BERTScore uses `roberta-large` uniformly across both tasks.

## 3. Experimental Controls

- **Wireless ADB** with physical power controlled either manually or, optionally, through a TP-Link Tapo smart plug (`use_charger` in `config.ini`, `experiment/charger.py`): the phone is recharged to 100% before each 30-run round and unplugged during measurements.
- **Screen awake at manual minimum brightness** (`screen_brightness_mode=0`, `screen_brightness=1`), verified via `dumpsys power` before and after each run.
- **Warm-up and cool-down**: one unmeasured warm-up inference before each round, followed by a 200 s cool-down between consecutive runs.
- **Repetitions**: 30 runs per configuration → 116 configurations × 30 = **3,480 measured runs**.

## 4. Energy Measurement and Hardware Validation

- **Collection**: Android `BatteryManager` companion app (`experiment/companion_app/com.example.batterymanager_utility.apk`, adapted from [S2-group/batterymanager-companion](https://github.com/S2-group/batterymanager-companion) for Android 16 with a null-property crash fix in [eziyoo/batterymanager-companion](https://github.com/eziyoo/batterymanager-companion/tree/fix-battery-property-crash)). It runs as a foreground service and logs current (`µA`), voltage (`mV`), capacity (`%`), and battery temperature (`0.1 °C`) every 100 ms directly to `logcat` (`toCSV False`, avoiding RAM competition with the LLM), alongside `dumpsys battery` snapshots before/after each run.
- **Idle baseline**: 120-minute idle recording in the exact run state (`data/baseline/`, 7,172 samples) yielded **`baseline_current_a = 0.0972 A`** (0.4135 W).
- **Integration** (`experiment/log_parsers.py`): net power $P(t) = \max(0, |I(t)| - 0.0972) \cdot V(t)$ integrated via the trapezoidal rule over the sampling window; `energy_per_token = total_energy_consumption / output_token_count`.
- **Sensor validation** (`validation/`): calibrated against an external **FNIRSI FNB58** USB power meter (~100 Hz) using Samsung USB-PD bypass mode (`adaptive_fast_charging=0`, `super_fast_charging=0`, residual `|I_batt| < 0.05 A`) across controlled CPU step loads (`load.c`). Over 16/21 pure-bypass windows (0.46–5.57 W):
  `P_fnb = 1.0468 · P_int + 0.0248 W`, Pearson `r = 0.9994`, `R² = 0.9988`, Spearman `ρ = 0.9941`.

## 5. Output Quality Evaluation

Because `--ignore-eos` forces 100 tokens, models continue generating trailing filler after completing the summary or translation. Responses are trimmed at the natural end of the answer before quality scoring, with full raw-to-cleaned traceability preserved in `data/quality/response_cleaning_audit.csv`.

1. **BERTScore** (`analysis/quality/bertscore.py`): `roberta-large` F1 against the English gold summary and official Europarl English reference.
2. **G-Eval** (`analysis/quality/llm_judge.py`): faithful implementation of Liu et al. (EMNLP 2023). Unique cleaned responses per task are deduplicated across backends/models/quantizations and graded independently on a 1–5 Likert scale using token log-probabilities (`gpt-4.1`, `temperature=0`, `max_tokens=1`, `logprobs=True`, `top_logprobs=20`):
   $$\text{score} = \frac{\sum_{k=1}^{5} k \cdot p(k)}{\sum_{k=1}^{5} p(k)}, \qquad \text{score}_{[0,1]} = \frac{\text{score} - 1}{4}$$
   - *Summarization*: `Faithfulness`, `Relevance`, `Coherence`, `Conciseness` (explicitly penalizing verbatim copying).
   - *Translation*: `Adequacy`, `Fluency`.
   - `Overall_Quality` is the arithmetic mean of the task's dimensions.

## 6. Statistical Analysis

Implemented in `analysis/stat_tests.py` and `analysis/figures/table*.py`:
- **Normality**: Shapiro-Wilk test on paired differences.
- **Quantization (`Q4_K_M` vs. `IQ4_XS`) and F16 (`Q4_K_M`/`IQ4_XS` vs. `F16`)**: paired Wilcoxon signed-rank tests with matched-pairs rank-biserial correlation `r`.
- **Model comparison**: Friedman omnibus test across models followed by Holm-Bonferroni corrected pairwise Wilcoxon signed-rank tests.
- **Cross-backend output fidelity** (`analysis/figures/compute_rq4_similarity.py`): exact match rate, `chrF`, normalized Levenshtein distance, BERTScore F1, and G-Eval delta vs. baseline `cpu`.
