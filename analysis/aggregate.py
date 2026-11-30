"""Aggregate per-run CSV tables into one summary row per configuration (medians + IQRs)
and merge quality scores (BERTScore and G-Eval).

Outputs CSV files only: data/aggregated/<backend>_<task>_final_results.csv

Usage:
    python analysis/aggregate.py --backend cpu --task summarization
    python analysis/aggregate.py --backend all --task all
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
QUALITY_DIR = DATA_DIR / "quality"
OUTPUT_DIR = DATA_DIR / "aggregated"

sys.path.insert(0, str(ROOT / "experiment"))
from settings import BACKENDS, MODEL_LABELS, TASKS, get_task, task_run_files  # noqa: E402

COLS_TO_MEDIAN = [
    "input_token_count", "output_token_count", "total_token_count",
    "prompt_prefill_speed", "generation_decoder_speed",
    "prefill_latency", "generation_latency", "inference_latency", "time_to_first_token",
    "avg_current", "avg_voltage", "avg_power", "total_energy_consumption", "energy_per_token",
    "average_temperature",
    "peak_memory", "model_weight", "KV_cache", "context_RAM", "compute_RAM",
]

COLS_TO_IQR = [
    "prompt_prefill_speed", "generation_decoder_speed",
    "prefill_latency", "generation_latency", "inference_latency", "time_to_first_token",
    "avg_power", "total_energy_consumption", "energy_per_token",
]


def aggregate_one(df, run_key):
    row = df[COLS_TO_MEDIAN].median().astype(object)
    iqr = df[COLS_TO_IQR].quantile(0.75) - df[COLS_TO_IQR].quantile(0.25)
    for col in COLS_TO_IQR:
        row[col] = f"{row[col]:.2f} (IQR {iqr[col]:.2f})"
    row["model_name"] = MODEL_LABELS[df["model_file"].iloc[0]]
    row["run_key"] = run_key
    row["battery_usage"] = (df["max_battery_capacity"].max() - df["min_battery_capacity"].min()) / len(df)
    return row


def run_pair(backend, task):
    prefix = f"{backend}_{get_task(task)[2]}"
    rows = []
    for path in task_run_files(RUNS_DIR, task, backend):
        df = pd.read_csv(path)
        run_key = path.stem[len(prefix):].split("_", 1)[1]
        rows.append(aggregate_one(df, run_key))

    idx = COLS_TO_MEDIAN.index("energy_per_token") + 1
    cols = ["model_name", "run_key"] + COLS_TO_MEDIAN[:idx] + ["battery_usage"] + COLS_TO_MEDIAN[idx:]
    final_df = pd.DataFrame(rows)[cols]

    bert_path = QUALITY_DIR / f"{prefix}bertscore_scores.csv"
    bert = pd.read_csv(bert_path)
    final_df["Final_BERTscore"] = final_df["run_key"].map(dict(zip(bert["model"], bert["BERT_F1"])))

    judge_path = QUALITY_DIR / f"{prefix}llm_judge_scores.csv"
    judge = pd.read_csv(judge_path)
    final_df["Overall_G-Eval"] = final_df["run_key"].map(dict(zip(judge["Model"], judge["Overall_Quality"])))
    missing = final_df[final_df[["Final_BERTscore", "Overall_G-Eval"]].isna().any(axis=1)]["run_key"].tolist()
    if missing:
        raise ValueError(f"{backend} {task}: no quality scores for {missing}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"{prefix}final_results.csv"
    final_df.to_csv(out, index=False)
    print(f"Saved: {out} ({len(final_df)} configs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="all", choices=[*sorted(BACKENDS), "all"])
    parser.add_argument("--task", default="all", choices=[*sorted(TASKS), "all"])
    args = parser.parse_args()

    backends = sorted(BACKENDS) if args.backend == "all" else [args.backend]
    tasks = sorted(TASKS) if args.task == "all" else [args.task]
    for backend in backends:
        for task in tasks:
            run_pair(backend, task)


if __name__ == "__main__":
    main()
