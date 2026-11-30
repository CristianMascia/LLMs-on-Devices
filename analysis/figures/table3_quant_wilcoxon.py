import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_tables"

sys.path.insert(0, str(ROOT / "analysis"))
from stat_tests import METRICS, load_runs

TARGET_DEVICE = "cpu"
TARGET_TASKS = ["summarization", "translation"]
TARGET_METRICS = [
    "generation_decoder_speed",
    "total_energy_consumption",
    "peak_memory",
    "inference_latency",
    "time_to_first_token",
]
OLD_MODELS = [
    "Qwen2-0.5B",
    "Qwen2.5-1.5B",
    "Phi-2",
    "Qwen2.5-3B",
    "OLMoE-1B-7B",
    "Qwen2.5-7B",
    "Llama-3.1-8B",
    "Gemma-2-9B",
]


runs = pd.concat(
    [load_runs(task, TARGET_DEVICE).assign(task=task) for task in TARGET_TASKS],
    ignore_index=True,
)
runs = runs[runs["quantization"].isin(["Q4_K_M", "IQ4_XS"])]


def wilcoxon_table(runs):
    rows = []
    for col in TARGET_METRICS:
        label, lower_is_better = METRICS[col]
        pivot = runs.pivot_table(
            index=["model", "task", "repetition"], columns="quantization", values=col
        ).dropna()
        diff = pivot["Q4_K_M"] - pivot["IQ4_XS"]
        w, p = stats.wilcoxon(diff[diff != 0])
        q4_better = (diff.median() < 0) == lower_is_better
        rows.append(
            {
                "Metric": label,
                "N pairs": len(diff),
                "W": w,
                "p-value": p,
                "Winner": "Q4_K_M" if q4_better else "IQ4_XS",
            }
        )
    return pd.DataFrame(rows)


df_all = wilcoxon_table(runs)
df_old = wilcoxon_table(runs[runs["model"].isin(OLD_MODELS)])
print("10 modelli")
print(df_all.to_string(index=False))
print("8 modelli del paper")
print(df_old.to_string(index=False))

PATH_OUT.mkdir(exist_ok=True)
df_all.to_csv(PATH_OUT / "tabella_3.csv", index=False)

latex = [
    "\\begin{tabular}{lccc}",
    "\\hline",
    "Metric & W & p-value & Winner \\\\",
    "\\hline",
]
for _, r in df_all.iterrows():
    latex.append(
        f"{r['Metric']} & {r['W']:.0f} & {r['p-value']:.2e} & {r['Winner'].replace('_', chr(92) + '_')} \\\\"
    )
latex += ["\\hline", "\\end{tabular}"]
(PATH_OUT / "tabella_3.tex").write_text("\n".join(latex) + "\n")
