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


runs = pd.concat(
    [load_runs(task, TARGET_DEVICE).assign(task=task) for task in TARGET_TASKS],
    ignore_index=True,
)
runs = runs[runs["quantization"].isin(["Q4_K_M", "IQ4_XS"])]

rows = []
for col in TARGET_METRICS:
    pivot = runs.pivot_table(
        index=["model", "task", "repetition"], columns="quantization", values=col
    ).dropna()
    diff = pivot["Q4_K_M"] - pivot["IQ4_XS"]
    w, p = stats.shapiro(diff)
    rows.append(
        {"Metric": METRICS[col][0], "N pairs": len(diff), "W": w, "p-value": p}
    )

df_out = pd.DataFrame(rows)
print(df_out.to_string(index=False))

PATH_OUT.mkdir(exist_ok=True)
df_out.to_csv(PATH_OUT / "tabella_2.csv", index=False)

latex = ["\\begin{tabular}{lcc}", "\\hline", "Metric & W & p-value \\\\", "\\hline"]
for r in rows:
    latex.append(f"{r['Metric']} & {r['W']:.4f} & {r['p-value']:.4e} \\\\")
latex += ["\\hline", "\\end{tabular}"]
(PATH_OUT / "tabella_2.tex").write_text("\n".join(latex) + "\n")
