import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_tables"

sys.path.insert(0, str(ROOT / "analysis"))
from stat_tests import METRICS, load_runs, model_comparison

TARGET_DEVICE = "cpu"
TARGET_TASKS = ["summarization", "translation"]
TARGET_METRICS = [
    "generation_decoder_speed",
    "total_energy_consumption",
    "peak_memory",
    "inference_latency",
    "time_to_first_token",
]
MODELS = [
    ("Qwen2-0.5B", "Qwen2-0.5B"),
    ("Qwen2.5-1.5B", "Qwen2.5-1.5B"),
    ("Phi-2", "Phi-2"),
    ("Qwen2.5-3B", "Qwen2.5-3B"),
    ("OLMoE-1B-7B", "OLMoE-1B-7B"),
    ("Granite-4.0-H-Tiny", "Granite-4.0-H-Tiny"),
    ("Qwen2.5-7B", "Qwen2.5-7B"),
    ("Llama-3.1-8B", "Meta-Llama-3.1-8B"),
    ("LFM2-8B-A1B", "LFM2-8B-A1B"),
    ("Gemma-2-9B", "Gemma-2-9B"),
]
assert {m for m, _ in MODELS} == set(load_runs(TARGET_TASKS[0], TARGET_DEVICE)["model"])


# blocchi del Friedman: (task, quantizzazione, ripetizione), 2 x 2 x 30 = 120
frames = []
for k, task in enumerate(TARGET_TASKS):
    df = load_runs(task, TARGET_DEVICE).query("quantization in ['Q4_K_M', 'IQ4_XS']")
    df["repetition"] = df["repetition"] + k * 1000
    frames.append(df)
runs = pd.concat(frames, ignore_index=True)

chi2 = {}
pval = {}
rank = {}
for col in TARGET_METRICS:
    c, p, summary, _ = model_comparison(runs, col, METRICS[col][1])
    chi2[col] = c
    pval[col] = p
    rank[col] = summary.set_index("Model")["Mean Rank"]

df_out = pd.DataFrame(
    {METRICS[c][0]: [chi2[c], pval[c]] + [rank[c][m] for m, _ in MODELS] for c in TARGET_METRICS},
    index=["Friedman chi2", "Global p-value"] + [m for m, _ in MODELS],
)
print(df_out.to_string())

PATH_OUT.mkdir(exist_ok=True)
df_out.to_csv(PATH_OUT / "tabella_4.csv")


def rev(x):
    return f"\\rev{{{x}}}"


header = " & ".join(
    f"\\textcolor{{white}}{{\\textbf{{{h}}}}}"
    for h in ["Model", "Generation", "Energy", "Memory", "Latency", "TTFT"]
)
latex = [
    "\\begin{table*}[t]",
    "\\centering",
    "\\caption{"
    + rev("Friedman Test (Omnibus) \\& Pairwise Wilcoxon signed-rank Test (Holm--Bonferroni corrected) for Model Comparisons over both tasks.")
    + "}",
    "\\label{tab:friedman_results}",
    "\\small",
    "\\renewcommand{\\arraystretch}{1.3}",
    "\\begin{tabular}{lccccc}",
    "\\hline",
    "\\rowcolor{charcoal}",
    header + " \\\\",
    "\\hline",
    "Friedman $\\chi^2$ & " + " & ".join(rev(f"{chi2[c]:.2f}") for c in TARGET_METRICS) + " \\\\",
    "\\rowcolor{lightgray!40}",
    "Global p-value & " + " & ".join(rev(f"{pval[c]:.4e}") for c in TARGET_METRICS) + " \\\\",
    "\\hline",
]
for i, (m, label) in enumerate(MODELS):
    if i % 2 == 1:
        latex.append("\\rowcolor{lightgray!40}")
    latex.append(label + " & " + " & ".join(rev(f"{rank[c][m]:.2f}") for c in TARGET_METRICS) + " \\\\")
latex += ["\\hline", "\\end{tabular}", "\\end{table*}"]
(PATH_OUT / "tabella_4.tex").write_text("\n".join(latex) + "\n")
