from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
plt.rcParams["font.family"] = "serif"

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_figures"
PATH_OUT.mkdir(parents=True, exist_ok=True)

NAMES = {
    "qwen2-0_5b": "Qwen2-0.5B",
    "granite": "Granite4.0-H-Tiny",
    "OLMoE": "OLMoE-6.9B",
    "lfm2": "LFM2-8B-A1B",
    "qwen2.5-1.5b": "Qwen2.5-1.5B",
    "phi-2": "Phi-2-2.8B",
    "qwen2.5-3b": "Qwen2.5-3B",
    "qwen2.5-7b": "Qwen2.5-7.6B",
    "llama": "Llama3.1-8B",
    "gemma": "Gemma2-9B",
}
MODELS = list(NAMES.values())
COLS = [("chrF", "chrF vs. CPU"), ("bertscore_f1", "BERTScore F1 vs. CPU")]
SERIES = [
    ("i8mm", "Q4_K_M", "#1f77b4", "o", "i8mm Q4_K_M"),
    ("i8mm", "IQ4_XS", "#aec7e8", "o", "i8mm IQ4_XS"),
    ("gpu", "Q4_K_M", "#2ca02c", "s", "GPU Q4_K_M"),
]
TASKS = [("summarization", "Summarization"), ("translation", "Translation")]

df = pd.read_csv(DIR / "similarity_pairs.csv")
df["quant"] = df["model"].str.extract(r"_(Q4_K_M|IQ4_XS)$")[0]
df["name"] = df["model"].str.replace(r"_(Q4_K_M|IQ4_XS)$", "", regex=True).map(NAMES)
assert df["name"].notna().all()
df = df.set_index(["task", "device", "quant", "name"])

fig, axes = plt.subplots(2, len(COLS), figsize=(10, 8), sharex=True, sharey=True)
ypos = np.arange(len(MODELS))[::-1]

for r, (task, task_label) in enumerate(TASKS):
    for c, (col, title) in enumerate(COLS):
        ax = axes[r, c]
        for device, quant, color, marker, label in SERIES:
            ax.scatter(
                [df[col].get((task, device, quant, m), np.nan) for m in MODELS],
                ypos,
                color=color,
                marker=marker,
                s=60,
                label=label,
                zorder=3,
                edgecolor="black",
                linewidth=0.4,
            )
        ax.axvline(1, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0.6, 1.02)
        ax.set_yticks(ypos, MODELS, fontsize=11)
        ax.grid(linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)
        if r == 0:
            ax.set_title(title, fontsize=13)
        if c == 0:
            ax.set_ylabel(task_label, fontsize=13)

h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=len(SERIES), frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(PATH_OUT / "figure_rq4_similarity_major.pdf", bbox_inches="tight")
