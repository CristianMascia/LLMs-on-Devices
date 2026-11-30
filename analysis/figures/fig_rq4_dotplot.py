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

TARGET_COL = [
    ("prompt_prefill_speed", "Prefill speed"),
    ("generation_decoder_speed", "Generation speed"),
    ("inference_latency", "Latency"),
    ("total_energy_consumption", "Total energy"),
]
MODELS = [
    "Qwen2-0.5B",
    "Granite4.0-H-Tiny",
    "OLMoE-6.9B",
    "LFM2-8B-A1B",
    "Qwen2.5-1.5B",
    "Phi-2-2.8B",
    "Qwen2.5-3B",
    "Qwen2.5-7.6B",
    "Llama3.1-8B",
    "Gemma2-9B",
]
GPU_MODELS = [
    "Qwen2-0.5B",
    "Qwen2.5-1.5B",
    "Phi-2-2.8B",
    "Qwen2.5-3B",
    "Qwen2.5-7.6B",
    "Llama3.1-8B",
]
SERIES = [
    ("i8mm", "Q4_K_M", "#1f77b4", "o", "i8mm Q4_K_M"),
    ("i8mm", "IQ4_XS", "#aec7e8", "o", "i8mm IQ4_XS"),
    ("gpu", "Q4_K_M", "#2ca02c", "s", "GPU Q4_K_M"),
]
XTICKS = [0.25, 0.5, 1, 2, 4, 8]


df = pd.read_csv(DIR / "data_figures.csv")
df = df[df["quant"].isin(["Q4_K_M", "IQ4_XS"])]
df = df[df["task"] == "all"].set_index(["device", "quant", "model_name"])


def ratio(device, quant, model, col):
    if device == "gpu" and model not in GPU_MODELS:
        return np.nan
    return df.loc[(device, quant, model), col] / df.loc[("cpu", quant, model), col]


fig, axes = plt.subplots(1, len(TARGET_COL), figsize=(14, 4.5), sharey=True)
ypos = np.arange(len(MODELS))[::-1]

for ax, (col, title) in zip(axes, TARGET_COL):
    for device, quant, color, marker, label in SERIES:
        ax.scatter(
            [ratio(device, quant, m, col) for m in MODELS],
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
    ax.set_xscale("log")
    ax.set_xticks(XTICKS, [str(t) for t in XTICKS])
    ax.minorticks_off()
    ax.set_xlim(XTICKS[0] * 0.8, XTICKS[-1] * 1.1)
    ax.set_xlabel("Ratio vs. CPU baseline", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_yticks(ypos, MODELS, fontsize=11)
    ax.grid(linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)

h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=len(SERIES), frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(PATH_OUT / "figure_rq4_dotplot_major.pdf", bbox_inches="tight")
