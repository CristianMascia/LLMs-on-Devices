from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.use("Agg")
plt.rcParams["font.family"] = "serif"

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_figures"
PATH_OUT.mkdir(parents=True, exist_ok=True)

TARGET_DEVICE = "cpu"
TARGET_TASKS = ["summarization", "translation"]
QUALITY_CSV = ROOT / "data" / "quality" / "llm_judge_summary.csv"
QUALITY_COL = "Overall_Quality"
QUALITY_LABEL = "G-Eval Score"

MODEL_KEYS = {
    "gemma": "Gemma2-9B",
    "llama": "Llama3.1-8B",
    "lfm2": "LFM2-8B-A1B",
    "qwen2.5-7b": "Qwen2.5-7.6B",
    "granite": "Granite4.0-H-Tiny",
    "OLMoE": "OLMoE-6.9B",
    "qwen2.5-3b": "Qwen2.5-3B",
    "phi-2": "Phi-2-2.8B",
    "qwen2.5-1.5b": "Qwen2.5-1.5B",
    "qwen2-0_5b": "Qwen2-0.5B",
}
MODELS = list(MODEL_KEYS.values())
QUANTS = ["Q4_K_M", "IQ4_XS"]

color_map = {
    "Gemma2-9B": "#d62728",
    "Llama3.1-8B": "#1f77b4",
    "LFM2-8B-A1B": "#ff7f0e",
    "Qwen2.5-7.6B": "#2ca02c",
    "Granite4.0-H-Tiny": "#9467bd",
    "OLMoE-6.9B": "#8c564b",
    "Qwen2.5-3B": "#e377c2",
    "Phi-2-2.8B": "#7f7f7f",
    "Qwen2.5-1.5B": "#bcbd22",
    "Qwen2-0.5B": "#17becf",
}
assert set(MODELS) == set(color_map)


dyn = pd.read_csv(DIR / "data_figures.csv")
dyn = dyn[(dyn["device"] == TARGET_DEVICE) & (dyn["task"] == "all") & (dyn["quant"].isin(QUANTS))]
dyn = dyn.set_index(["model_name", "quant"])

size = pd.read_csv(ROOT / f"data/aggregated/{TARGET_DEVICE}_summarization_final_results.csv")
size[["model_name", "quant"]] = size["model_name"].str.rsplit("-", n=1, expand=True)
size = size[size["quant"].isin(QUANTS)].set_index(["model_name", "quant"])["model_weight"] / 1000

qual = pd.read_csv(QUALITY_CSV)
qual = qual[(qual["device"] == TARGET_DEVICE) & (~qual["Model"].str.endswith("_F16"))]
qual[["key", "quant"]] = qual["Model"].str.extract(r"^(.+)_(Q4_K_M|IQ4_XS)$")
qual["model_name"] = qual["key"].map(MODEL_KEYS)
assert qual["model_name"].notna().all()
qual = qual.set_index(["task", "model_name", "quant"])[QUALITY_COL]


E = "Total Energy Consumption (Joules)"
S = "Generation Speed (tokens/s)"
Z = "Model Size (GB)"
PANELS = [
    ("total_energy_consumption", None, E, QUALITY_LABEL, "(a) Energy vs. Quality"),
    ("total_energy_consumption", "generation_decoder_speed", E, S, "(b) Energy vs. Speed"),
    ("generation_decoder_speed", None, S, QUALITY_LABEL, "(c) Speed vs. Quality"),
    ("size_gb", None, Z, QUALITY_LABEL, "(d) Size vs. Quality"),
]


def value(col, model, quant, task):
    if col is None:
        return qual[(task, model, quant)]
    if col == "size_gb":
        return size[(model, quant)]
    return dyn.loc[(model, quant), col]


quant_handles = [
    Line2D([0], [0], marker="x", linestyle="None", color="gray", markersize=7, markeredgewidth=2, label="IQ4_XS"),
    Line2D([0], [0], marker="s", linestyle="None", color="gray", alpha=0.6, markersize=9, label="Q4_K_M"),
]
model_handles = [
    Line2D([0], [0], marker="o", linestyle="None", color=color_map[m], markersize=7, label=m)
    for m in MODELS
]

for task in TARGET_TASKS:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    for ax, (xcol, ycol, xlabel, ylabel, title) in zip(axes.ravel(), PANELS):
        xmax = ymax = 0
        for model in MODELS:
            xs = [value(xcol, model, q, task) for q in QUANTS]
            ys = [value(ycol, model, q, task) for q in QUANTS]
            xmax, ymax = max(xmax, *xs), max(ymax, *ys)
            c = color_map[model]
            ax.plot(xs, ys, color=c, linewidth=4, alpha=0.4, zorder=1)
            ax.scatter(xs[0], ys[0], marker="s", s=170, color=c, alpha=0.6, zorder=2)
            ax.scatter(xs[1], ys[1], marker="x", s=90, linewidths=2.5, color=c, alpha=0.9, zorder=3)
        ax.set_xlim(-0.08 * xmax, 1.12 * xmax)
        if ycol is None:
            ax.set_ylim(-0.1, 1.1)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            ax.set_ylim(-0.08 * ymax, 1.12 * ymax)
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.grid(True, alpha=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, y=-0.3, fontsize=14)

    fig.legend(
        handles=quant_handles, title="Quantization", loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11, title_fontsize=12
    )
    fig.legend(
        handles=model_handles, title="Model", loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=False, fontsize=11, title_fontsize=12
    )

    fig.tight_layout(h_pad=3, rect=(0, 0, 1, 0.88))
    fig.savefig(PATH_OUT / f"figure_9_{task}_major.pdf", bbox_inches="tight")
