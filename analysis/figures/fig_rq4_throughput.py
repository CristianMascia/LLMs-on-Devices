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

NAME = "throughput"
TARGET_COL = [
    ("prompt_prefill_speed", "Prefill Speed"),
    ("generation_decoder_speed", "Generation Speed"),
]
UNIT = "tokens/s"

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
    ("cpu", "Q4_K_M", "#7f7f7f"),
    ("cpu", "IQ4_XS", "#c7c7c7"),
    ("i8mm", "Q4_K_M", "#1f77b4"),
    ("i8mm", "IQ4_XS", "#aec7e8"),
    ("gpu", "Q4_K_M", "#2ca02c"),
]
W = 0.18
SPACE = 0.4


df = pd.read_csv(DIR / "data_figures.csv")
df = df[df["quant"].isin(["Q4_K_M", "IQ4_XS"])]
df = df[df["task"] == "all"].set_index(["device", "quant", "model_name"])


def value(device, quant, model, col):
    if device == "gpu" and model not in GPU_MODELS:
        return np.nan
    return df.loc[(device, quant, model), col]


for mode in ["ratio", "absolute"]:
    series = SERIES if mode == "absolute" else SERIES[2:]
    step = len(series) * W + SPACE
    fig, axes = plt.subplots(len(TARGET_COL), 1, figsize=(9, 4 * len(TARGET_COL)), squeeze=False)

    for ax_row, (col, col_label) in enumerate(TARGET_COL):
        ax = axes[ax_row, 0]
        for k, (device, quant, color) in enumerate(series):
            y = [value(device, quant, m, col) for m in MODELS]
            err = None
            if mode == "ratio":
                y = [v / value("cpu", quant, m, col) for v, m in zip(y, MODELS)]
            else:
                err = [value(device, quant, m, col + "_IQR") for m in MODELS]
            ax.bar(
                [p * step + k * W for p in range(len(MODELS))],
                y,
                width=W,
                yerr=err,
                capsize=2,
                color=color,
                label=f"{device.upper() if device == 'gpu' else device} {quant}",
            )
        xx = [p * step + (len(series) - 1) * W / 2 for p in range(len(MODELS))]
        if ax_row == len(TARGET_COL) - 1:
            ax.set_xticks(xx, MODELS, rotation=45, ha="right", fontsize=12)
        else:
            ax.set_xticks(xx, [])
        if mode == "ratio":
            ax.axhline(1, color="black", linestyle="--", linewidth=1)
            ax.set_ylabel(f"{col_label} vs. CPU (x)", fontsize=13)
        else:
            ax.set_ylabel(f"{col_label} ({UNIT})", fontsize=13)
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)

    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(series), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PATH_OUT / f"figure_rq4_{NAME}_{mode}_major.pdf", bbox_inches="tight")
