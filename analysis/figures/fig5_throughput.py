from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_figures"
PATH_OUT.mkdir(parents=True, exist_ok=True)

TARGET_DEVICE = "cpu"
TARGET_COL = [
    ("prompt_prefill_speed", "Prefill Speed (tokens/s)"),
    ("generation_decoder_speed", "Generation Speed (tokens/s)"),
]
TARGET_TASKS = ["all"]

df = pd.read_csv(DIR / "data_figures.csv")
df = df[df["quant"].isin(["Q4_K_M", "IQ4_XS"])]
df = df[df["device"] == TARGET_DEVICE]

MODELS = [
    "Qwen2-0.5B",  # 0.5B
    "Granite4.0-H-Tiny",  # ~1B attivi
    "OLMoE-6.9B",  # 1.3B attivi
    "LFM2-8B-A1B",  # ~1.5B attivi
    "Qwen2.5-1.5B",  # 1.5B
    "Phi-2-2.8B",  # 2.8B
    "Qwen2.5-3B",  # 3.1B
    "Qwen2.5-7.6B",  # 7.6B
    "Llama3.1-8B",  # 8.0B
    "Gemma2-9B",  # 9.2B
]
assert set(MODELS) == set(df["model_name"])

QUANTS = df["quant"].unique()
W = 0.6
SPACE = 0.3
SPACE_Q = W / 2

color_map = {
    TARGET_COL[0][0]: {QUANTS[0]: "#8080FF", QUANTS[1]: "#CCCCFF", "edge": "#0000FF"},
    TARGET_COL[1][0]: {QUANTS[0]: "#FFBB77", QUANTS[1]: "#FFE5CC", "edge": "#FF8000"},
}

for task in TARGET_TASKS:
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))

    for ax_row, (col, col_label) in enumerate(TARGET_COL):
        ax = axes[ax_row]
        df_plot = df[(df["task"] == task)]

        df_pivot = df_plot.pivot(
            index="model_name", columns="quant", values=[col, f"{col}_IQR"]
        )

        df_pivot = df_pivot.reindex(index=MODELS)

        xx = []

        for pos_q, quant in enumerate(QUANTS):
            y = df_pivot[col][quant].values
            y_err = df_pivot[f"{col}_IQR"][quant].values

            x = [
                pos * (W + SPACE + W / 2) + pos_q * SPACE_Q
                for pos in range(len(MODELS))
            ]

            if pos_q == 0:
                xx = [p + SPACE_Q / 2 for p in x]

            ax.bar(
                x,
                y,
                label=quant,
                width=W,
                yerr=y_err,
                capsize=3,
                color=color_map[col][quant],
                edgecolor=color_map[col]["edge"],
                ecolor=color_map[col]["edge"],
            )

        ax.set_xticks(xx, MODELS, rotation=45, ha="right", fontsize=12)

        ax.set_ylabel(col_label, fontsize=14)

        ax.grid(axis="y", linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        PATH_OUT / f"figure_5_{task}_major.pdf", bbox_inches="tight", pad_inches=0
    )
