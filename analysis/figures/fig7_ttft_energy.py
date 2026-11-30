from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
plt.rcParams["font.family"] = "serif"

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_figures"
PATH_OUT.mkdir(parents=True, exist_ok=True)

TARGET_DEVICE = "cpu"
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
W = 0.8
SPACE = 0.7
SPACE_Q = W * 1.1
STEP = 2 * SPACE_Q + SPACE


color_map = {
    QUANTS[0]: {"bar": "#B3B3FF", "line": "#0000FF", "marker": "o"},
    QUANTS[1]: {"bar": "#FFB3B3", "line": "#FF0000", "marker": "s"},
}


for task in TARGET_TASKS:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax_e = ax.twinx()

    df_pivot = df[df["task"] == task].pivot(
        index="model_name",
        columns="quant",
        values=["time_to_first_token", "energy_per_token"],
    )
    df_pivot = df_pivot.reindex(index=MODELS)

    xx = []

    for pos_q, quant in enumerate(QUANTS):
        ttft = df_pivot["time_to_first_token"][quant].values
        ept = df_pivot["energy_per_token"][quant].values

        x = [pos * STEP + pos_q * SPACE_Q for pos in range(len(MODELS))]
        xc = [pos * STEP + SPACE_Q / 2 for pos in range(len(MODELS))]

        if pos_q == 0:
            xx = xc

        ax.bar(
            x,
            ttft,
            label=f"{quant} (Time)",
            width=W,
            color=color_map[quant]["bar"],
        )
        ax_e.plot(
            xc,
            ept,
            label=f"{quant} (Energy)",
            color=color_map[quant]["line"],
            marker=color_map[quant]["marker"],
            markersize=8,
            linewidth=2,
        )

    ax.set_xticks(xx, MODELS, rotation=45, ha="right", fontsize=16)
    ax.set_xlim(-STEP, (len(MODELS)) * STEP)
    ax.set_ylabel("Time to First Token (s)", fontsize=16)
    ax_e.set_ylabel("Energy per Token (Joules)", fontsize=16)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax_e.set_ylim(0, ax_e.get_ylim()[1] * 1.25)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_e.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=16,
        edgecolor="#CCCCCC",
        fancybox=False,
    )

    fig.tight_layout(pad=0)
    fig.savefig(
        PATH_OUT / f"figure_7_{task}_major.pdf", bbox_inches="tight", pad_inches=0
    )
