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
    QUANTS[0]: {"prefill": "#3C64B1", "generation": "#A9BBDD"},
    QUANTS[1]: {"prefill": "#D97B30", "generation": "#FDCBA8"},
}


for task in TARGET_TASKS:
    fig, ax = plt.subplots(figsize=(6, 6))

    df_pivot = df[df["task"] == task].pivot(
        index="model_name",
        columns="quant",
        values=[
            "prefill_latency",
            "generation_latency",
            "inference_latency",
            "inference_latency_IQR",
        ],
    )
    df_pivot = df_pivot.reindex(index=MODELS)

    xx = []

    for pos_q, quant in enumerate(QUANTS):
        pre = df_pivot["prefill_latency"][quant].values
        gen = df_pivot["generation_latency"][quant].values
        tot = df_pivot["inference_latency"][quant].values
        tot_err = df_pivot["inference_latency_IQR"][quant].values

        x = [pos * STEP + pos_q * SPACE_Q for pos in range(len(MODELS))]

        if pos_q == 0:
            xx = [p + SPACE_Q / 2 for p in x]

        edge = color_map[quant]["prefill"]
        ax.bar(
            x,
            pre,
            label=f"Prefill {quant}",
            width=W,
            color=color_map[quant]["prefill"],
            edgecolor=edge,
            linewidth=0.5,
        )
        ax.bar(
            x,
            gen,
            bottom=pre,
            label=f"Generation {quant}",
            width=W,
            color=color_map[quant]["generation"],
            edgecolor=edge,
            linewidth=0.5,
        )
        ax.errorbar(x, tot, yerr=tot_err, fmt="none", ecolor="black", capsize=3, lw=1)

    ax.set_xticks(xx, MODELS, rotation=45, ha="right", fontsize=16)
    ax.set_xlim(-STEP, (len(MODELS)) * STEP)
    ax.set_ylim(0, 30)
    ax.set_ylabel("Latency (s)", fontsize=16)
    ax.legend(loc="upper left", fontsize=16, edgecolor="#CCCCCC", fancybox=False)

    fig.tight_layout(pad=0)
    fig.savefig(
        PATH_OUT / f"figure_6_{task}_major.pdf", bbox_inches="tight", pad_inches=0
    )
