from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from adjustText import adjust_text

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
TASKS = [("summarization", "Summarization"), ("translation", "Translation")]
SERIES = [
    ("i8mm", "Q4_K_M", "#1f77b4", "o", "i8mm Q4_K_M", "i8mm Q4"),
    ("i8mm", "IQ4_XS", "#aec7e8", "o", "i8mm IQ4_XS", "i8mm IQ4"),
    ("gpu", "Q4_K_M", "#2ca02c", "s", "GPU Q4_K_M", "GPU"),
]
THRESHOLD = 0.15

df = pd.read_csv(DIR / "similarity_pairs.csv")
df["quant"] = df["model"].str.extract(r"_(Q4_K_M|IQ4_XS)$")[0]
df["name"] = df["model"].str.replace(r"_(Q4_K_M|IQ4_XS)$", "", regex=True).map(NAMES)
assert df["name"].notna().all()

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
for ax, (task, title) in zip(axes, TASKS):
    t = df[df["task"] == task]
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1, zorder=1)
    ax.fill_between([0, 1], [-THRESHOLD, 1 - THRESHOLD], [THRESHOLD, 1 + THRESHOLD], color="gray", alpha=0.12, zorder=0)
    texts = []
    for device, quant, color, marker, label, tag in SERIES:
        s = t[(t["device"] == device) & (t["quant"] == quant)]
        ax.scatter(
            s["geval_cpu"],
            s["geval_backend"],
            color=color,
            marker=marker,
            s=70,
            label=label,
            zorder=3,
            edgecolor="black",
            linewidth=0.4,
        )
        far = s[(s["geval_backend"] - s["geval_cpu"]).abs() >= THRESHOLD]
        for _, r in far.iterrows():
            texts.append(ax.text(r["geval_cpu"], r["geval_backend"], f"{r['name']} ({tag})", fontsize=9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("G-Eval, CPU", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    adjust_text(
        texts,
        ax=ax,
        x=t["geval_cpu"].values,
        y=t["geval_backend"].values,
        expand=(2.0, 2.4),
        force_text=(1.0, 1.2),
        force_static=(0.8, 0.8),
        max_move=(80, 80),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
    )
axes[0].set_ylabel("G-Eval, backend", fontsize=12)

h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=len(SERIES), frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(PATH_OUT / "figure_rq4_geval_major.pdf", bbox_inches="tight")
