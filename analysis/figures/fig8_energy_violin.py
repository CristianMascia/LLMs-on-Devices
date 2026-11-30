import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
plt.rcParams["font.family"] = "serif"

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_figures"
PATH_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiment"))
from settings import MODEL_LABELS

TARGET_DEVICE = "cpu"
TARGET_TASKS = ["summarization", "translation"]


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
QUANTS = ["Q4_K_M", "IQ4_XS"]


runs = pd.concat(
    [
        pd.read_csv(f)
        for task in TARGET_TASKS
        for f in sorted((ROOT / "data/runs").glob(f"{TARGET_DEVICE}_{task}_*.csv"))
    ],
    ignore_index=True,
)
runs["model_name"] = runs["model_file"].map(MODEL_LABELS)
runs = runs[~runs["model_name"].str.endswith("-F16")]
runs[["model", "quant"]] = runs["model_name"].str.rsplit("-", n=1, expand=True)
assert set(MODELS) == set(runs["model"])

fig, ax = plt.subplots(figsize=(8, 5))

sns.violinplot(
    data=runs,
    x="model",
    y="total_energy_consumption",
    hue="quant",
    order=MODELS,
    hue_order=QUANTS,
    split=True,
    density_norm="width",
    linewidth=0.8,
    ax=ax,
)

ax.set_xticks(range(len(MODELS)), MODELS, rotation=45, ha="right", fontsize=16)
ax.set_xlabel("")
ax.set_ylabel("Total Energy Consumption", fontsize=16)
ax.legend(
    title="Quantization",
    loc="upper left",
    fontsize=14,
    title_fontsize=14,
    edgecolor="#CCCCCC",
    fancybox=False,
)

fig.tight_layout(pad=0)
fig.savefig(PATH_OUT / "figure_8_all_major.pdf", bbox_inches="tight", pad_inches=0)
