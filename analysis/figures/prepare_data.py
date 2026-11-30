import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "experiment"))
from settings import MODEL_LABELS

df_g = pd.DataFrame(
    columns=[  # pyright: ignore[reportArgumentType]
        "device",
        "model_name",
        "quant",
        "task",
        "prompt_prefill_speed",
        "prompt_prefill_speed_IQR",
        "generation_decoder_speed",
        "generation_decoder_speed_IQR",
        "prefill_latency",
        "prefill_latency_IQR",
        "generation_latency",
        "generation_latency_IQR",
        "inference_latency",
        "inference_latency_IQR",
        "time_to_first_token",
        "time_to_first_token_IQR",
        "energy_per_token",
        "energy_per_token_IQR",
        "total_energy_consumption",
        "total_energy_consumption_IQR",
    ]
)


for device in ["cpu", "i8mm", "gpu"]:
    for task in ["summarization", "translation"]:
        df = pd.read_csv(ROOT / f"data/aggregated/{device}_{task}_final_results.csv")

        for index in df.index:
            row = df.loc[index,]
            model_name_tmp = row["model_name"]

            if "-Q4_K_M" in model_name_tmp:
                quant = "Q4_K_M"
            elif "-IQ4_XS" in model_name_tmp:
                quant = "IQ4_XS"
            elif "-F16" in model_name_tmp:
                quant = "F16"
            else:
                raise ValueError(f"Unknown quantization in {model_name_tmp}")

            model_name = model_name_tmp.replace("-" + quant, "").strip()

            row_add = {
                "device": device,
                "model_name": model_name,
                "quant": quant,
                "task": task,
            }

            for c in [
                "prompt_prefill_speed",
                "generation_decoder_speed",
                "prefill_latency",
                "generation_latency",
                "inference_latency",
                "time_to_first_token",
                "energy_per_token",
                "total_energy_consumption",
            ]:
                row_add[c + "_IQR"] = float(re.search(r"IQR ([\d.]+)", row[c]).group(1))
                row_add[c] = float(row[c].split(" ")[0])

            df_g.loc[len(df_g)] = row_add


COLS = [
    "prompt_prefill_speed",
    "generation_decoder_speed",
    "prefill_latency",
    "generation_latency",
    "inference_latency",
    "time_to_first_token",
    "energy_per_token",
    "total_energy_consumption",
]

for device in ["cpu", "i8mm", "gpu"]:
    files = sorted(
        f
        for task in ["summarization", "translation"]
        for f in (ROOT / "data/runs").glob(f"{device}_{task}_*.csv")
    )
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    runs["model_name"] = runs["model_file"].map(MODEL_LABELS)
    runs[["model", "quant"]] = runs["model_name"].str.rsplit("-", n=1, expand=True)

    for (model, quant), g in runs.groupby(["model", "quant"]):
        row_add = {"device": device, "model_name": model, "quant": quant, "task": "all"}
        for c in COLS:
            row_add[c] = g[c].median()
            row_add[c + "_IQR"] = g[c].quantile(0.75) - g[c].quantile(0.25)
        df_g.loc[len(df_g)] = row_add

df_g.to_csv(Path(__file__).resolve().parent / "data_figures.csv", index=False)
