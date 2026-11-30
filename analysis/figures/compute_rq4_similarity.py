"""Compute cross-backend output similarity (exact match, chrF, edit distance, BERTScore, G-Eval delta)."""

from pathlib import Path

import pandas as pd
from bert_score import score
from rapidfuzz.distance import Levenshtein
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent

DENSE = ["qwen2-0_5b", "qwen2.5-1.5b", "phi-2", "qwen2.5-3b", "qwen2.5-7b", "llama"]

audit = pd.read_csv(ROOT / "data" / "quality" / "response_cleaning_audit.csv")
audit = audit[~audit["model"].str.endswith("_F16")]
clean = {(r["device"], r["task"], r["model"]): str(r["cleaned_response"]).strip() for _, r in audit.iterrows()}

rows = []
for (device, task, model), text in clean.items():
    if device == "cpu":
        continue
    if device == "gpu" and not (model.endswith("_Q4_K_M") and model.removesuffix("_Q4_K_M") in DENSE):
        continue
    rows.append(dict(device=device, task=task, model=model, cpu=clean[("cpu", task, model)], other=text))
df = pd.DataFrame(rows)

chrf = CHRF()
df["exact"] = (df["cpu"] == df["other"]).astype(int)
df["chrF"] = [chrf.sentence_score(o, [c]).score / 100 for c, o in zip(df["cpu"], df["other"])]
df["edit_dist"] = [Levenshtein.normalized_distance(c, o) for c, o in zip(df["cpu"], df["other"])]
_, _, f1 = score(df["other"].tolist(), df["cpu"].tolist(), lang="en", model_type="roberta-large", rescale_with_baseline=False, nthreads=1)
df["bertscore_f1"] = f1.tolist()

geval = pd.read_csv(ROOT / "data" / "quality" / "llm_judge_summary.csv").rename(columns={"Model": "model"})
geval = geval[["device", "task", "model", "Overall_Quality"]]
cpu_geval = geval[geval["device"] == "cpu"].rename(columns={"Overall_Quality": "geval_cpu"}).drop(columns="device")
df = df.merge(geval.rename(columns={"Overall_Quality": "geval_backend"}), on=["device", "task", "model"], validate="1:1")
df = df.merge(cpu_geval, on=["task", "model"], validate="m:1")
df = df.rename(columns={"cpu": "cpu_clean_response", "other": "backend_clean_response"})
df.to_csv(DIR / "similarity_pairs.csv", index=False)
print(f"Saved: {DIR / 'similarity_pairs.csv'} ({len(df)} pairs)")
