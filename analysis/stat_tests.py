"""Statistical tests from per-run tables in data/runs/:

1. Quantization comparison (Q4_K_M vs IQ4_XS): Shapiro-Wilk + paired Wilcoxon + rank-biserial r.
2. Model comparison across 4-bit models: Friedman omnibus + Holm-corrected pairwise Wilcoxon.
3. Quantized vs unquantized F16 comparison (on the 4 models <= 3B, when F16 runs exist).

Usage:
    python analysis/stat_tests.py --backend cpu --task summarization [--heatmaps]
    python analysis/stat_tests.py --backend all --task all
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "runs"
OUTPUT_DIR = ROOT / "analysis" / "output"

sys.path.insert(0, str(ROOT / "experiment"))
from settings import BACKENDS, TASKS, get_task, task_run_files  # noqa: E402

MODELS = {
    "qwen2-0_5b": "Qwen2-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "phi-2": "Phi-2",
    "qwen2.5-3b": "Qwen2.5-3B", "OLMoE": "OLMoE-1B-7B", "qwen2.5-7b": "Qwen2.5-7B",
    "llama": "Llama-3.1-8B", "gemma": "Gemma-2-9B",
    "granite": "Granite-4.0-H-Tiny", "lfm2": "LFM2-8B-A1B",
}
QUANTS = ["Q4_K_M", "IQ4_XS", "F16"]

METRICS = {
    "generation_decoder_speed": ("Generation Speed", False),
    "total_energy_consumption": ("Energy Consumption", True),
    "peak_memory": ("Memory Usage", True),
    "inference_latency": ("Latency", True),
    "time_to_first_token": ("Time to First Token", True),
    "energy_per_token": ("Energy per Token", True),
}


def load_runs(task, backend):
    prefix = f"{backend}_{get_task(task)[2]}"
    frames = []
    for path in task_run_files(RUNS_DIR, task, backend):
        stem = path.stem[len(prefix):]
        quant = next(q for q in QUANTS if stem.endswith("_" + q))
        key = stem.split("_", 1)[1][: -len(quant) - 1]
        df = pd.read_csv(path)
        df["model"] = MODELS[key]
        df["quantization"] = quant
        df["repetition"] = df["__run_id"].str.rsplit("_", n=1).str[-1].astype(int)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def rank_biserial(diff):
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / (ranks[d > 0].sum() + ranks[d < 0].sum()))


def paired_quant_tests(runs, q_a, q_b):
    sub = runs[runs["quantization"].isin([q_a, q_b])]
    rows = []
    for col, (label, _) in METRICS.items():
        pivot = sub.pivot_table(index=["model", "repetition"], columns="quantization", values=col).dropna()
        if pivot.empty or q_a not in pivot or q_b not in pivot:
            continue
        diff = pivot[q_a] - pivot[q_b]
        w_sw, p_sw = stats.shapiro(diff)
        diff_nz = diff[diff != 0]
        w, p = stats.wilcoxon(diff_nz) if len(diff_nz) else (0.0, 1.0)
        med_a, med_b = pivot[q_a].median(), pivot[q_b].median()
        rows.append({
            "Metric": label,
            "Pairs": len(diff),
            "Shapiro W": round(w_sw, 4),
            "Shapiro p": f"{p_sw:.4e}",
            "Wilcoxon W": w,
            "Wilcoxon p": f"{p:.2e}",
            "Rank-biserial r": round(rank_biserial(diff), 3),
            f"Median {q_a} - {q_b}": round(diff.median(), 4),
            "Relative diff of medians (%)": round(100 * (med_a - med_b) / med_b, 2) if med_b else 0.0,
        })
    return pd.DataFrame(rows)


def model_comparison(runs_4bit, col, lower_is_better):
    present = [m for m in MODELS.values() if m in set(runs_4bit["model"])]
    matrix = runs_4bit.pivot_table(index=["quantization", "repetition"], columns="model", values=col)[present].dropna()
    chi2, p_friedman = stats.friedmanchisquare(*[matrix[m] for m in present])
    mean_ranks = matrix.rank(axis=1, ascending=lower_is_better).mean().sort_values()

    pairs, p_vals, z_scores, r_vals = [], [], [], []
    for m1, m2 in itertools.combinations(present, 2):
        diffs = np.array(matrix[m1]) - np.array(matrix[m2])
        n_eff = int(np.sum(diffs != 0))
        s, p = stats.wilcoxon(diffs[diffs != 0]) if n_eff else (0.0, 1.0)
        if n_eff:
            mu = n_eff * (n_eff + 1) / 4
            sigma = np.sqrt(n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24)
            z = (s - mu) / sigma
        else:
            z = 0.0
        pairs.append((m1, m2))
        p_vals.append(p)
        z_scores.append(z)
        r_vals.append(rank_biserial(diffs))

    reject, p_holm, _, _ = multipletests(p_vals, alpha=0.05, method="holm")
    pairwise = pd.DataFrame({
        "model_a": [a for a, _ in pairs], "model_b": [b for _, b in pairs],
        "z": z_scores, "rank_biserial_r": r_vals,
        "p_raw": p_vals, "p_holm": p_holm, "significant": reject,
    })

    lookup = {frozenset((a, b)): (p, z) for a, b, p, z in zip(pairwise.model_a, pairwise.model_b, p_holm, z_scores)}
    ranked = mean_ranks.index.tolist()
    summary = []
    for i, model in enumerate(ranked):
        row = {"Rank": i + 1, "Model": model, "Mean Rank": round(mean_ranks[model], 2)}
        if i < len(ranked) - 1:
            p, z = lookup[frozenset((model, ranked[i + 1]))]
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            row.update({"vs. next": ranked[i + 1], "Z": round(z, 2), "Holm p": f"{p:.2e}", "Sig.": sig})
        summary.append(row)
    return chi2, p_friedman, pd.DataFrame(summary), pairwise


def save_heatmap(pairwise, models, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    mat = pd.DataFrame(1.0, index=models, columns=models)
    for a, b, p in zip(pairwise.model_a, pairwise.model_b, pairwise.p_holm):
        mat.loc[a, b] = mat.loc[b, a] = p
    mask = np.triu(np.ones_like(mat, dtype=bool))
    plt.figure(figsize=(10, 8))
    sns.heatmap(mat, annot=True, fmt=".1e", cmap="Reds_r", vmin=0, vmax=0.05, mask=mask,
                linewidths=0.5, linecolor="gray", cbar=False)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def run_pair(backend, task, heatmaps=False):
    out_dir = OUTPUT_DIR / f"{backend}_{task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(task, backend)
    runs_4bit = runs[runs["quantization"].isin(["Q4_K_M", "IQ4_XS"])]
    print(f"=== {backend} / {task} ({len(runs)} runs) ===")

    if {"Q4_K_M", "IQ4_XS"}.issubset(set(runs["quantization"])):
        qdf = paired_quant_tests(runs, "Q4_K_M", "IQ4_XS")
        qdf.to_csv(out_dir / "quantization_tests.csv", index=False)
        print("  Saved quantization_tests.csv (Q4_K_M vs IQ4_XS)")

    if "F16" in set(runs["quantization"]):
        for q4 in ["Q4_K_M", "IQ4_XS"]:
            if q4 in set(runs["quantization"]):
                fdf = paired_quant_tests(runs, q4, "F16")
                fdf.to_csv(out_dir / f"f16_vs_{q4}.csv", index=False)
                print(f"  Saved f16_vs_{q4}.csv")

    friedman_rows = []
    for col, (label, lower_is_better) in METRICS.items():
        chi2, p, summary, pairwise = model_comparison(runs_4bit, col, lower_is_better)
        friedman_rows.append({"Metric": label, "Friedman chi2": round(chi2, 2), "p": f"{p:.4e}"})
        summary.to_csv(out_dir / f"model_ranking_{col}.csv", index=False)
        pairwise.to_csv(out_dir / f"model_pairwise_{col}.csv", index=False)
        if heatmaps:
            models = [m for m in MODELS.values() if m in set(runs_4bit["model"])]
            save_heatmap(pairwise, models, f"{backend} {task} — {label}", out_dir / f"wilcoxon_holm_{col}.png")

    pd.DataFrame(friedman_rows).to_csv(out_dir / "friedman_tests.csv", index=False)
    print(f"  Saved Friedman + pairwise tables to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="all", choices=[*sorted(BACKENDS), "all"])
    parser.add_argument("--task", default="all", choices=[*sorted(TASKS), "all"])
    parser.add_argument("--heatmaps", action="store_true")
    args = parser.parse_args()

    backends = sorted(BACKENDS) if args.backend == "all" else [args.backend]
    tasks = sorted(TASKS) if args.task == "all" else [args.task]
    for backend in backends:
        for task in tasks:
            run_pair(backend, task, heatmaps=args.heatmaps)


if __name__ == "__main__":
    main()
