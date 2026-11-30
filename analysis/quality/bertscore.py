"""Reference-based quality: BERTScore (roberta-large) against English gold references.

Input:  data/quality/<backend>_<task>_evaluated_responses.csv
Output: data/quality/<backend>_<task>_bertscore_scores.csv

Usage:
    python analysis/quality/bertscore.py --backend cpu --task summarization
    python analysis/quality/bertscore.py --backend all --task all
"""

import argparse
from pathlib import Path

import pandas as pd
from bert_score import score

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "quality"
MODEL_TYPE = "roberta-large"
BACKENDS = ["cpu", "i8mm", "gpu"]

REFERENCES = {
    "summarization": (
        "The World Wide Web was created by Tim Berners-Lee in 1989 at CERN to enable efficient "
        "information sharing among researchers, later evolving into a global information platform."
    ),
    "translation": (
        "You will be aware from the press and television that there have been a number of bomb explosions "
        "and killings in Sri Lanka. One of the people assassinated very recently in Sri Lanka was "
        "Mr Kumar Ponnambalam, who had visited the European Parliament just a few months ago."
    ),
}


def score_pair(backend, task):
    in_path = DATA_DIR / f"{backend}_{task}_evaluated_responses.csv"
    out_path = DATA_DIR / f"{backend}_{task}_bertscore_scores.csv"
    df = pd.read_csv(in_path)
    candidates = df["response"].tolist()
    refs = [REFERENCES[task]] * len(candidates)

    p, r, f1 = score(candidates, refs, lang="en", model_type=MODEL_TYPE, rescale_with_baseline=False, nthreads=1, verbose=False)
    df["BERT_Precision"] = p.tolist()
    df["BERT_Recall"] = r.tolist()
    df["BERT_F1"] = f1.tolist()
    df["Final_Summary_Quality"] = df["BERT_F1"]

    out_df = df[["model", "BERT_Precision", "BERT_Recall", "BERT_F1", "Final_Summary_Quality"]].sort_values("BERT_F1", ascending=False)
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(out_df)} configs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="all", choices=[*BACKENDS, "all"])
    parser.add_argument("--task", default="all", choices=[*sorted(REFERENCES), "all"])
    args = parser.parse_args()

    backends = BACKENDS if args.backend == "all" else [args.backend]
    tasks = sorted(REFERENCES) if args.task == "all" else [args.task]
    for backend in backends:
        for task in tasks:
            score_pair(backend, task)


if __name__ == "__main__":
    main()
