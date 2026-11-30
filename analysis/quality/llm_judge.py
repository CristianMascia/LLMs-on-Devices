"""G-Eval (Liu et al., EMNLP 2023) LLM-as-a-judge for summarization and translation.

Deduplicates cleaned responses per task across all backends/models/quantizations,
evaluates each unique response independently on a 1-5 Likert scale using token
log-probabilities (expected score = sum(k * p(k)) / sum(p(k)), linearly rescaled
to [0, 1] as (score - 1) / 4), and computes Overall_Quality as the mean of the
task's dimensions.

Supports both the OpenAI Batch API (`prepare` + `parse`) and direct API calls (`run`).

Usage:
    # Batch API (50% cheaper, recommended)
    python analysis/quality/llm_judge.py prepare --out-dir data/quality/geval_batch
    # ... submit data/quality/geval_batch/geval_input.jsonl to OpenAI Batch API -> geval_output.jsonl ...
    python analysis/quality/llm_judge.py parse --output data/quality/geval_batch/geval_output.jsonl --map data/quality/geval_batch/geval_map.json

    # Direct API (runs immediately, requires OPENAI_API_KEY)
    python analysis/quality/llm_judge.py run
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

QUALITY_DIR = Path(__file__).resolve().parents[2] / "data" / "quality"
DEFAULT_MODEL = "gpt-4.1"
SCORE_TOKENS = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

SUMMARIZATION_SOURCE = (
    "The World Wide Web (WWW) was invented by British scientist Tim Berners-Lee "
    "in 1989. He was working at CERN, the European Organization for Nuclear "
    "Research, near Geneva, Switzerland. Berners-Lee created the Web to meet "
    "the demand for automatic information-sharing between scientists in "
    "universities and institutes around the world."
)

TRANSLATION_SOURCE = (
    "Come avrà letto sui giornali o sentito alla televisione, in Sri Lanka si sono "
    "verificati numerosi assassinii ed esplosioni di ordigni. Una delle vittime più "
    "recenti è stato Kumar Ponnambalam, che qualche mese fa era venuto in visita qui "
    "al Parlamento europeo."
)

TRANSLATION_REFERENCE = (
    "You will be aware from the press and television that there have been a number of bomb explosions "
    "and killings in Sri Lanka. One of the people assassinated very recently in Sri Lanka was "
    "Mr Kumar Ponnambalam, who had visited the European Parliament just a few months ago."
)

TASKS = {
    "summarization": {
        "source": SUMMARIZATION_SOURCE,
        "reference": None,
        "label": "summary",
        "metrics": {
            "Faithfulness": (
                "Factual alignment between the summary and the source text.",
                [
                    "Extract all claims, dates, and entities in the candidate summary.",
                    "Verify each claim against the source text.",
                    "Penalize contradictions or hallucinated details not supported by the source.",
                ],
                "1 = major hallucinations or contradictions; 2 = several unsupported claims; "
                "3 = mostly faithful with minor unsupported additions; 4 = faithful with negligible imprecision; "
                "5 = completely faithful to the source.",
            ),
            "Relevance": (
                "Selection of the core information from the source text.",
                [
                    "Identify the key facts in the source (Tim Berners-Lee, WWW, 1989, CERN, global information-sharing for scientists).",
                    "Check how many of these core facts appear in the summary.",
                    "Penalize missing key facts or focus on irrelevant details.",
                ],
                "1 = misses the main topic; 2 = captures only fragments; "
                "3 = captures the main idea but omits key facts; 4 = covers almost all core facts; "
                "5 = captures all core information cleanly.",
            ),
            "Coherence": (
                "Grammaticality, structure, and natural English flow.",
                [
                    "Read the summary for logical progression and grammatical correctness.",
                    "Check for repetition loops, cut-off sentences, or broken syntax.",
                ],
                "1 = incoherent or broken text; 2 = severe grammar or repetition issues; "
                "3 = understandable but awkward or disjointed; 4 = clear and well-formed; "
                "5 = crisp, natural, publication-quality English.",
            ),
            "Conciseness": (
                "True abstractive compression rather than copying the source text.",
                [
                    "Compare the candidate wording and length against the source text.",
                    "Penalize verbatim or near-verbatim copying (deleting only a few words).",
                    "Reward genuine synthesis that conveys the full meaning in fewer words using new phrasing.",
                ],
                "1 = verbatim or near-verbatim copy of the source (>80% overlap) or unusable; "
                "2 = lazy edit keeping the original sentence structure; 3 = moderate compression with partial paraphrasing; "
                "4 = concise summary with clear synthesis; 5 = tight, high-compression abstractive summary.",
            ),
        },
    },
    "translation": {
        "source": TRANSLATION_SOURCE,
        "reference": TRANSLATION_REFERENCE,
        "label": "Italian-to-English translation",
        "metrics": {
            "Adequacy": (
                "How accurately the translation preserves the full meaning of the Italian source.",
                [
                    "Check all source units: press/TV awareness, numerous assassinations and bomb/ordnance explosions in Sri Lanka, Kumar Ponnambalam as a recent victim, his visit to the European Parliament a few months ago.",
                    "Penalize omissions, additions not in the source, and mistranslations that alter meaning, tense, or modality.",
                    "Treat the reference translation as one valid example, not the only acceptable wording.",
                ],
                "1 = wrong or unrelated meaning; 2 = major omissions or mistranslations; "
                "3 = conveys the gist with noticeable inaccuracies; 4 = accurate with minor nuances lost; "
                "5 = preserves the complete meaning faithfully.",
            ),
            "Fluency": (
                "Grammaticality, idiom, and naturalness of the English output.",
                [
                    "Read the translation as standalone English.",
                    "Check for grammar errors, awkward Italian calques, untranslated words, or repetition loops.",
                ],
                "1 = ungrammatical or unreadable; 2 = heavy errors or untranslated fragments; "
                "3 = understandable but unnatural phrasing; 4 = natural English with minor stiffness; "
                "5 = fluent, natural, native-like English.",
            ),
        },
    },
}


def build_messages(task, metric_name, candidate):
    cfg = TASKS[task]
    definition, steps, anchors = cfg["metrics"][metric_name]
    steps_text = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    system = (
        f"You are an expert evaluator grading an AI-generated {cfg['label']} on {metric_name}.\n\n"
        f"Criterion: {definition}\n\n"
        f"Evaluation Steps:\n{steps_text}\n\n"
        f"Scale (1 to 5): {anchors}\n\n"
        "Respond with a single integer from 1 to 5 and nothing else."
    )
    user = f"Source Text:\n{cfg['source']}\n\n"
    if cfg["reference"]:
        user += f"Reference Translation:\n{cfg['reference']}\n\n"
    user += f"Candidate:\n{candidate}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def request_body(model, task, metric_name, candidate):
    return {
        "model": model,
        "messages": build_messages(task, metric_name, candidate),
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
    }


def geval_score(top_logprobs, rescale_01=True):
    """Expected 1-5 score from token top_logprobs, optionally rescaled to [0, 1]."""
    probs = {k: 0.0 for k in range(1, 6)}
    for entry in top_logprobs:
        tok = entry["token"].strip() if isinstance(entry, dict) else entry.token.strip()
        lp = entry["logprob"] if isinstance(entry, dict) else entry.logprob
        if tok in SCORE_TOKENS:
            probs[SCORE_TOKENS[tok]] += math.exp(lp)
    total = sum(probs.values())
    if total == 0.0:
        raise ValueError(f"No score tokens (1-5) found in top_logprobs: {top_logprobs[:5]}")
    if total < 0.5:
        print(f"Warning: low probability mass on 1-5 tokens ({total:.3f})")
    expected = sum(k * p for k, p in probs.items()) / total
    return (expected - 1.0) / 4.0 if rescale_01 else expected


def load_unique_items(quality_dir):
    """Collect and deduplicate responses per task from *_evaluated_responses.csv."""
    files = sorted(quality_dir.glob("*_evaluated_responses.csv"))
    if not files:
        raise FileNotFoundError(f"No *_evaluated_responses.csv found in {quality_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    items = {}
    for task in sorted(TASKS):
        sub = df[df["task"] == task]
        for idx, (response, grp) in enumerate(sub.groupby("response", sort=False)):
            item_id = f"{task}_{idx:03d}"
            members = [{"device": r["device"], "model": r["model"]} for _, r in grp.iterrows()]
            items[item_id] = {"task": task, "response": response, "members": members}
    return items


def save_scores(items, raw_scores, quality_dir):
    """Expand deduplicated item scores to per-(device, task) CSVs and a combined summary."""
    rows = []
    for item_id, item in items.items():
        task = item["task"]
        metrics = list(TASKS[task]["metrics"])
        scores = {m: round(raw_scores[(item_id, m)], 4) for m in metrics}
        overall = round(sum(scores.values()) / len(scores), 4)
        for member in item["members"]:
            rows.append({
                "device": member["device"],
                "task": task,
                "Model": member["model"],
                **scores,
                "Overall_Quality": overall,
            })

    summary = pd.DataFrame(rows)
    for (device, task), grp in summary.groupby(["device", "task"], sort=True):
        cols = ["Model", *TASKS[task]["metrics"], "Overall_Quality"]
        out = quality_dir / f"{device}_{task}_llm_judge_scores.csv"
        grp[cols].sort_values("Overall_Quality", ascending=False).to_csv(out, index=False)
        print(f"Saved: {out} ({len(grp)} models)")

    all_metrics = [m for t in TASKS.values() for m in t["metrics"]]
    summary_cols = ["device", "task", "Model", *all_metrics, "Overall_Quality"]
    summary_path = quality_dir / "llm_judge_summary.csv"
    summary.reindex(columns=summary_cols).to_csv(summary_path, index=False)
    print(f"Saved: {summary_path} ({len(summary)} rows)")


def cmd_prepare(args):
    items = load_unique_items(args.quality_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "geval_input.jsonl"
    map_path = args.out_dir / "geval_map.json"

    n = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for item_id, item in items.items():
            for metric in TASKS[item["task"]]["metrics"]:
                req = {
                    "custom_id": f"{item_id}__{metric}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": request_body(args.model, item["task"], metric, item["response"]),
                }
                f.write(json.dumps(req, ensure_ascii=False) + "\n")
                n += 1

    map_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {n} requests ({len(items)} unique responses) -> {jsonl_path}")
    print(f"Map saved -> {map_path}")


def cmd_parse(args):
    items = json.loads(args.map.read_text(encoding="utf-8"))
    raw_scores = {}
    with open(args.output, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record.get("error") or record["response"]["status_code"] != 200:
                raise RuntimeError(f"Failed request {record['custom_id']}: {record.get('error')}")
            item_id, metric = record["custom_id"].split("__", 1)
            top_lp = record["response"]["body"]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            raw_scores[(item_id, metric)] = geval_score(top_lp, rescale_01=args.scale == "0-1")

    save_scores(items, raw_scores, args.quality_dir)


def cmd_run(args):
    from openai import OpenAI

    client = OpenAI()
    items = load_unique_items(args.quality_dir)
    raw_scores = {}
    total = sum(len(TASKS[it["task"]]["metrics"]) for it in items.values())
    done = 0

    for item_id, item in items.items():
        for metric in TASKS[item["task"]]["metrics"]:
            resp = client.chat.completions.create(**request_body(args.model, item["task"], metric, item["response"]))
            top_lp = resp.choices[0].logprobs.content[0].top_logprobs
            raw_scores[(item_id, metric)] = geval_score(top_lp, rescale_01=args.scale == "0-1")
            done += 1
            print(f"[{done}/{total}] {item_id} {metric}: {raw_scores[(item_id, metric)]:.4f}")

    save_scores(items, raw_scores, args.quality_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quality-dir", type=Path, default=QUALITY_DIR)
    parser.add_argument("--scale", choices=["0-1", "1-5"], default="0-1", help="output score scale (default: 0-1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="write OpenAI Batch API JSONL and deduplication map")
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--model", default=DEFAULT_MODEL)

    p_parse = sub.add_parser("parse", help="parse Batch API output JSONL into CSV score tables")
    p_parse.add_argument("--output", type=Path, required=True, help="Batch API output JSONL")
    p_parse.add_argument("--map", type=Path, required=True, help="geval_map.json from prepare")

    p_run = sub.add_parser("run", help="call the OpenAI API directly and write CSV score tables")
    p_run.add_argument("--model", default=DEFAULT_MODEL)

    args = parser.parse_args()
    {"prepare": cmd_prepare, "parse": cmd_parse, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
