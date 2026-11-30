"""Re-derive the published run tables from data/raw/<backend>_<task>.zip and verify exact match.

Usage:
    python analysis/reparse_raw_logs.py --backend cpu --task summarization
    python analysis/reparse_raw_logs.py --backend all --task all
"""

import argparse
import csv
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment"))
from log_parsers import parse_run  # noqa: E402
from settings import BACKENDS, TASKS, task_run_files  # noqa: E402

PAPER_BASELINE_CURRENT_A = 0.0972  # measured on Galaxy S25+ (data/baseline/)
RAW_DIR = ROOT / "data" / "raw"
RUNS_DIR = ROOT / "data" / "runs"
TOLERANCE = 1e-4


def matches(published, parsed):
    if isinstance(parsed, str):
        return published.strip() == parsed.strip()
    return abs(float(published) - float(parsed)) <= TOLERANCE


def check_pair(backend, task):
    zip_path = RAW_DIR / f"{backend}_{task}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing raw archive: {zip_path}")

    checked, mismatches, missing_responses = 0, [], 0
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(tmp)
        raw_root = Path(tmp)

        for table in task_run_files(RUNS_DIR, task, backend):
            with open(table, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                parsed = parse_run(raw_root / table.stem / row["__run_id"], PAPER_BASELINE_CURRENT_A, log=lambda *_: None)
                for col, val in parsed.items():
                    if col == "model_response":
                        missing_responses += not matches(row[col], val)
                    elif not matches(row[col], val):
                        mismatches.append((table.stem, row["__run_id"], col, row[col], val))
                checked += 1
            print(f"  {table.stem:<44} {len(rows)} runs ok")
    return checked, mismatches, missing_responses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="all", choices=[*sorted(BACKENDS), "all"])
    parser.add_argument("--task", default="all", choices=[*sorted(TASKS), "all"])
    args = parser.parse_args()

    backends = sorted(BACKENDS) if args.backend == "all" else [args.backend]
    tasks = sorted(TASKS) if args.task == "all" else [args.task]

    total_checked, all_mismatches, total_missing = 0, [], 0
    for backend in backends:
        for task in tasks:
            print(f"=== {backend} / {task} ===")
            c, m, miss = check_pair(backend, task)
            total_checked += c
            all_mismatches.extend(m)
            total_missing += miss

    print(f"\nTotal: {total_checked} runs checked, {len(all_mismatches)} numeric mismatches, {total_missing} unparsed responses")
    for item in all_mismatches[:20]:
        print("  MISMATCH:", item)
    sys.exit(1 if all_mismatches else 0)


if __name__ == "__main__":
    main()
