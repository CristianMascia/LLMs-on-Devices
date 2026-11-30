"""Run one short generation on the phone and verify all lines required by log_parsers.py.

Usage:
    python experiment/sanity_check.py --model qwen2-0_5b-instruct-q4_k_m.gguf --task summarization [--backend cpu]
"""

import argparse
import re
import sys

from settings import adb, get_backend, get_task, load_settings

REQUIRED_LINES = {
    "prefill timings (prompt eval time)": r"prompt eval time\s+=",
    "generation timings (eval time)": r"(?<!prompt)\s+eval time\s+=",
    "end-to-end latency (total time)": r"total time\s+=",
    "model response (Parsed message)": r"Parsed message: \{",
    "KV cache size (llama_kv_cache)": r"llama_kv_cache:\s+size\s+=",
    "memory breakdown (total = model + context + compute)": r"\d+\s+=\s+\d+\s+\+\s+\d+\s+\+\s+\d+",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="GGUF filename already in remote_dir on the phone")
    parser.add_argument("--task", required=True, choices=["summarization", "translation"])
    parser.add_argument("--backend", default="cpu", choices=["cpu", "i8mm", "gpu"])
    args = parser.parse_args()

    settings = load_settings()
    bcfg = get_backend(args.backend)
    instruction, text, _ = get_task(args.task)
    prompt = f"{instruction}\nText: {text}\nOutput:"

    cmd = (
        f"cd {bcfg['remote_dir']} && chmod +x llama-cli && "
        f"LD_LIBRARY_PATH={bcfg['ld_path']} ./llama-cli -m {args.model} -p '{prompt}' "
        f"-st -v -n 32 -c 512 -t 8 --temp 0 {bcfg['extra_flags']} 2>&1"
    )
    print(f"Running 32-token sanity check [{args.backend}] on {args.model}...")
    log = adb(settings, "shell", cmd, capture_output=True, text=True, errors="ignore").stdout

    missing = []
    for label, pattern in REQUIRED_LINES.items():
        found = re.search(pattern, log) is not None
        print(f"  [{'ok' if found else 'MISSING'}] {label}")
        if not found:
            missing.append(label)
    if missing:
        print("\nLast lines:\n" + "\n".join(log.strip().splitlines()[-15:]))
        sys.exit(1)
    print("\nAll lines found. Ready for RunnerConfig.py.")


if __name__ == "__main__":
    main()
