"""Probe which unquantized F16 models fit in RAM and generate on CPU and OpenCL GPU.

Each F16 GGUF is pushed once, tested with a 32-token generation on each requested backend,
and removed from the phone before moving to the next model.

Usage:
    python experiment/probe_f16.py --model-dir ~/llm_on_device/models --out data/screening/f16_feasibility.tsv
"""

import argparse
import re
import time
from pathlib import Path

from settings import adb, get_backend, get_task, load_settings

F16_MODELS = [
    "qwen2-0_5b-instruct-f16.gguf",
    "qwen2.5-1.5b-instruct-f16.gguf",
    "phi-2.f16.gguf",
    "qwen2.5-3b-instruct-f16.gguf",
    "OLMoE-1B-7B-0125-Instruct-F16.gguf",
    "granite-4.0-h-tiny-F16.gguf",
    "qwen2.5-7b-instruct-f16.gguf",
    "Meta-Llama-3.1-8B-Instruct-F16.gguf",
    "LFM2-8B-A1B-F16.gguf",
    "gemma-2-9b-it-F16.gguf",
]


def run_probe(settings, model, backend, prompt):
    bcfg = get_backend(backend)
    cmd = (
        f"cd {bcfg['remote_dir']} && LD_LIBRARY_PATH={bcfg['ld_path']} ./llama-cli "
        f"-m {model} -p '{prompt}' -st -v {bcfg['extra_flags']} -n 32 -c 512 -t 8 --temp 0 2>&1"
    )
    t0 = time.time()
    res = adb(settings, "shell", cmd, capture_output=True, text=True, errors="ignore")
    return res.returncode, res.stdout, time.time() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--models", nargs="+", default=F16_MODELS)
    parser.add_argument("--backends", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    parser.add_argument("--task", default="summarization", choices=["summarization", "translation"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    settings = load_settings()
    instruction, text, _ = get_task(args.task)
    prompt = f"{instruction}\nText: {text}\nOutput:"

    for backend in args.backends:
        rdir = get_backend(backend)["remote_dir"]
        if adb(settings, "shell", f"[ -f {rdir}/llama-cli ]").returncode != 0:
            raise RuntimeError(f"{rdir}/llama-cli missing on phone")

    rows = []
    for model in args.models:
        local = args.model_dir.expanduser() / model
        if not local.is_file():
            raise FileNotFoundError(local)
        copies = " ".join(f"{get_backend(b)['remote_dir']}/{model}" for b in args.backends)
        adb(settings, "shell", f"rm -f {copies}", check=True)

        current = None
        for backend in args.backends:
            rdir = get_backend(backend)["remote_dir"]
            if current is None:
                adb(settings, "push", str(local), f"{rdir}/", check=True)
            else:
                adb(settings, "shell", f"mv {current}/{model} {rdir}/", check=True)
            current = rdir
            rc, log, secs = run_probe(settings, model, backend, prompt)
            has_msg = re.search(r"Parsed message: (\{.*\})", log) is not None
            has_eval = re.search(r"(?<!prompt)\s+eval time\s+=", log) is not None
            ok = rc == 0 and has_msg and has_eval
            rows.append((model, backend, int(ok)))
            print(f"{model:40s} {backend:4s} {'OK' if ok else 'FAIL'} (rc={rc}, {secs:.0f}s)")
        adb(settings, "shell", f"rm -f {copies}", check=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for model, backend, ok in rows:
            f.write(f"{model}\t{backend}\t{ok}\n")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
