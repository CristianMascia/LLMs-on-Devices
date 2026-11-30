#!/usr/bin/env bash
# Run all models for a (BACKEND, TASK, QUANT) combination sequentially.
# Usage:
#   BACKEND=cpu  TASK=summarization QUANT=4bit ./experiment/run_all.sh
#   BACKEND=i8mm TASK=translation   QUANT=4bit ./experiment/run_all.sh
#   BACKEND=gpu  TASK=summarization QUANT=q4   ./experiment/run_all.sh
#   BACKEND=cpu  TASK=summarization QUANT=f16  ./experiment/run_all.sh
set -euo pipefail

: "${BACKEND:?BACKEND must be set (cpu, i8mm, or gpu)}"
: "${TASK:?TASK must be set (summarization or translation)}"
QUANT="${QUANT:-4bit}"
DEBUG="${DEBUG:-0}"
RUNNER="${RUNNER:-../experiment-runner/experiment-runner/}"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

Q4_MODELS=(
    gemma-2-9b-it-Q4_K_M.gguf
    LFM2-8B-A1B-Q4_K_M.gguf
    Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
    qwen2.5-7b-instruct-q4_k_m.gguf
    granite-4.0-h-tiny-Q4_K_M.gguf
    OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf
    qwen2.5-3b-instruct-q4_k_m.gguf
    phi-2.Q4_K_M.gguf
    qwen2.5-1.5b-instruct-q4_k_m.gguf
    qwen2-0_5b-instruct-q4_k_m.gguf
)

IQ4_MODELS=(
    gemma-2-9b-it-IQ4_XS.gguf
    LFM2-8B-A1B-IQ4_XS.gguf
    Meta-Llama-3.1-8B-Instruct-IQ4_XS.gguf
    Qwen2.5-7B-Instruct-IQ4_XS.gguf
    granite-4.0-h-tiny-IQ4_XS.gguf
    OLMoE-1B-7B-0125-Instruct-i1-IQ4_XS.gguf
    Qwen2.5-3B-Instruct-IQ4_XS.gguf
    Phi-2-iq4_xs.gguf
    Qwen2.5-1.5B-Instruct-IQ4_XS.gguf
    Qwen2-0.5b-instruct-iq4_xs.gguf
)

# Only the 4 models <= 3B fit in memory in F16 on Galaxy S25+ (12 GB RAM)
F16_MODELS=(
    qwen2-0_5b-instruct-f16.gguf
    qwen2.5-1.5b-instruct-f16.gguf
    phi-2.f16.gguf
    qwen2.5-3b-instruct-f16.gguf
)

case "$QUANT" in
    4bit) MODELS=("${Q4_MODELS[@]}" "${IQ4_MODELS[@]}") ;;
    q4)   MODELS=("${Q4_MODELS[@]}") ;;
    iq4)  MODELS=("${IQ4_MODELS[@]}") ;;
    f16)  MODELS=("${F16_MODELS[@]}") ;;
    *)    echo "Unknown QUANT=$QUANT (expected 4bit, q4, iq4, or f16)" >&2; exit 1 ;;
esac

for m in "${MODELS[@]}"; do
    id=$(python3 -c 'import sys; sys.path.insert(0, "experiment"); from settings import MODEL_RUN_IDS; print(MODEL_RUN_IDS[sys.argv[1]])' "$m")
    out_dir="experiment/results/${BACKEND}_${TASK}_${id}"
    if [ -f "$out_dir/run_table.csv" ] && ! grep -q ',TODO,' "$out_dir/run_table.csv"; then
        echo "=== SKIP (complete): $out_dir ==="
        continue
    fi
    if [ -e "$out_dir" ]; then
        echo "ERROR: incomplete folder $out_dir — move or remove it before re-running" >&2
        exit 1
    fi
    echo "=== $BACKEND | $TASK | $m ==="
    BACKEND="$BACKEND" TASK="$TASK" MODEL="$m" DEBUG="$DEBUG" python3 "$RUNNER" experiment/RunnerConfig.py
done
