#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt2
exec 7>"$d/train_queue.flock"
flock 7
printf '%s\n' "$$" > "$d/train_queue.pid"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ ! -f "$d/vectors_train_dev.done" ]]; then
    echo "START vectors_train_dev $(date -Is)"
    bash "$d/gpu.sh" 17000 .venv_qwen/bin/python -Bu "$d/features.py" train dev
    touch "$d/vectors_train_dev.done"
    echo "DONE vectors_train_dev $(date -Is)"
fi
if [[ ! -f "$d/graph_fit.done" ]]; then
    echo "START graph_fit $(date -Is)"
    bash "$d/gpu.sh" 6144 .venv_phase5e2/bin/python -Bu "$d/heads.py" fit
    touch "$d/graph_fit.done"
    echo "DONE graph_fit $(date -Is)"
fi
