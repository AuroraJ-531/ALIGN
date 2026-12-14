#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
arm=$1
exec 7>"$d/jobs/baseline_$arm.flock"
flock -n 7 || exit 0
[[ ! -f "$d/jobs/baseline_$arm.done" ]] || exit 0
if [[ "$arm" != TFIDF && "$arm" != Qwen7B ]]; then
    while :; do
        IFS=, read -r gpu free < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr | head -1)
        if (( free >= 6144 )); then
            export CUDA_VISIBLE_DEVICES="$gpu"
            echo "$(date -Is) $arm $gpu $free MiB free"
            break
        fi
        sleep 30
    done
fi
.venv_phase5e2/bin/python -Bu "$d/baselines.py" "$arm"
touch "$d/jobs/baseline_$arm.done"
