#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
arm=$1
minimum=6144
if [[ "$arm" == LISSA_ADAPTED ]]; then minimum=16000; fi
if [[ "${PROMPT3_SHARE_GPU:-0}" == 1 ]]; then minimum=16000; fi
exec 7>"$d/$arm.flock"
flock -n 7 || exit 0
if [[ -e "$d/$arm.done" ]]; then exit 0; fi
while :; do
    while IFS=, read -r uuid available; do
        if (( available < minimum )); then continue; fi
        key=$uuid
        if [[ "$arm" == LISSA_ADAPTED ]]; then key="$uuid-lissa"; fi
        if [[ "${PROMPT3_SHARE_GPU:-0}" == 1 ]]; then key="$uuid-shared"; fi
        exec 8>"$d/$key.flock"
        if flock -n 8; then
            now=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( now >= minimum )); then
                echo "$arm GPU $uuid with $now MiB free"
                if [[ "$arm" == LISSA_ADAPTED ]]; then
                    CUDA_VISIBLE_DEVICES="$uuid" "${QWEN_PYTHON:-python}" -Bu "$d/lissa.py"
                else
                    CUDA_VISIBLE_DEVICES="$uuid" .venv_phase5e2/bin/python -Bu "$d/graph_arms.py" "$arm"
                fi
                touch "$d/$arm.done"
                exit 0
            fi
        fi
        exec 8>&-
    done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
    sleep 30
done
