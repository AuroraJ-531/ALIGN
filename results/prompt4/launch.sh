#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt4
job=$1
exec 7>"$d/$job.flock"
flock -n 7 || exit 0
if [[ -e "$d/$job.done" ]]; then exit 0; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
while :; do
    while IFS=, read -r uuid free; do
        minimum=6144
        key=$uuid
        if [[ "${PROMPT4_DIAGNOSTIC_SHARE:-0}" == 1 && ("$job" == counterfactual || "$job" == reference || "$job" == archived_controls) ]]; then
            minimum=12000
            key="$uuid-diagnostic"
        fi
        if [[ "${PROMPT4_TRAIN_SHARE:-0}" == 1 && "$job" == unconditioned_k1 ]]; then
            minimum=16000
            key="$uuid-shared-training"
        fi
        if (( free < minimum )); then continue; fi
        exec 8>"$d/$key.flock"
        if flock -n 8; then
            mem=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( mem >= minimum )); then
                echo "$(date -Is) $job $uuid $mem MiB free"
                if [[ "$job" == counterfactual ]]; then
                    CUDA_VISIBLE_DEVICES="$uuid" .venv_phase5e2/bin/python -Bu "$d/counterfactual.py"
                else
                    CUDA_VISIBLE_DEVICES="$uuid" .venv_phase5e2/bin/python -Bu "$d/run_prompt4.py" "$job"
                fi
                touch "$d/$job.done"
                exit 0
            fi
        fi
        exec 8>&-
    done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
    sleep 30
done
