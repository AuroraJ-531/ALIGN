#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt5
py=.venv_phase5e2/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cmd=$1
case "$cmd" in
cpu)
    for task in alerts groups; do
        if [[ ! -f "$d/$task.done" ]]; then
            "$py" -Bu "$d/prompt5.py" "$task"
            touch "$d/$task.done"
        fi
    done
    ;;
fit)
    condition=$2
    seed=$3
    gpu=$4
    tag="${condition}_${seed}"
    exec 7>"$d/$tag.flock"
    flock -n 7 || exit 0
    [[ ! -f "$d/$tag.done" ]] || exit 0
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 6144 )) || exit 75
    echo "$(date -Is) $tag GPU $gpu $free MiB free"
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -Bu "$d/prompt5.py" fit "$condition" "$seed"
    touch "$d/$tag.done"
    ;;
controller)
    exec 8>"$d/controller.flock"
    flock -n 8 || exit 0
    declare -A launched=() gpu_by_tag=() failures=()
    while :; do
        pending=0
        active=0
        for seed in 20261020 20261021 20261022; do
          for condition in real swap uniform; do
            tag="${condition}_${seed}"
            if [[ -f "$d/$tag.done" ]]; then
                unset 'launched[$tag]' 'gpu_by_tag[$tag]'
                continue
            fi
            pending=1
            if [[ -n "${launched[$tag]:-}" ]]; then
                if kill -0 "${launched[$tag]}" 2>/dev/null; then active=1; continue; fi
                code=0
                wait "${launched[$tag]}" || code=$?
                unset 'launched[$tag]' 'gpu_by_tag[$tag]'
                if (( code!=75 )); then
                    failures[$tag]=$(( ${failures[$tag]:-0} + 1 ))
                fi
            elif ! flock -n "$d/$tag.flock" true; then
                active=1
                continue
            fi
            if (( ${failures[$tag]:-0} >= 2 )); then continue; fi
            while IFS=, read -r gpu free; do
                (( free >= 6144 )) || continue
                count=0
                for assigned in "${gpu_by_tag[@]}"; do
                    if [[ "$assigned" == "$gpu" ]]; then count=$((count+1)); fi
                done
                (( count < 4 )) || continue
                nohup setsid bash "$d/launch.sh" fit "$condition" "$seed" "$gpu" >>"$d/$tag.log" 2>&1 </dev/null 8>&- &
                launched[$tag]=$!
                gpu_by_tag[$tag]=$gpu
                active=1
                sleep 35
                break
            done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
          done
        done
        (( pending == 1 )) || break
        if (( active == 0 )) && (( ${#failures[@]} > 0 )); then
            for tag in "${!failures[@]}"; do
                if (( failures[$tag] >= 2 )); then echo "$tag failed twice" >&2; exit 1; fi
            done
        fi
        sleep 30
    done
    [[ -f "$d/alerts.done" && -f "$d/groups.done" ]]
    "$py" -Bu "$d/prompt5.py" report
    (cd "$d"; sha256sum ALERT_BUDGET_COMPARISON.csv REQ_GROUP_COUNTS.csv POLARITY_CONTROL_K1.csv POLARITY_CF20_BY_FAMILY.csv PROMPT5_SUMMARY.json > SHA256SUMS.tmp; mv SHA256SUMS.tmp SHA256SUMS)
    ;;
esac
