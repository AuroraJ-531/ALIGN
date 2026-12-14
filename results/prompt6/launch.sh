#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt6
py=.venv_phase5e2/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == worker ]]; then
    arm=$2
    seed=$3
    fold=$4
    gpu=$5
    tag="${arm}_${seed}_${fold}"
    exec 7>"$d/jobs/$tag.flock"
    flock -n 7 || exit 0
    [[ ! -f "$d/jobs/$tag.done" ]] || exit 0
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 6144 )) || exit 75
    echo "$(date -Is) $tag GPU $gpu $free MiB free"
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -Bu "$d/worker.py" "$arm" "$seed" "$fold"
    touch "$d/jobs/$tag.done"
    exit 0
fi
mkdir -p "$d/jobs"
exec 8>"$d/controller.flock"
flock -n 8 || exit 0
declare -A launched=() assigned=()
arms=(full compact cross unconditioned no_hgt mean max no_residual rewire)
while :; do
    pending=0
    for arm in "${arms[@]}"; do
        for fold in -1 0 1 2 3 4; do
            if (( fold >= 0 )) && [[ "$arm" != full && "$arm" != cross ]]; then continue; fi
            for seed in 20261020 20261021 20261022; do
                tag="${arm}_${seed}_${fold}"
                if [[ -f "$d/jobs/$tag.done" ]]; then
                    unset 'launched[$tag]' 'assigned[$tag]'
                    continue
                fi
                pending=1
                if [[ -n "${launched[$tag]:-}" ]]; then
                    if kill -0 "${launched[$tag]}" 2>/dev/null; then continue; fi
                    code=0
                    wait "${launched[$tag]}" || code=$?
                    unset 'launched[$tag]' 'assigned[$tag]'
                    if (( code != 75 )); then
                        echo "Worker $tag exited status $code at $(date -Is)"
                        touch "$d/jobs/$tag.review"
                    fi
                elif ! flock -n "$d/jobs/$tag.flock" true; then
                    continue
                fi
                [[ ! -f "$d/jobs/$tag.review" ]] || continue
                while IFS=, read -r gpu free; do
                    (( free >= 6144 )) || continue
                    count=0
                    for dev in "${assigned[@]}"; do
                        if [[ "$dev" == "$gpu" ]]; then count=$((count+1)); fi
                    done
                    (( count < 4 )) || continue
                    nohup setsid bash "$d/launch.sh" worker "$arm" "$seed" "$fold" "$gpu" >>"$d/jobs/$tag.log" 2>&1 </dev/null 8>&- &
                    launched[$tag]=$!
                    assigned[$tag]=$gpu
                    sleep 35
                    break
                done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
            done
        done
    done
    (( pending == 1 )) || break
    sleep 30
done
if [[ -f "$d/score.py" ]]; then
    "$py" -Bu "$d/score.py"
fi
