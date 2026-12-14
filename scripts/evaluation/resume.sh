#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt2
exec 9>"$d/controller.flock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$d/controller.pid"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=.venv_phase5e2/bin/python
qwen=.venv_qwen/bin/python
export PYARROW_PATH=experiments/phase8_swebench_requirement_pilot_v1/runtime/lib/python3.12/site-packages
step() {
    local key=$1
    shift
    if [[ ! -f "$d/$key.done" ]]; then
        printf 'START %s %s\n' "$key" "$(date -Is)"
        "$@"
        touch "$d/$key.done"
        printf 'DONE %s %s\n' "$key" "$(date -Is)"
    fi
}
step inputs env PYTHONPATH="$PYARROW_PATH" "$base" -Bu "$d/shared.py"
if [[ -x "$d/train_queue.sh" && ! -f "$d/graph_fit.done" ]]; then
    nohup setsid bash "$d/train_queue.sh" </dev/null >>"$d/train_queue.log" 2>&1 9>&- &
fi
step judge_coder bash "$d/gpu.sh" 17000 "$qwen" -Bu "$d/gpu_qwen.py" coder
step judge_qwen3 bash "$d/gpu.sh" 18000 "$qwen" -Bu "$d/gpu_qwen.py" qwen3
if [[ -f "$d/pipeline.sh" ]]; then
    source "$d/pipeline.sh"
fi
