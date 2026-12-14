#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt4
exec 9>"$d/finish.flock"
flock -n 9 || exit 0
while :; do
    pending=0
    for job in unconditioned_k1 unconditioned_k3 mean_k3 reference timing counterfactual archived_controls; do
        if [[ ! -f "$d/$job.done" ]]; then
            if flock -n "$d/$job.flock" true; then
                echo "Worker stopped before completion: $job" >&2
                exit 1
            fi
            pending=1
        fi
    done
    if (( pending == 0 )); then break; fi
    sleep 20
done
if [[ ! -s "$d/PROMPT4_SUMMARY.json" ]]; then
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv_phase5e2/bin/python -Bu "$d/summarize.py"
fi
