#!/usr/bin/env bash
set -euo pipefail
cd ${ALIGN_ROOT}
d=experiments/align_rebuttal_20261207/prompt3
exec 9>"$d/scoring.flock"
flock -n 9 || exit 0
while :; do
    pending=0
    for arm in HANTRACER_ADAPTED HGNNLINK_ADAPTED LISSA_ADAPTED; do
        if [[ ! -f "$d/$arm.done" ]]; then
            pending=1
            if flock -n "$d/$arm.flock" true; then
                echo "Waiting for unfinished arm $arm; worker inactive" >&2
                exit 1
            fi
        fi
    done
    if (( pending == 0 )); then break; fi
    sleep 30
done
if [[ -f "$d/PROMPT3_SUMMARY.json" ]]; then exit 0; fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv_phase5e2/bin/python -Bu "$d/score.py" lock
.venv_phase5e2/bin/python -Bu "$d/score.py" score
