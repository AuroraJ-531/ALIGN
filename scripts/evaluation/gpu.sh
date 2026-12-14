#!/usr/bin/env bash
set -euo pipefail
floor=$1
shift
while :; do
    while IFS=, read -r uuid remaining; do
        if (( remaining < 6144 || remaining < floor )); then continue; fi
        exec 8>"$HOME/.reqalign-prompt2-$uuid.lock"
        if flock -n 8; then
            now=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( now >= floor && now >= 6144 )); then
                echo "GPU $uuid, headroom ${now} MiB, command $*" >&2
                export CUDA_VISIBLE_DEVICES="$uuid"
                exec "$@"
            fi
        fi
        exec 8>&-
    done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
    sleep 30
done
