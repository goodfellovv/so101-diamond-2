#!/usr/bin/env bash
set -euo pipefail

# This runs as the container's command, before the base image starts SSH.
# The absolute deadline includes Runpod provisioning, transfers, and evaluation.
deadline=${SO101_STOP_AT_EPOCH:?missing hard stop deadline}
[[ $deadline =~ ^[0-9]+$ ]] || exit 2
umask 077
mkdir -p /tmp/so101-guard
if [[ -n ${RUNPOD_API_KEY:-} && -n ${RUNPOD_POD_ID:-} ]] && command -v runpodctl >/dev/null; then
    if runpodctl pod stop --help >/dev/null 2>&1; then
        stop=(runpodctl pod stop "$RUNPOD_POD_ID")
    else
        stop=(runpodctl stop pod "$RUNPOD_POD_ID")
    fi
    setsid /bin/bash -c '
        delay=$(( $1 - $(date +%s) ))
        shift
        if (( delay > 0 )); then sleep "$delay"; fi
        for attempt in {1..8}; do
            if timeout 30s "$@" >/dev/null 2>&1; then
                echo "stop accepted"
                exit 0
            fi
            printf "stop attempt %s failed\n" "$attempt"
            sleep 15
        done
    ' cutoff "$deadline" "${stop[@]}" </dev/null >>/tmp/so101-guard/stop.log 2>&1 &
    printf '%s %s\n' "$deadline" "$!" > /tmp/so101-guard/armed
else
    echo 'Pod-scoped stop credential or runpodctl unavailable' > /tmp/so101-guard/error
fi

if [[ ${SO101_ONLY_ARM:-0} != 1 ]]; then exec /start.sh; fi
