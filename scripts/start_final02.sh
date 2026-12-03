#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p runs
launch_log="runs/final02.launch.log"
for pidfile in runs/final02.pid runs/final01.pid runs/followup06.pid; do
    if [[ -f "$pidfile" ]]; then
        previous_pid="$(cat "$pidfile")"
        if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
            echo "A campaign process is still running ($pidfile: $previous_pid). Wait for it or stop it first."
            exit 1
        fi
    fi
done
nohup bash scripts/run_final02.sh "$@" >> "$launch_log" 2>&1 < /dev/null &
campaign_pid=$!
echo "$campaign_pid" > runs/final02.pid
echo "Started process $campaign_pid. Log: $launch_log"
echo "Detailed child output: runs/final02/console.log (default output folder)."
echo "Jupyter server must stay running; the browser and local laptop can disconnect."
