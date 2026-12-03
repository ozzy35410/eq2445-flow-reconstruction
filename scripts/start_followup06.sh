#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p runs
launch_log="runs/followup06.launch.log"
if [[ -f runs/followup06.pid ]]; then
    previous_pid="$(cat runs/followup06.pid)"
    if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
        echo "The recorded campaign process is still running: $previous_pid"
        exit 1
    fi
fi
nohup bash scripts/run_followup06.sh "$@" >> "$launch_log" 2>&1 < /dev/null &
campaign_pid=$!
echo "$campaign_pid" > runs/followup06.pid
echo "Started process $campaign_pid. Log: $launch_log"
echo "Detailed child output: runs/followup06/console.log (default output folder)."
echo "Jupyter server must stay running; the browser and local laptop can disconnect."
