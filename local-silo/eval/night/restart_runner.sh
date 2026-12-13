#!/bin/bash
# Stop the queue runner at job boundaries (STOP file), then start it again with the current code until 08:40.
cd "$(dirname "$0")/../.."
touch runs/n16/queue/STOP
until grep -q '"run_end"' <(tail -3 runs/n16/events.jsonl); do sleep 10; done
rm -f runs/n16/queue/STOP
END=$(date -j -v8H -v40M +%s); [ "$END" -lt "$(date +%s)" ] && END=$(date -j -v8H -v40M -v+1d +%s)
HOURS=$(python3 -c "import time;print(round(($END-time.time())/3600,2))")
echo "$(date +%T) restarting runner for $HOURS h"
exec .venv/bin/python eval/night/runner.py --run n16 --hours "$HOURS"
