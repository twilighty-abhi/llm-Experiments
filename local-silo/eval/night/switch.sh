#!/bin/bash
# Wait for night2's listed jobs (H1-H10) to finish on both lanes, then hand over to the queue runner (runs/n16).
cd "$(dirname "$0")/../.."
EV=runs/night2/events.jsonl
until grep -q '"job": "mac-9b-rounds6-r1"' <(grep job_end $EV) && grep -q '"job": "tp-4b-nofind-r1"' <(grep job_end $EV); do sleep 30; done
echo "$(date +%T) listed jobs done; switching"
pkill -f "eval/night/night2.py"; sleep 3
pkill -f "llama-server.*--port 8090"; pkill -f "mac_monitor.py"
ssh -n thinkpad 'pkill -x llama-server; pkill -f "tp_monitor[.]sh"'
sleep 5
END=$(date -j -v8H -v40M -v+1d +%s)   # 08:40 tomorrow
HOURS=$(python3 -c "import time;print(round(($END-time.time())/3600,2))")
echo "$(date +%T) starting runner for $HOURS h"
exec .venv/bin/python eval/night/runner.py --run n16 --hours "$HOURS"
