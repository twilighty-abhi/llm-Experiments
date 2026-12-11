#!/bin/bash
# Wake the agent every N seconds (or at once on a crash / night end) with a short status of the overnight run.
R=~/dev/silo/benchmarks/slm_seat/runs_e2e; N=${1:-1500}; t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt $N ]; do
  grep -q "night end" $R/night.log 2>/dev/null && break
  pgrep -f "e2e/night.py" >/dev/null || { echo "NIGHT PROCESS NOT RUNNING"; break; }
  grep -q Traceback $R/night.log 2>/dev/null && { echo "TRACEBACK in night.log"; break; }
  sleep 30
done
date; tail -6 $R/night.log; echo "mac: $(tail -1 $R/mac_monitor.csv)"
ssh -o ConnectTimeout=10 thinkpad 'echo "tp: $(tail -1 ~/e2e-silo/tp_monitor.csv)"' 2>&1 | tail -1
