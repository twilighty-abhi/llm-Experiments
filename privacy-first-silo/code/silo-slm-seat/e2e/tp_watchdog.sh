#!/bin/bash
# Restart the ThinkPad llama-server if it dies while the night still needs it (it was OOM-killed once at 05:41).
R=~/dev/silo/benchmarks/slm_seat/runs_e2e
until [ "$(date +%H%M)" -ge 1000 ]; do
  sleep 20
  grep -q "night end" $R/night.log 2>/dev/null && break
  if ! curl -s -m 8 http://100.103.38.123:8080/health | grep -q ok; then
    # only restart if the night is using the ThinkPad (not during a deliberate stop)
    if ssh -n -o ConnectTimeout=10 thinkpad 'pgrep -x llama-server >/dev/null' ; then continue; fi
    echo "$(date +%H:%M:%S) server down -> restarting" >> $R/tp_watchdog.log
    echo "{\"t\": $(date +%s), \"time\": \"$(date +%H:%M:%S)\", \"kind\": \"tp_server_restart_watchdog\"}" >> $R/events.jsonl
    ssh -n -o ConnectTimeout=10 thinkpad 'setsid nohup bash -c "cd ~/e2e-silo && exec ./judge_server.sh > judge_server.log 2>&1" > /dev/null 2>&1 < /dev/null &'
    sleep 30
  fi
done
