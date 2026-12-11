#!/bin/bash
# When the night reaches P8, restart it with a P8 mix that exercises the ThinkPad judge and separates leak paths.
R=~/dev/silo/benchmarks/slm_seat/runs_e2e
until grep -q "==== phase P8" $R/night.log; do
  pgrep -f "e2e/night.py" >/dev/null || { echo "night not running"; exit 1; }
  sleep 20
done
pkill -f "e2e/night.py"; sleep 3; pkill -f 'slm_seat/model_proxy.py'
mv $R/night.log $R/night_p1-p7.log
for d in $R/e2e-*; do [ -d "$d" ] && [ $(cat $d/results.jsonl 2>/dev/null | wc -l) -lt 37 ] && mv "$d" "$R/incomplete-$(basename $d)"; done
cd ~/dev/silo && nohup caffeinate -dimsu core/.venv/bin/python benchmarks/slm_seat/e2e/night.py --deadline 10:00 --start-phase P8 \
  --fill 4b-tpj-vmask-g,sonnet-tpj-raw,4b-tpj-raw-g,haiku-tpj-raw,4b-tpj-vmask-g,sonnet-tpj-vmask,tp-tpj-vmask,4b-tpj-raw-g,9b-tpj-vmask,4b-tpj-vmask-g \
  > $R/night.log 2>&1 &
sleep 30; echo "switched at $(date +%H:%M)"; tail -3 $R/night.log
