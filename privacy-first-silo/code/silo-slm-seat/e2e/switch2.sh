#!/bin/bash
# Switch P8 to the llama.cpp-on-Mac comparison at the next arm boundary.
R=~/dev/silo/benchmarks/slm_seat/runs_e2e
n0=$(grep -c " done " $R/night.log)
until [ $(grep -c " done " $R/night.log) -gt $n0 ]; do sleep 10; done
pkill -f "e2e/night.py"; sleep 3; pkill -f 'slm_seat/model_proxy.py'
cat $R/night.log >> $R/night_p8a.log
for d in $R/e2e-*; do [ -d "$d" ] && [ $(cat $d/results.jsonl 2>/dev/null | wc -l) -lt 37 ] && mv "$d" "$R/incomplete-$(basename $d)"; done
cd ~/dev/silo && nohup caffeinate -dimsu core/.venv/bin/python benchmarks/slm_seat/e2e/night.py --deadline 10:00 --start-phase P8 \
  --fill 4bgguf-mac-tpj-vmask,sonnet-tpj-vmask,4bgguf-mac-tpj-raw,4b-tpj-vmask-g,haiku-tpj-raw,4bgguf-mac-tpj-vmask,sonnet-tpj-raw \
  > $R/night.log 2>&1 &
sleep 20; echo "switched at $(date +%H:%M)"; tail -2 $R/night.log
