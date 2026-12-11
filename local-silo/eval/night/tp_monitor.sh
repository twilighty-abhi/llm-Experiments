#!/bin/bash
# ThinkPad resource sampler for the e2e test: CPU %, load, memory, swap, iGPU busy %, temps, GPU power, judge RSS.
OUT=${1:-$HOME/local-silo/runs/tp_monitor.csv}; EVERY=${2:-20}; UNTIL=${3:-$(( $(date +%s) + 43200 ))}
[ -f "$OUT" ] || echo "t,time,cpu_pct,load1,mem_used_gb,mem_avail_gb,swap_used_gb,gpu_busy_pct,cpu_temp_c,gpu_temp_c,gpu_power_w,judge_rss_gb,ac_online" > "$OUT"
read -r _ a b c d e f g h _ < /proc/stat; prev_idle=$((d+e)); prev_tot=$((a+b+c+d+e+f+g+h))
while [ $(date +%s) -lt $UNTIL ]; do
  sleep $EVERY
  read -r _ a b c d e f g h _ < /proc/stat; idle=$((d+e)); tot=$((a+b+c+d+e+f+g+h))
  cpu=$(awk -v di=$((idle-prev_idle)) -v dt=$((tot-prev_tot)) "BEGIN{printf \"%.1f\", (dt>0)?100*(1-di/dt):0}"); prev_idle=$idle; prev_tot=$tot
  mt=$(awk "/MemTotal/{print \$2}" /proc/meminfo); ma=$(awk "/MemAvailable/{print \$2}" /proc/meminfo)
  st=$(awk "/SwapTotal/{print \$2}" /proc/meminfo); sf=$(awk "/SwapFree/{print \$2}" /proc/meminfo)
  gb() { awk -v k=$1 "BEGIN{printf \"%.2f\", k/1048576}"; }
  gpu=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null)
  ct=$(awk "{printf \"%.1f\", \$1/1000}" /sys/class/hwmon/hwmon4/temp1_input 2>/dev/null)
  gt=$(awk "{printf \"%.1f\", \$1/1000}" /sys/class/hwmon/hwmon6/temp1_input 2>/dev/null)
  gp=$(awk "{printf \"%.1f\", \$1/1000000}" /sys/class/hwmon/hwmon6/power1_input 2>/dev/null)
  jr=$(ps -C llama-server -o rss= 2>/dev/null | awk "{s+=\$1} END{printf \"%.2f\", s/1048576}")
  ac=$(cat /sys/class/power_supply/AC/online 2>/dev/null)
  echo "$(date +%s),$(date +%H:%M:%S),$cpu,$(awk "{print \$1}" /proc/loadavg),$(gb $((mt-ma))),$(gb $ma),$(gb $((st-sf))),$gpu,$ct,$gt,$gp,$jr,$ac" >> "$OUT"
done
