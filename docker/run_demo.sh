#!/bin/bash
# Calibrate one Livox bag from two starts with the upstream 'calibrate' and compare with docs/example.md.
set -eo pipefail
here=$(dirname "$(readlink -f "$0")")
work=$(mktemp -d)
ok=1
for start in published perturbed; do
  d="$work/$start"
  cp -r "$here/demo_data/livox1" "$d"
  if [ "$start" = published ]; then
    python3 "$here/evaluate.py" setinit "$d" refinit
  else
    python3 "$here/evaluate.py" setinit "$d" refinit --seed 0
  fi
  read -r t0 r0 < <(python3 "$here/evaluate.py" compare "$d/calib.json:init_T_lidar_camera" ref)
  SECONDS=0
  timeout 1500 ros2 run direct_visual_lidar_calibration calibrate "$d" --background --auto_quit > "$d/log.txt" 2>&1 \
    || { tail -5 "$d/log.txt"; ok=0; continue; }
  read -r t r < <(python3 "$here/evaluate.py" compare "$d/calib.json" ref)
  read -r c0 c1 < <(awk '$1 ~ /^[0-9]+:$/ && $2=="f:" {if (a=="") a=$3; b=$3} END {print a, b}' "$d/log.txt")
  echo "[demo] start $start: $t0 m $r0 deg from the published result -> after calibration $t m $r deg; NID $c0 -> $c1; ${SECONDS} s"
  awk -v t="$t" -v r="$r" -v a="$c0" -v b="$c1" 'BEGIN {exit !(t<=0.10 && r<=1.0 && a!="" && b<a)}' || ok=0
done
rm -rf "$work"
if [ "$ok" = 1 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
