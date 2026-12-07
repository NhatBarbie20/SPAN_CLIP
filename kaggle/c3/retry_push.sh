#!/bin/bash
# retry pushing kernels blocked by "Maximum batch GPU session count" until each succeeds
cd "$(dirname "$0")"
declare -A todo=([nhatloidinh]=cub)
for i in $(seq 1 60); do
  for a in "${!todo[@]}"; do
    out=$(python - "$a" "${todo[$a]}" <<'PY'
import sys, subprocess, json, os
a, name = sys.argv[1:]
src = open("launch_c3.py", encoding="utf-8").read()
ns = {"__name__": "x", "__file__": os.path.abspath("launch_c3.py")}; exec(src.split("cmd = sys.argv[1]")[0], ns)
d = os.path.join("runs", f"{a}-{name}")
print(ns["kg"](a, "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")[-120:])
PY
)
    echo "$(date +%T) $a ${todo[$a]}: $out"
    case "$out" in *successfully*) unset "todo[$a]";; esac
  done
  [ ${#todo[@]} = 0 ] && { echo ALL PUSHED; exit 0; }
  sleep 300
done
