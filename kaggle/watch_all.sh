#!/bin/bash
# usage: watch_all.sh account/kernel ...   -> exits when the first one finishes, printing it
tok(){ [ $1 = nhatloiidinhhn3 ] && echo ~/.kaggle/access_token || echo ~/.kaggle/access_token.$1.bak; }
while true; do
  for k in "$@"; do
    s=$(PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$(cat $(tok ${k%%/*}))" kaggle kernels status $k 2>&1 | tail -1)
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%T) $s"; exit 0;; esac
  done
  sleep 180
done
