#!/bin/bash
# usage: queue.sh "<method> <split>" ...   -> launch each job as soon as a GPU slot is free (2 per account)
cd "$(dirname "$0")"
tok(){ [ $1 = nhatloiidinhhn3 ] && echo ~/.kaggle/access_token || echo ~/.kaggle/access_token.$1.bak; }
for job in "$@"; do
  while true; do
    for a in nhatloidinh nhatloiidinhhn3; do
      n=0
      for k in $(PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$(cat $(tok $a))" kaggle kernels list --mine -s cl-clip --csv 2>/dev/null | tail -n +2 | cut -d, -f1); do
        PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$(cat $(tok $a))" kaggle kernels status $k 2>&1 | grep -q 'RUNNING\|QUEUED' && n=$((n+1))
      done
      if [ $n -lt 2 ] && ./launch.sh $job $a; then echo "$(date +%T) launched $job on $a"; continue 3; fi
    done
    sleep 300
  done
done
