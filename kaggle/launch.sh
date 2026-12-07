#!/bin/bash
# usage: launch.sh <mgclip|dmnsp> <split e.g. 5-5> [accounts...]
# Tries each account in order until a push succeeds (skips accounts out of GPU quota / session limit).
set -u
m=$1; sp=$2; shift 2
accts=${@:-"nhatloidinh nhatloiidinhhn3 loidinhnhat"}  # linhnhtlinhnht: never gets a GPU
cd "$(dirname "$0")"
d=runs/$m-$sp; mkdir -p $d
sed "s/^SPLIT = \"10-10\"/SPLIT = \"$sp\"/" $m/run_$m.py > $d/run_$m.py
for a in $accts; do
  tf=~/.kaggle/access_token.$a.bak; [ $a = nhatloiidinhhn3 ] && tf=~/.kaggle/access_token
  sed -e "s#\"id\": \"[^\"]*\"#\"id\": \"$a/cl-clip-$m-cifar100-$sp\"#" \
      -e "s#\"title\": \"[^\"]*\"#\"title\": \"CL CLIP $m CIFAR100 $sp\"#" \
      -e "s#\"code_file\": \"[^\"]*\"#\"code_file\": \"run_$m.py\"#" $m/kernel-metadata.json > $d/kernel-metadata.json
  out=$(PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$(cat $tf)" kaggle kernels push -p $d --accelerator NvidiaTeslaT4 2>&1 | tail -1)
  echo "[$m $sp] $a: $out"
  case "$out" in *successfully*)
    sleep 90  # a kernel without GPU dies at nvidia-smi within seconds
    st=$(PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$(cat $tf)" kaggle kernels status $a/cl-clip-$m-cifar100-$sp 2>&1 | tail -1)
    echo "  -> $st"
    case "$st" in *RUNNING*|*COMPLETE*) echo "$a" > $d/ACCOUNT; exit 0;; esac;;
  esac
done
exit 1
