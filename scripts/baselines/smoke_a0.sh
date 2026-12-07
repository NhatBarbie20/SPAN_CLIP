#!/bin/bash
# A0 (PLAN 4.12): smoke-test the MG-CLIP / DMNSP ports on ImageNet-R and TinyImageNet (protocol A, OpenAI ViT-B/16).
# Each run is launched with its real config (hydra run dir redirected to experiments/smoke/<name>) and killed as soon as
# the metric file holds 2 task lines (or after MAXMIN minutes). Pass = 2 task lines, no Traceback, task-0 acc sane.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate cl_clip
TP=~/CL_CLIP/third_party; D=~/CL_CLIP/data; LOG=$TP/logs/smoke_a0; mkdir -p $LOG
MAXMIN=${MAXMIN:-60}

run() {  # name repo metricfile args...
  local name=$1 repo=$2 mf=$3; shift 3
  local rd=$TP/$repo/experiments/smoke/$name; rm -rf $rd
  cd $TP/$repo
  python main.py "$@" hydra.run.dir=$rd > $LOG/$name.log 2>&1 &
  local pid=$! t0=$(date +%s) n=0
  while kill -0 $pid 2>/dev/null; do
    n=$(grep -c '"task"' $rd/$mf 2>/dev/null || echo 0)
    [ "$n" -ge 2 ] && break
    [ $(( ($(date +%s) - t0) / 60 )) -ge $MAXMIN ] && { echo "TIMEOUT"; break; }
    sleep 20
  done
  pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; sleep 5; kill -9 $pid 2>/dev/null
  local st=PASS; [ "$n" -ge 2 ] || st=FAIL; grep -q Traceback $LOG/$name.log && st=FAIL
  echo "$(date) smoke $name $st tasks=$n min=$(( ($(date +%s) - t0) / 60 ))" | tee -a $LOG/summary.log
  head -2 $rd/$mf 2>/dev/null | cut -c1-200 | tee -a $LOG/summary.log
  [ $st = FAIL ] && tail -15 $LOG/$name.log | tee -a $LOG/summary.log
}

# MG-CLIP, ImageNet-R 20-20 (shipped config; epochs=1 for the smoke only)
run mg-inr MindtheGap metric.json --config-path configs/class --config-name imagenet_r_20-20.yaml \
  dataset_root=$D/c3box/imagenetr class_order=class_orders/imagenet_R.yaml epochs=1
# DMNSP, ImageNet-R 20-20 (ported config)
run dm-inr DMNSP metrics.json --config-path configs/class --config-name imagenet_r_20-20.yaml \
  dataset_root=$D/c3box/imagenetr class_order=class_orders/imagenet_R.yaml
# DMNSP, TinyImageNet 100-10 (shipped config); dataset path = <root>/tinyimagenet/tiny-imagenet-200
run dm-tiny DMNSP metrics.json --config-path configs/class --config-name tinyimagenet_100-10.yaml \
  dataset_root=$D/baselines class_order=class_orders/tinyimagenet.yaml
# MG-CLIP, TinyImageNet 100-10 (ported config + DMNSP class order)
run mg-tiny MindtheGap metric.json --config-path configs/class --config-name tinyimagenet_100-10.yaml \
  dataset_root=$D/baselines class_order=class_orders/tinyimagenet.yaml
echo "$(date) A0 baselines ALL" >> $LOG/summary.log
