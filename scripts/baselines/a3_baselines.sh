#!/bin/bash
# A3 (PLAN 4.12): full reruns of MG-CLIP / DMNSP on protocol-A datasets (OpenAI ViT-B/16), ONE AT A TIME
# (MG-CLIP ~18 GB, DMNSP ~21 GB: neither may share the GPU with an h125 job).
# Results: <repo>/experiments/a3/<name>/metric(s).json ; summary: third_party/logs/a3/summary.log
source ~/miniconda3/etc/profile.d/conda.sh; conda activate cl_clip
TP=~/CL_CLIP/third_party; D=~/CL_CLIP/data; LOG=$TP/logs/a3; mkdir -p $LOG

full() {  # name repo script metricfile args...
  local name=$1 repo=$2 script=$3 mf=$4; shift 4
  local rd=$TP/$repo/experiments/a3/$name; rm -rf $rd
  cd $TP/$repo; local t0=$(date +%s)
  python $script "$@" hydra.run.dir=$rd > $LOG/$name.log 2>&1
  local rc=$? st=DONE; grep -q Traceback $LOG/$name.log && st=FAIL
  echo "$(date) a3 $name $st rc=$rc min=$(( ($(date +%s) - t0) / 60 ))" | tee -a $LOG/summary.log
  tail -2 $rd/$mf 2>/dev/null | cut -c1-300 | tee -a $LOG/summary.log
}

full dm-inr-20-20 DMNSP main.py metrics.json --config-path configs/class --config-name imagenet_r_20-20.yaml \
  dataset_root=$D/c3box/imagenetr class_order=class_orders/imagenet_R.yaml
full mg-inr-20-20 MindtheGap main.py metric.json --config-path configs/class --config-name imagenet_r_20-20.yaml \
  dataset_root=$D/c3box/imagenetr class_order=class_orders/imagenet_R.yaml
for k in 10 20 5; do
  full dm-tiny-100-$k DMNSP main.py metrics.json --config-path configs/class --config-name tinyimagenet_100-$k.yaml \
    dataset_root=$D/baselines class_order=class_orders/tinyimagenet.yaml
done
# MG-CLIP TinyImageNet: first the paper's epoch-selection step (Eq. 3); main.py runs are launched after reading it
full mg-tiny-epoch MindtheGap epoch.py metric.json --config-path configs/class --config-name tinyimagenet_100-10.yaml \
  dataset_root=$D/baselines class_order=class_orders/tinyimagenet.yaml
grep -h "changed too much" $LOG/mg-tiny-epoch.log | tee -a $LOG/summary.log
echo "$(date) A3 part1 ALL" >> $LOG/summary.log
