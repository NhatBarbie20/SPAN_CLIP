# Kaggle script: reproduce DMNSP (ICCV'25) on CIFAR-100 10-10 (ViT-B/16).
# Paper target: Avg 87.49 / Last 81.94.
import os, re, subprocess, sys, json, shutil, time

SPLIT = "10-10"  # one of 10-10, 5-5, 2-2
EXTRA = ""  # extra hydra overrides, e.g. "batch_size=64"
W = "/kaggle/working"
REPO = f"{W}/DMNSP"
COMMIT = "4c1c2f1ff7367c1210b84eab884fdcaa9b816a8a"
MICRO_BS = os.environ.get("MICRO_BS", "64")  # T4 has 15GB; original run needs ~21GB at bs=128


def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def patch(path, old, new, count=1, regex=False):
    p = f"{REPO}/{path}"
    s = open(p, encoding="utf-8").read()
    if regex:
        s2, n = re.subn(old, new, s)
    else:
        n = s.count(old)
        s2 = s.replace(old, new)
    assert n >= count, f"patch failed in {path}: {old[:60]!r} (found {n})"
    open(p, "w", encoding="utf-8").write(s2)


sh("nvidia-smi")
sh(f"git clone -q https://github.com/RL-VIG/DMNSP.git {REPO} && cd {REPO} && git checkout -q {COMMIT}")
sh(f"{sys.executable} -m pip install -q continuum hydra-core omegaconf ftfy regex")

# --- portability patches (no algorithmic change) ---
patch("main.py", 'cfg.workdir = "/***/DMNSP/cil"', "cfg.workdir = os.path.dirname(os.path.abspath(__file__))")
for f in ["main.py", "continual_clip/models.py"]:
    patch(f, r"cuda\(device=2\)", "cuda(device=0)", regex=True)
    patch(f, r"cuda\(2\)", "cuda(0)", regex=True)
    patch(f, "num_workers=8", "num_workers=4")
patch("continual_clip/models.py", "from omegaconf import DictConfig", "import os\nfrom omegaconf import DictConfig")

# --- gradient accumulation: split each 128-batch into micro-batches (exact: CLIP has no BatchNorm).
# The activation covariance used for the dynamic lambda (first batch of each task) is summed over
# micro-batches, so it equals the full-batch value.
patch("continual_clip/models.py", """            inputs, targets = inputs.cuda(device=0), targets.cuda(device=0)
            logits_per_image, _ = self.model.cuda(device=0)(inputs, texts.cuda(device=0), 0, is_train=True)  # 分开

            loss = F.cross_entropy(logits_per_image, targets, label_smoothing=cfg.ls)
            self.loss_list.append(loss)
            print('CELoss: {}'.format(loss))
            optimizer.zero_grad()
            loss.backward()
""", """            inputs, targets = inputs.cuda(device=0), targets.cuda(device=0)
            optimizer.zero_grad()
            _mbs = int(os.environ.get("MICRO_BS", "0")) or inputs.shape[0]
            _cov = {}
            loss = 0.0
            for _s in range(0, inputs.shape[0], _mbs):
                _x, _y = inputs[_s:_s + _mbs], targets[_s:_s + _mbs]
                logits_per_image, _ = self.model(_x, texts, 0, is_train=True)
                _l = F.cross_entropy(logits_per_image, _y, label_smoothing=cfg.ls) * (_x.shape[0] / inputs.shape[0])
                _l.backward()
                loss += _l.item()
                if task_id != 0 and batch_count == 0:
                    for _j in range(LAYER_NUM):
                        _a = self.model.visual.transformer.lora_feature[_j].detach()
                        _c = torch.bmm(_a.permute(1, 2, 0), _a.permute(1, 0, 2)).sum(dim=0)
                        _cov[_j] = _c if _j not in _cov else _cov[_j] + _c
            self.loss_list.append(loss)
            if iteration % 20 == 0:
                print('it {} CELoss: {:.4f}'.format(iteration, loss), flush=True)
""")
patch("continual_clip/models.py", """                        activation_visual = self.model.visual.transformer.lora_feature[j]
                        activation_visual = torch.bmm(activation_visual.detach().permute(1, 2, 0),
                                                      activation_visual.detach().permute(1, 0, 2)).sum(dim=0)
""", """                        activation_visual = _cov[j]
""")
# tqdm spam in Kaggle logs
patch("continual_clip/models.py", "for iteration in tqdm(range(total_iterations + 1)):",
      "for iteration in range(total_iterations + 1):")

env = dict(os.environ, MICRO_BS=MICRO_BS, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           CUDA_VISIBLE_DEVICES="0")
t0 = time.time()
cmd = (f"cd {REPO} && {sys.executable} main.py --config-path {REPO}/configs/class "
       f"--config-name cifar100_{SPLIT}.yaml dataset_root={W}/data class_order={REPO}/class_orders/cifar100.yaml {EXTRA} "
       f"2>&1 | tee {W}/dmnsp_{SPLIT}_train.log")
sh(f"set -o pipefail; {cmd}", env=env, executable="/bin/bash")
print(f"total time {(time.time() - t0) / 60:.1f} min")

import glob
exp = glob.glob(f"{REPO}/experiments/class/cifar100_{SPLIT}-DMNSP*")[0]
for f in ["metrics.json", "config.yaml"]:
    if os.path.exists(f"{exp}/{f}"):
        shutil.copy(f"{exp}/{f}", f"{W}/dmnsp_{SPLIT}_{f}")
print(open(f"{W}/dmnsp_{SPLIT}_metrics.json").read())
shutil.rmtree(f"{W}/data", ignore_errors=True)
