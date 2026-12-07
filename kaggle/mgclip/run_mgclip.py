# Kaggle script: reproduce MG-CLIP "Mind the Gap" (ICCV'25) on CIFAR-100 10-10 (ViT-B/16).
# Paper target: Avg 87.00 / Last 80.57.
import os, re, subprocess, sys, shutil, time

SPLIT = "10-10"  # one of 10-10, 5-5, 2-2
INC = int(SPLIT.split("-")[1])
W = "/kaggle/working"
REPO = f"{W}/MindtheGap"
COMMIT = "21fb1da04bbe6d6b5a2a0d7d5fdf7996f02c2047"
MICRO_BS = os.environ.get("MICRO_BS", "64")  # grad accumulation to fit 128-batch on a 15GB T4


def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True, executable="/bin/bash", **kw)


def patch(path, old, new, count=1, regex=False):
    p = f"{REPO}/{path}"
    s = open(p, encoding="utf-8").read()
    if regex:
        s2, n = re.subn(old, new, s, count=1, flags=re.S)
    else:
        n = s.count(old)
        s2 = s.replace(old, new)
    assert n >= count, f"patch failed in {path}: {old[:60]!r} (found {n})"
    open(p, "w", encoding="utf-8").write(s2)


sh("nvidia-smi")
sh(f"git clone -q https://github.com/linlany/MindtheGap.git {REPO} && cd {REPO} && git checkout -q {COMMIT}")
sh(f"{sys.executable} -m pip install -q continuum hydra-core omegaconf ftfy regex "
   f"git+https://github.com/openai/CLIP.git")

# --- portability: pkg_resources.packaging was removed from recent setuptools ---
for f in ["loraclip/lora_clip.py"]:
    patch(f, "from pkg_resources import packaging", "import packaging, packaging.version")
clip_py = subprocess.run([sys.executable, "-c", "import clip,os;print(os.path.dirname(clip.__file__))"],
                         capture_output=True, text=True).stdout.strip()
if clip_py:
    p = f"{clip_py}/clip.py"
    s = open(p).read()
    if "from pkg_resources import packaging" in s:
        open(p, "w").write(s.replace("from pkg_resources import packaging", "import packaging, packaging.version"))

# --- gradient accumulation (exact: no BatchNorm in CLIP; real_replay is False for CIFAR) ---
NEW_BLOCK = """optimizer.zero_grad()
                _mbs = int(os.environ.get("MICRO_BS", "0")) or inputs.shape[0]
                for _s in range(0, inputs.shape[0], _mbs):
                    _x, _y = inputs[_s:_s + _mbs], targets[_s:_s + _mbs]
                    outputs = model(_x)
                    if task_id > 0:
                        _lc = intra_cls(outputs, _y, targets_bais).mean()
                    else:
                        _lc = torch.nn.functional.cross_entropy(outputs, _y)
                    _w = _x.shape[0] / inputs.shape[0]
                    (_lc * _w).backward()
                    loss_c = loss_c + _lc.detach() * _w
                loss = loss + loss_c
"""
for f in ["main.py", "epoch.py"]:
    patch(f, r"outputs =  model\(inputs\)\n.*?loss\.backward\(\)\n", NEW_BLOCK, regex=True)

env = dict(os.environ, MICRO_BS=MICRO_BS, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           CUDA_VISIBLE_DEVICES="0")
common = (f"--config-path configs/class --config-name cifar100_10-10.yaml dataset_root=data "
          f"class_order=class_orders/cifar100.yaml num_workers=4 "
          f"initial_increment={INC} increment={INC} task_num={100 // INC}")
t0 = time.time()

# Step 1 (paper Eq. 3): epoch.py finds the number of epochs on the first task, then exits.
sh(f"set -o pipefail; cd {REPO} && {sys.executable} epoch.py {common} 2>&1 | tee {W}/mgclip_{SPLIT}_epoch.log", env=env)
log = open(f"{W}/mgclip_{SPLIT}_epoch.log").read()
hlog = f"{REPO}/experiments/class/cifar100_{SPLIT}/epoch.log"
if os.path.exists(hlog):
    log += open(hlog).read()
    shutil.copy(hlog, f"{W}/mgclip_{SPLIT}_epoch_hydra.log")
m = re.findall(r"changed too much, epoch (\d+)", log)
epochs = int(m[-1]) if m else 1
print(f"==> epoch.py selected epochs={epochs} (config default is 1)", flush=True)
shutil.rmtree(f"{REPO}/experiments", ignore_errors=True)

# Step 2: main run
sh(f"set -o pipefail; cd {REPO} && {sys.executable} main.py {common} epochs={epochs} "
   f"2>&1 | tee {W}/mgclip_{SPLIT}_train.log", env=env)
print(f"total time {(time.time() - t0) / 60:.1f} min")

exp = f"{REPO}/experiments/class/cifar100_{SPLIT}"
for f in ["metric.json", "config.yaml"]:
    if os.path.exists(f"{exp}/{f}"):
        shutil.copy(f"{exp}/{f}", f"{W}/mgclip_{SPLIT}_{f}")
print(open(f"{W}/mgclip_{SPLIT}_metric.json").read())
shutil.rmtree(f"{REPO}/data", ignore_errors=True)
for f in ["final_model.pth", "trainable_params.pth", "ori_params.pth"]:
    if os.path.exists(f"{exp}/{f}"):
        os.remove(f"{exp}/{f}")
