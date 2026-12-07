# C3Box baselines (RAPF / ENGINE / BoFA) on Kaggle T4 x2, same code / data / class order as the server runs.
# Inputs: private dataset with code.tar (C3Box_ours patched + c3jobs/*.json + extra_labels.json + cache/open_clip)
#         and data tars (cifar.tar, imr.tar, cub.tar, tiny.tar) taken byte-for-byte from the server (md5 checked).
# LANES: one list of job tags per GPU; lanes run in parallel, jobs inside a lane run one after another.
import os, sys, glob, json, subprocess, threading, time, tarfile, shutil

LANES = [["engine-cifar-b0-inc10"], ["bofa-cifar-b0-inc10"]]   # filled in by launch_c3.py
BUDGET_H = 11.6                                                  # Kaggle kills at 12 h; stop jobs before that

T0 = time.time()
OUT = "/kaggle/working"
W = "/tmp/c3"; DATA = W + "/data"
os.makedirs(DATA, exist_ok=True)
log = open(OUT + "/kernel.log", "a", buffering=1)
def P(*a):
    s = "[%6.1f min] " % ((time.time() - T0) / 60) + " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")

subprocess.run("nvidia-smi; df -h /tmp /kaggle/working; free -g", shell=True)
subprocess.run(f"{sys.executable} -m pip install -q open_clip_torch==2.26.1 timm==0.9.16 ftfy easydict", shell=True, check=True)

def find(name):
    hits = glob.glob("/kaggle/input/**/" + name, recursive=True)
    return hits[0] if hits else None

# ---- unpack: code.tar -> /tmp/c3 ; data tars -> /tmp/c3/data/{cifar100,c3box/...}
dest = {"code.tar": W, "cifar.tar": DATA + "/cifar100", "imr.tar": DATA + "/c3box", "cub.tar": DATA + "/c3box", "tiny.tar": DATA + "/c3box"}
need = {"cifar": "cifar.tar", "imr": "imr.tar", "cub": "cub.tar", "tiny": "tiny.tar"}
tags = [t for l in LANES for t in l]
want = ["code.tar"] + sorted({need[t.split("-")[1]] for t in tags})
# Kaggle auto-extracts uploaded tars: X.tar -> <dataset>/X/<tar members>. Code is copied (C3Box writes logs/ in its cwd),
# data is symlinked. Falls back to extracting a real .tar if one is found.
top = {"code.tar": ["C3Box_ours", "c3jobs", "extra_labels.json", "cache"], "cifar.tar": ["cifar100"],
       "imr.tar": ["imagenetr"], "cub.tar": ["cub200"], "tiny.tar": ["tinyimagenet"]}
dest["cifar.tar"] = DATA
for f in want:
    p = find(f)
    if p is not None and os.path.isfile(p):
        os.makedirs(dest[f], exist_ok=True)
        with tarfile.open(p) as tf: tf.extractall(dest[f])
        P("unpacked", p, "->", dest[f]); continue
    d = [h for h in glob.glob("/kaggle/input/**/" + f[:-4], recursive=True) if os.path.isdir(os.path.join(h, top[f][0]))]
    if not d:
        raise SystemExit("missing input " + f + " ; inputs: " + str(glob.glob("/kaggle/input/*/*/*/*")[:50]))
    os.makedirs(dest[f], exist_ok=True)
    for m in top[f]:
        if f == "code.tar": (shutil.copytree if os.path.isdir(os.path.join(d[0], m)) else shutil.copy)(os.path.join(d[0], m), os.path.join(dest[f], m))
        else: os.symlink(os.path.join(d[0], m), os.path.join(dest[f], m))
    P("linked", d[0], "->", dest[f], top[f])
shutil.copy(W + "/extra_labels.json", DATA + "/extra_labels.json")
subprocess.run(f"du -sh {DATA}/* {DATA}/c3box/* 2>/dev/null; ls {W}", shell=True)

ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
P("gpus:", ngpu)
if ngpu == 0: raise SystemExit("no GPU")
if ngpu < len(LANES):   # fall back: run all lanes one after another on GPU 0
    LANES = [[t for l in LANES for t in l]]

def run_lane(i, lane):
    for t in lane:
        left = BUDGET_H * 3600 - (time.time() - T0)
        if left < 600: P("SKIP (no time left)", t); continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), C3BOX_ROOT=DATA, C3BOX_CACHE=W + "/cache/open_clip", PYTHONUNBUFFERED="1")
        P("start", t, "gpu", i)
        with open(f"{OUT}/{t}.out", "w") as fo:
            try:
                r = subprocess.run([sys.executable, "-u", "main.py", "--config", f"{W}/c3jobs/{t}.json"], cwd=W + "/C3Box_ours",
                                   env=env, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=left - 300)
                P("done", t, "rc", r.returncode)
            except subprocess.TimeoutExpired:
                P("TIMEOUT", t)

th = [threading.Thread(target=run_lane, args=(i, l)) for i, l in enumerate(LANES)]
for x in th: x.start()
for x in th: x.join()
shutil.copy(W + "/c3jobs/parse_c3.py", OUT + "/parse_c3.py")
subprocess.run(f"{sys.executable} {OUT}/parse_c3.py {OUT} | tee {OUT}/summary.txt", shell=True)
P("ALL DONE")
