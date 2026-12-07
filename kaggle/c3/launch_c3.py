# usage: python launch_c3.py ds      -> create the private input dataset on each account (tars from PACK)
#        python launch_c3.py push    -> push the kernels (T4 x2, one lane per GPU)
#        python launch_c3.py status  -> kernel status
# Tokens: ~/.kaggle/access_token (nhatloiidinhhn3) and access_token.<acct>.bak; never printed.
import os, sys, json, shutil, subprocess
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACK = r"C:\Users\loidi\AppData\Local\Temp\claude\25316831b9a6c093\fe7e3d96-51f2-47bb-a75c-4f97edae39c1\scratchpad\kgpack"
HERE = os.path.dirname(os.path.abspath(__file__))
# account -> (data tars, kernels {name: lanes}).  rapf-cifar-b0-inc2 and bofa-tiny-b100-inc10 stay on the server (> 12 h on T4 risk).
PLAN = {
    "nhatloidinh": (["cifar.tar", "cub.tar"], {
        "cifar": [["engine-cifar-b0-inc10"], ["bofa-cifar-b0-inc10"]],
        "cub":   [["engine-cub-b0-inc20"], ["bofa-cub-b0-inc20"]]}),
    "nhatloiidinhhn3": (["imr.tar", "tiny.tar"], {
        "imr":   [["engine-imr-b0-inc20"], ["bofa-imr-b0-inc20"]],
        "tiny":  [["rapf-tiny-b100-inc20"], ["rapf-tiny-b100-inc10"]]}),
    "loidinhnhat": (["tiny.tar"], {
        "tiny5": [["rapf-tiny-b100-inc5"]]}),
}

def tok(a):
    f = os.path.expanduser("~/.kaggle/access_token" if a == "nhatloiidinhhn3" else f"~/.kaggle/access_token.{a}.bak")
    return open(f).read().strip()

def kg(a, *args):
    env = dict(os.environ, KAGGLE_API_TOKEN=tok(a), PYTHONIOENCODING="utf-8")
    r = subprocess.run(["kaggle", *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout + r.stderr).strip()

cmd = sys.argv[1]
only = sys.argv[2:] or list(PLAN)
for a in only:
    tars, kernels = PLAN[a]
    ds = f"{a}/cl-clip-c3data"
    if cmd == "ds":
        d = os.path.join(PACK, "ds_" + a); os.makedirs(d, exist_ok=True)
        for t in ["code.tar"] + tars:
            if not os.path.exists(os.path.join(d, t)): os.link(os.path.join(PACK, t), os.path.join(d, t))
        json.dump({"title": "cl-clip-c3data", "id": ds, "licenses": [{"name": "other"}]}, open(os.path.join(d, "dataset-metadata.json"), "w"))
        print(a, kg(a, "datasets", "create", "-p", d)[-300:])
    elif cmd == "push":
        for name, lanes in kernels.items():
            d = os.path.join(HERE, "runs", f"{a}-{name}"); os.makedirs(d, exist_ok=True)
            src = open(os.path.join(HERE, "run_c3.py"), encoding="utf-8").read()
            first = [l for l in src.split("\n") if l.startswith("LANES = ")][0]
            src = src.replace(first, "LANES = " + json.dumps(lanes))
            open(os.path.join(d, "run_c3.py"), "w", encoding="utf-8", newline="\n").write(src)
            json.dump({"id": f"{a}/cl-clip-c3-{name}", "title": f"CL CLIP c3 {name}", "code_file": "run_c3.py", "language": "python",
                       "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                       "dataset_sources": [ds], "kernel_sources": [], "competition_sources": [], "model_sources": [],
                       "machine_shape": "NvidiaTeslaT4"}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
            print(a, name, kg(a, "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")[-200:])
    elif cmd == "status":
        print(a, "dataset:", kg(a, "datasets", "status", ds)[-80:])
        for name in kernels:
            print(a, name, kg(a, "kernels", "status", f"{a}/cl-clip-c3-{name}")[-120:])
