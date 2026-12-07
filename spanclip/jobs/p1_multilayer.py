
# ===================== P1 job E1.4: multi-layer frozen CLS features (PLAN v0.3, C1.4) =====================
# Extract CLS token of visual blocks 8..12 once (frozen OpenAI ViT-B/16), then compare RP-ridge (GCV) on
#   h_raw (= P0 feature: ln_post of block 12), L12n, L10-12n, L8-12n  (n = each block L2-normalised, then concat)
import json, os, subprocess, sys, time
subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git", shell=True, check=True)
import torchvision, clip
OUT = "/kaggle/working"
t0 = time.time()
model, preprocess = clip.load("ViT-B/16", device=DEV)
model.eval()
LAYERS = [8, 9, 10, 11, 12]


@torch.no_grad()
def encode_layers(imgs):
    v = model.visual
    x = v.conv1(imgs.type(model.dtype))
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(x).permute(1, 0, 2)
    outs = {}
    for i, blk in enumerate(v.transformer.resblocks):
        x = blk(x)
        if i + 1 in LAYERS:
            c = x[0].float()
            outs[i + 1] = torch.nn.functional.layer_norm(c, c.shape[-1:])
    outs["h_raw"] = v.ln_post(x[0]).float()
    return outs


feats = {}
for split, train in [("train", True), ("test", False)]:
    ds = torchvision.datasets.CIFAR100(f"{OUT}/data", train=train, download=True, transform=preprocess)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=4)
    acc = {}
    for x, _ in dl:
        o = encode_layers(x.to(DEV))
        for k, v in o.items():
            acc.setdefault(k, []).append(v.half().cpu())
    feats[split] = {k: torch.cat(v) for k, v in acc.items()}
    feats[split]["y"] = torch.tensor(ds.targets)
torch.save(feats, f"{OUT}/features_multilayer_openai_vitb16_cifar100.pt")
os.system(f"rm -rf {OUT}/data")
del model; torch.cuda.empty_cache()
print(f"extraction done {(time.time() - t0) / 60:.1f} min", flush=True)

ytr, yte = feats["train"]["y"].to(DEV), feats["test"]["y"].to(DEV)


def build(split, cfg):
    f = feats[split]
    if cfg == "h_raw":
        return f["h_raw"].float().to(DEV)
    ls = {"L12n": [12], "L10-12n": [10, 11, 12], "L8-12n": [8, 9, 10, 11, 12]}[cfg]
    return torch.cat([torch.nn.functional.normalize(f[l].float(), dim=-1) for l in ls], 1).to(DEV)


res_path = f"{OUT}/p1_E14.jsonl"
open(res_path, "w").close()
for cfg in ("h_raw", "L12n", "L10-12n", "L8-12n"):
    Htr, Hte = build("train", cfg), build("test", cfg)
    for inc in (10, 2):
        try:
            r, _ = run_incremental(Htr, ytr, Hte, yte, ORDERS["repo"], inc, M=5000)
            row = {"exp": "E1.4", "cfg": cfg, "d_in": Htr.shape[1], "order": "repo", "tasks": 100 // inc, "M": 5000, **r}
        except Exception as e:
            row = {"exp": "E1.4", "cfg": cfg, "tasks": 100 // inc, "error": repr(e)}
        row["elapsed_min"] = round((time.time() - t0) / 60, 1)
        open(res_path, "a").write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("acc_per_step", "picks")}), flush=True)
        torch.cuda.empty_cache()
    try:   # M=10k Last (order-invariant => one full-data solve)
        st = RPStats(Htr.shape[1], 10000, seed=0); st.add(Htr, ytr)
        sol = gcv_solve(st.G, st.C, st.N, lam_grid())
        last = (st.scores(Hte, sol["W"]).argmax(1) == yte).float().mean().item() * 100
        row = {"exp": "E1.4-M10k", "cfg": cfg, "last_gcv": round(last, 2), "lam": sol["lam"]}
        del st, sol; torch.cuda.empty_cache()
    except Exception as e:
        row = {"exp": "E1.4-M10k", "cfg": cfg, "error": repr(e)}
    open(res_path, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)
