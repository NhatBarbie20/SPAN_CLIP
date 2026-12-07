
# ===================== E2.0: headroom gate (PLAN v0.3, section 4.1) =====================
# NOT continual: LoRA fine-tune of the CLIP visual encoder on ALL 100 CIFAR classes jointly (text classifier,
# frozen text encoder), then put the analytic RP-ridge head on the adapted h features. This is the ceiling of
# "adaptation + analytic head". Gate: if Last(E2.0) - Last(P1 best frozen) < 1.5 → CIFAR too saturated.
import json, math, os, subprocess, sys, time
subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git", shell=True, check=True)
import torch.nn as nn
import torchvision, clip
from torchvision import transforms as Tf

OUT = "/kaggle/working"
EPOCHS, LR, RANK, ALPHA, BS = 3, 1e-3, 8, 16, 64
t0 = time.time()
torch.manual_seed(0)
model, preprocess = clip.load("ViT-B/16", device=DEV)
model = model.float().eval()
for p in model.parameters():
    p.requires_grad_(False)


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) B A x ; A ~ kaiming, B = 0 (so the start equals pretrained CLIP)."""
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


# LoRA on the MLP of every visual block (attention projections are called functionally inside
# nn.MultiheadAttention, so wrapping them would be silently ignored).
for blk in model.visual.transformer.resblocks:
    blk.mlp.c_fc = LoRALinear(blk.mlp.c_fc, RANK, ALPHA)
    blk.mlp.c_proj = LoRALinear(blk.mlp.c_proj, RANK, ALPHA)
params = [p for n, p in model.named_parameters() if p.requires_grad]
print("trainable params:", sum(p.numel() for p in params), flush=True)

ds_tmp = torchvision.datasets.CIFAR100(f"{OUT}/data", train=True, download=True)
classnames = [c.replace("_", " ") for c in ds_tmp.classes]
with torch.no_grad():
    Tt = model.encode_text(clip.tokenize([f"a good photo of a {c}." for c in classnames]).to(DEV)).float()
    Tt = torch.nn.functional.normalize(Tt, dim=-1)

norm = preprocess.transforms[-1]
train_tf = Tf.Compose([Tf.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=Tf.InterpolationMode.BICUBIC),
                       Tf.RandomHorizontalFlip(), Tf.ToTensor(), norm])
train_ds = torchvision.datasets.CIFAR100(f"{OUT}/data", train=True, transform=train_tf)
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
eval_sets = {s: torchvision.datasets.CIFAR100(f"{OUT}/data", train=(s == "train"), transform=preprocess)
             for s in ("train", "test")}


def visual_h(imgs):
    v = model.visual
    x = v.conv1(imgs)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([v.class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device), x], 1)
    x = v.ln_pre(x + v.positional_embedding).permute(1, 0, 2)
    x = v.transformer(x).permute(1, 0, 2)
    return v.ln_post(x[:, 0])


@torch.no_grad()
def extract(split):
    dl = torch.utils.data.DataLoader(eval_sets[split], batch_size=256, num_workers=4)
    hs = []
    with torch.autocast("cuda", dtype=torch.float16):
        for x, _ in dl:
            hs.append(visual_h(x.to(DEV)).float())
    return torch.cat(hs)


def evaluate(tag):
    model.eval()
    Htr, Hte = extract("train"), extract("test")
    ytr = torch.tensor(eval_sets["train"].targets, device=DEV); yte = torch.tensor(eval_sets["test"].targets, device=DEV)
    z = torch.nn.functional.normalize(Hte @ model.visual.proj, dim=-1)
    row = {"exp": "E2.0", "tag": tag, "text_head_acc": round((z @ Tt.T).argmax(1).eq(yte).float().mean().item() * 100, 2)}
    for M in (None, 10000):
        st = RPStats(Htr.shape[1], M, seed=0); st.add(Htr, ytr)
        sol = gcv_solve(st.G, st.C, st.N, lam_grid())
        row[f"last_{'ridge' if M is None else 'rp10k'}"] = round(
            (st.scores(Hte, sol["W"]).argmax(1) == yte).float().mean().item() * 100, 2)
        row[f"lam_{'ridge' if M is None else 'rp10k'}"] = sol["lam"]
        del st, sol; torch.cuda.empty_cache()
    row["elapsed_min"] = round((time.time() - t0) / 60, 1)
    open(f"{OUT}/e20.jsonl", "a").write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


open(f"{OUT}/e20.jsonl", "w").close()
evaluate("epoch0_frozen")          # sanity: must reproduce P0 (RP10k ~82.9 with GCV)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
steps = EPOCHS * len(train_dl)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05, anneal_strategy="cos")
scaler = torch.cuda.amp.GradScaler()
for ep in range(EPOCHS):
    model.train()
    for i, (x, y) in enumerate(train_dl):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            z = torch.nn.functional.normalize(visual_h(x) @ model.visual.proj, dim=-1)
            loss = torch.nn.functional.cross_entropy(100 * z @ Tt.T, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if i % 200 == 0:
            print(f"ep {ep + 1} it {i}/{len(train_dl)} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    evaluate(f"epoch{ep + 1}")
os.system(f"rm -rf {OUT}/data")
print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)
