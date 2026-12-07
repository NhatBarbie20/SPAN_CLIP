# SPAN-CLIP analytic heads (PLAN.md v0.3, section C1). Single source of truth; Kaggle job scripts are built by
# concatenating this file with a job file (see spanclip/build.sh).
#
# RP-ridge head with exact, exemplar-free GCV (Prop. C1.1) and generalized-ridge text prior (C1.2).
import math
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F64 = torch.float64


def lam_grid(lo=-3, hi=7, n=41):
    return torch.logspace(lo, hi, n, dtype=F64)


class RPStats:
    """Accumulates G = sum psi psi^T, C = sum psi y^T, N, and sum of z (for mu_Z) — all order-invariant sums.
    psi(x) = [ReLU(h R) ; z / sqrt(r)] when use_z, else ReLU(h R) (or h itself when M is None)."""

    def __init__(self, d_in, M, seed=0, z_dim=0, n_cls=100):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.R = None if M is None else torch.randn(d_in, M, device=DEV, generator=g)
        self.Mf = d_in if M is None else M
        self.zd = z_dim
        D = self.Mf + z_dim
        self.D, self.K = D, n_cls
        self.G = torch.zeros(D, D, device=DEV, dtype=F64)
        self.C = torch.zeros(D, n_cls, device=DEV, dtype=F64)
        self.N = 0
        self.zsum = torch.zeros(max(z_dim, 1), device=DEV, dtype=F64)

    def phi(self, H, Z=None):
        P = H if self.R is None else torch.relu(H @ self.R)
        if self.zd:
            P = torch.cat([P, Z], 1)
        return P

    def add(self, H, y, Z=None, bs=4096):
        for i in range(0, len(H), bs):
            P = self.phi(H[i:i + bs], None if Z is None else Z[i:i + bs]).double()
            self.G += P.T @ P
            self.C += P.T @ torch.nn.functional.one_hot(y[i:i + bs], self.K).double()
        self.N += len(H)
        if self.zd:
            self.zsum += Z.double().sum(0)

    def scores(self, H, W, Z=None, bs=4096):
        return torch.cat([self.phi(H[i:i + bs], None if Z is None else Z[i:i + bs]).float() @ W.float()
                          for i in range(0, len(H), bs)])


def gcv_solve(G, C, N, lams, W0=None, eig=None):
    """Exact GCV for multi-output ridge from sufficient statistics (Prop. C1.1), optional prior mean W0:
        W = W0 + (G + lam I)^-1 (C - G W0)
    With Y~ = Y - Psi W0:  ||Y~||^2 = N - 2 tr(W0^T C) + tr(W0^T G W0),  Psi^T Y~ = C - G W0.
    RSS(lam) = ||Y~||^2 - sum_i ||c_i||^2 (e_i + 2 lam)/(e_i + lam)^2,  df = sum e_i/(e_i+lam),
    GCV = N RSS / (N - df)^2.  Returns dict with best lam, W, gcv curve, and (optionally) eigen-cache."""
    if eig is None:
        e, V = torch.linalg.eigh(G)
        e = e.clamp_min(0)
    else:
        e, V = eig                                  # reuse decomposition (same G, different prior mean)
    if W0 is None:
        Ct, yy = C, float(N)
    else:
        Ct = C - G @ W0
        yy = float(N) - 2 * (W0 * C).sum().item() + (W0 * (G @ W0)).sum().item()
    Ch = V.T @ Ct                                   # D x K
    cn = (Ch ** 2).sum(1)                           # ||c_i||^2
    L = lams.to(G.device)[:, None]                  # n_lam x 1
    # Numerically stable RSS (needed when D >= N, e.g. M=10k features vs 1k-5k samples in early tasks):
    #   RSS = ||(I-P)Y||^2 + sum_{e_i>0} ||c_i||^2 lam^2 / (e_i (e_i+lam)^2)
    # using 1/e - (e+2lam)/(e+lam)^2 = lam^2/(e(e+lam)^2); all terms >= 0, so no catastrophic cancellation.
    pos = e > e.max() * 1e-12
    resid0 = max(yy - float((cn[pos] / e[pos]).sum()), 0.0)          # ||(I-P)Y||^2, lambda-independent
    ep, cp = e[pos][None], cn[pos][None]
    rss = resid0 + (cp * L ** 2 / (ep * (ep + L) ** 2)).sum(1)
    df = (e[None] / (e[None] + L)).sum(1)
    gcv = N * rss / (N - df) ** 2
    k = int(torch.argmin(gcv))
    lam = float(lams[k])
    W = V @ (Ch / (e + lam)[:, None])
    if W0 is not None:
        W = W + W0
    return {"lam": lam, "W": W, "gcv": gcv.cpu().numpy(), "rss": rss.cpu().numpy(), "df": df.cpu().numpy(),
            "e": e, "V": V, "Ch": Ch, "W0": W0}


def weights_for(sol, lam):
    W = sol["V"] @ (sol["Ch"] / (sol["e"] + lam)[:, None])
    return W if sol["W0"] is None else W + sol["W0"]


def oracle_accs(sol, P_test, y_test_idx, lams):
    """Test accuracy for every lam (diagnostic upper bound only — never used for reporting a method)."""
    PV = P_test.float() @ sol["V"].float()          # n x D
    Ch, e = sol["Ch"].float(), sol["e"].float()
    base = 0 if sol["W0"] is None else P_test.float() @ sol["W0"].float()
    out = []
    for lam in lams:
        s = PV @ (Ch / (e + float(lam))[:, None]) + base
        out.append((s.argmax(1) == y_test_idx).float().mean().item() * 100)
    return np.array(out)


def forgetting(A):
    T = A.shape[0]
    fr = [np.mean([A[:t, j].max() - A[t, j] for j in range(t)]) for t in range(1, T)]
    return fr


def task_split(order, inc, ytr, yte):
    order_t = torch.tensor(order, device=DEV)
    rank = torch.empty(100, dtype=torch.long, device=DEV)
    rank[order_t] = torch.arange(100, device=DEV)
    return order_t, rank[ytr] // inc, rank[yte] // inc, 100 // inc


REPO_ORDER = [87, 0, 52, 58, 44, 91, 68, 97, 51, 15, 94, 92, 10, 72, 49, 78, 61, 14, 8, 86, 84, 96, 18, 24,
              32, 45, 88, 11, 4, 67, 69, 66, 77, 47, 79, 93, 29, 50, 57, 83, 17, 81, 41, 12, 37, 59, 25, 20,
              80, 73, 1, 28, 6, 46, 62, 82, 53, 9, 31, 75, 38, 63, 33, 74, 27, 22, 36, 3, 16, 21, 60, 19, 70,
              90, 89, 43, 5, 42, 65, 76, 40, 30, 23, 85, 2, 95, 56, 48, 71, 64, 98, 13, 99, 7, 34, 55, 54, 26,
              35, 39]
ORDERS = {"repo": REPO_ORDER,
          "seed1993": np.random.RandomState(1993).permutation(100).tolist(),
          "seed0": np.random.RandomState(0).permutation(100).tolist()}


def run_incremental(Htr, ytr, Hte, yte, order, inc, M, seed=0, lams=None, oracle=False,
                    Ztr=None, Zte=None, T=None, prior=None, rs=(1.0,), ss=(0.0,), poe=None, log=None):
    """Class-incremental run of the RP-ridge head with GCV-selected hyper-parameters.
    prior: None | 'noshift' | 'shift' (C1.2; requires Ztr/Zte/T). rs = lam2/lam1 ratios, ss = prior scales.
    poe: list of a-values for late fusion with zero-shot (C1.3; requires Zte, T)."""
    lams = lam_grid() if lams is None else lams
    order_t, ttr, tte, ntask = task_split(order, inc, ytr, yte)
    use_z = prior is not None
    st = RPStats(Htr.shape[1], M, seed=seed, z_dim=(Ztr.shape[1] if use_z else 0))
    A = np.zeros((ntask, ntask)); accs, picks, oracle_rows = [], [], []
    poe_accs = {a: [] for a in (poe or [])}
    for t in range(ntask):
        m = ttr == t
        st.add(Htr[m], ytr[m], Ztr[m] if use_z else None)
        seen = order_t[:(t + 1) * inc]
        mte = tte <= t
        yt = yte[mte]
        y_idx = (yt[:, None] == seen[None]).float().argmax(1)
        C = st.C[:, seen]
        if not use_z:
            sol = gcv_solve(st.G, C, st.N, lams)
            pick = {"lam": sol["lam"]}
            W = sol["W"]
            S = st.scores(Hte[mte], W)
        else:
            best = None
            muZ = st.zsum / st.N
            Ts = T[seen].double()
            if prior == "shift":
                Ts = torch.nn.functional.normalize(Ts - Ts.mean(0) + muZ, dim=-1)
            for r in rs:
                Dg = torch.ones(st.D, device=DEV, dtype=F64); Dg[st.Mf:] = 1 / math.sqrt(r)
                Gr, Cr = st.G * Dg[:, None] * Dg[None], C * Dg[:, None]
                e_, V_ = torch.linalg.eigh(Gr)
                eig = (e_.clamp_min(0), V_)
                for s in ss:
                    W0 = None
                    if s > 0:
                        W0 = torch.zeros(st.D, len(seen), device=DEV, dtype=F64)
                        W0[st.Mf:] = math.sqrt(r) * s * Ts.T
                    sol = gcv_solve(Gr, Cr, st.N, lams, W0=W0, eig=eig)
                    g = float(sol["gcv"].min())
                    if best is None or g < best[0]:
                        best = (g, r, s, sol, Dg)
            _, r, s, sol, Dg = best
            pick = {"lam": sol["lam"], "r": r, "s": s}
            W = sol["W"] * Dg[:, None]                # back to un-scaled feature space
            S = st.scores(Hte[mte], W, Zte[mte])
        picks.append(pick)
        pred = S.argmax(1)
        accs.append((pred == y_idx).float().mean().item() * 100)
        tt = tte[mte]
        for j in range(t + 1):
            A[t, j] = (pred[tt == j] == y_idx[tt == j]).float().mean().item() * 100
        if oracle and not use_z:
            P = st.phi(Hte[mte])
            oa = oracle_accs(sol, P, y_idx, lams)
            oracle_rows.append(float(oa.max()))
        if poe:
            cs = 100 * Zte[mte] @ T[seen].T
            beta = calib_beta(st, Htr[m], ytr[m], seen, W)
            for a in poe:
                f = torch.log_softmax(beta * S, 1) + a * torch.log_softmax(cs, 1)
                poe_accs[a].append((f.argmax(1) == y_idx).float().mean().item() * 100)
        if log:
            log(f"  t={t + 1}/{ntask} acc={accs[-1]:.2f} {pick}")
    fr = forgetting(A)
    out = {"avg": round(float(np.mean(accs)), 2), "last": round(accs[-1], 2),
           "avg_fr": round(float(np.mean(fr)), 2) if fr else 0.0, "last_fr": round(float(fr[-1]), 2) if fr else 0.0,
           "acc_per_step": [round(a, 2) for a in accs], "picks": picks}
    if oracle_rows:
        out["oracle_avg"] = round(float(np.mean(oracle_rows)), 2); out["oracle_last"] = round(oracle_rows[-1], 2)
    if poe:
        out["poe"] = {str(a): {"avg": round(float(np.mean(v)), 2), "last": round(v[-1], 2)} for a, v in poe_accs.items()}
    return out, (S, y_idx)


def calib_beta(st, H, y, seen, W, betas=(0.3, 1, 3, 10, 30, 100)):
    """Temperature for ridge outputs: minimise NLL on current-task training samples (1-parameter fit)."""
    S = st.scores(H, W)
    yi = (y[:, None] == seen[None]).float().argmax(1)
    nll = [torch.nn.functional.cross_entropy(b * S, yi).item() for b in betas]
    return betas[int(np.argmin(nll))]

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
