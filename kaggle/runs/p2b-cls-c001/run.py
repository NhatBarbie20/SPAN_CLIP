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

# ===================== P2: continual adaptation + analytic head (PLAN v0.6, section C3.3) =====================
# MODE "P2a": LoRA trained on task 1 only, then frozen -> analytic head is exact (equals joint head on those feats)
# MODE "P2b": LoRA trained on every task with SOFT SPECTRAL PROJECTION (C2) applied to the *post-optimizer* update
#             of both LoRA factors; old-class head statistics are kept (stale), drift bounded by eps (C3.1).
#             C_EPS = None -> no projection (plain sequential LoRA fine-tuning, the "eps = inf" baseline).
# Head everywhere: multi-layer CLS (blocks 8-12, LN + L2 each, concat 3840-d) -> RP M=10k -> ridge, lam by GCV.
import json, math, os, subprocess, sys, time
CFG = {"MODE": "P2b", "SPLITS": [10, 2], "C_EPS": 0.01, "CLS_COV": True, "TAG": "cls-c001"}
subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git", shell=True, check=True)
import torch.nn as nn
import torchvision, clip
from torchvision import transforms as Tf

OUT = "/kaggle/working"
EPOCHS, LR, RANK, ALPHA, BS, M_RP = 3, 1e-3, 8, 16, 64, 10000
LAYERS = [8, 9, 10, 11, 12]
S_IMGS_PER_TASK = 1000          # images of the just-finished task used to accumulate input covariances
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
res_path = f"{OUT}/p2_{CFG['TAG']}.jsonl"
open(res_path, "w").close()


def save(row):
    row.update({"mode": CFG["MODE"], "tag": CFG["TAG"], "c_eps": CFG["C_EPS"], "elapsed_min": round((time.time() - t0) / 60, 1)})
    open(res_path, "a").write(json.dumps(row) + "\n")
    log(json.dumps({k: v for k, v in row.items() if k not in ("acc_per_step", "picks", "drift_per_task", "keep_ratio")}))


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        d = base.in_features
        self.S = torch.zeros(d, d, device=base.weight.device, dtype=F64)   # sum x x^T over old tokens
        self.n = 0
        self.S_cls = torch.zeros(d, d, device=base.weight.device, dtype=F64)  # sum over the CLS token only (P2b-cls)
        self.n_cls = 0
        self.P_in = None          # (I + Sbar/eps)^-1, fixed during a task
        self.Sbar = None
        self.eps = None
        self.collect = False

    def forward(self, x):
        if self.collect:
            f = x.detach().reshape(-1, x.shape[-1]).float()
            self.S += (f.T @ f).double(); self.n += f.shape[0]
            c = x.detach()[0].float()                       # CLIP is LND: token 0 is CLS -> (B, d)
            self.S_cls += (c.T @ c).double(); self.n_cls += c.shape[0]
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def build_model():
    model, preprocess = clip.load("ViT-B/16", device=DEV)
    model = model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    loras = []
    for blk in model.visual.transformer.resblocks:
        blk.mlp.c_fc = LoRALinear(blk.mlp.c_fc, RANK, ALPHA)
        blk.mlp.c_proj = LoRALinear(blk.mlp.c_proj, RANK, ALPHA)
        loras += [blk.mlp.c_fc, blk.mlp.c_proj]
    return model, preprocess, loras


def visual(model, imgs, feats=True):
    v = model.visual
    x = v.conv1(imgs)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([v.class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device), x], 1)
    x = v.ln_pre(x + v.positional_embedding).permute(1, 0, 2)
    cls = []
    for i, blk in enumerate(v.transformer.resblocks):
        x = blk(x)
        if feats and i + 1 in LAYERS:
            c = x[0].float()
            cls.append(torch.nn.functional.normalize(torch.nn.functional.layer_norm(c, c.shape[-1:]), dim=-1))
    z = torch.nn.functional.normalize(v.ln_post(x[0]) @ v.proj, dim=-1)
    return z, (torch.cat(cls, 1) if feats else None)


# ---------------------------------------------------------------- data
model, preprocess, loras = build_model()
norm = preprocess.transforms[-1]
train_tf = Tf.Compose([Tf.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=Tf.InterpolationMode.BICUBIC),
                       Tf.RandomHorizontalFlip(), Tf.ToTensor(), norm])
ds_aug = torchvision.datasets.CIFAR100(f"{OUT}/data", train=True, download=True, transform=train_tf)
ds_tr = torchvision.datasets.CIFAR100(f"{OUT}/data", train=True, transform=preprocess)
ds_te = torchvision.datasets.CIFAR100(f"{OUT}/data", train=False, transform=preprocess)
classnames = [c.replace("_", " ") for c in ds_tr.classes]
ytr_all = torch.tensor(ds_tr.targets, device=DEV); yte_all = torch.tensor(ds_te.targets, device=DEV)
with torch.no_grad():
    TXT = torch.nn.functional.normalize(
        model.encode_text(clip.tokenize([f"a good photo of a {c}." for c in classnames]).to(DEV)).float(), dim=-1)
log("data ready")


@torch.no_grad()
def extract(ds, idx):
    model.eval()
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=256, num_workers=4)
    out = []
    with torch.autocast("cuda", dtype=torch.float16):
        for x, _ in dl:
            out.append(visual(model, x.to(DEV))[1].float())
    return torch.cat(out)


@torch.no_grad()
def collect_cov(idx):
    """Accumulate S = sum x x^T of every LoRA layer input over all tokens of (a subset of) the finished task."""
    model.eval()
    for m in loras: m.collect = True
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_tr, idx.tolist()), batch_size=128, num_workers=4)
    for x, _ in dl:
        visual(model, x.to(DEV), feats=False)        # fp32 for clean statistics
    for m in loras: m.collect = False


def refresh_projectors(c_eps):
    for m in loras:
        if m.n == 0 or c_eps is None:
            m.P_in = None; continue
        Sbar = (m.S / m.n).float()
        if CFG.get("CLS_COV"):
            # P2b-cls: the head reads CLS tokens, but 196/197 tokens are patches -> add the CLS-only mean
            # covariance with equal weight, so CLS directions are protected as much as all tokens together.
            Sbar = Sbar + (m.S_cls / m.n_cls).float()
        e, U = torch.linalg.eigh(Sbar)
        e = e.clamp_min(0)
        m.eps = c_eps * float(e.sum()) / e.numel()       # eps relative to the mean eigenvalue of Sbar
        m.P_in = (U * (m.eps / (m.eps + e))) @ U.T        # (I + Sbar/eps)^-1  (Prop. C2.1)
        m.Sbar = Sbar


def project_(snap, c_eps, stats):
    """Replace each LoRA factor update Delta0 (post-optimizer) by its soft projection (C2):
       A (r x d_in): Delta_A <- Delta_A (I + Sbar/eps)^-1           inputs of A are x
       B (d_out x r): Delta_B <- Delta_B (I + S_B/eps_B)^-1, S_B = s^2 A Sbar A^T   inputs of B are s*A x"""
    with torch.no_grad():
        for m, (A0, B0) in zip(loras, snap):
            if m.P_in is None:
                continue
            dA, dB = m.A - A0, m.B - B0
            pA = dA @ m.P_in
            SB = (m.scale ** 2) * (m.A @ m.Sbar @ m.A.T)
            eB, UB = torch.linalg.eigh(SB)
            eB = eB.clamp_min(0)
            epsB = c_eps * float(eB.sum()) / eB.numel() + 1e-12
            pB = dB @ ((UB * (epsB / (epsB + eB))) @ UB.T)
            stats[0] += float(pA.norm() ** 2 + pB.norm() ** 2); stats[1] += float(dA.norm() ** 2 + dB.norm() ** 2)
            m.A.copy_(A0 + pA); m.B.copy_(B0 + pB)


@torch.no_grad()
def neg_sim(idx_sub, cls_t):
    """MG-CLIP Eq.2: mean cosine between images and the texts of the NEGATIVE classes (seen classes = cls_t only;
    future class names are unknown in CIL). Computed on clean (non-augmented) task images."""
    model.eval()
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_tr, idx_sub.tolist()), batch_size=256, num_workers=4)
    T_t, tot, n = TXT[cls_t], 0.0, 0
    with torch.autocast("cuda", dtype=torch.float16):
        for x, y in dl:
            s = visual(model, x.to(DEV), feats=False)[0].float() @ T_t.T          # B x K
            pos = (y.to(DEV)[:, None] == cls_t[None]).float()
            tot += float(((s * (1 - pos)).sum(1) / (1 - pos).sum(1)).sum()); n += len(y)
    return tot / n


def train_task(cls_t, c_eps, frac=1.0, gap_tau=None):
    """Intra-task CE on the text classifier restricted to the current task's classes (old logits masked).
    frac: fraction of the EPOCHS budget (P2a-prop).  gap_tau: MG-CLIP gap rule (C4) — evaluate the relative drift
    of the negative similarity |neg - neg0|/neg0 every few steps, stop at the first violation of tau and restore
    the last parameters that satisfied it (P2a-gap)."""
    idx = torch.nonzero(torch.isin(ytr_all, cls_t)).squeeze(1)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_aug, idx.tolist()), batch_size=BS, shuffle=True,
                                     num_workers=4, drop_last=len(idx) > BS)
    params = [p for m in loras for p in (m.A, m.B)]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = max(1, int(round(EPOCHS * frac * len(dl))))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.cuda.amp.GradScaler()
    remap = torch.full((100,), -1, device=DEV, dtype=torch.long); remap[cls_t] = torch.arange(len(cls_t), device=DEV)
    T_t = TXT[cls_t]
    keep = [0.0, 0.0]
    gap_log, used = [], steps
    if gap_tau is not None:
        idx_sub = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(1))[:500].to(DEV)]
        neg0 = neg_sim(idx_sub, cls_t)
        good = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
        chk = max(1, len(dl) // 4)
    model.train()
    step, stop, loss = 0, False, torch.tensor(0.0)
    while step < steps and not stop:
        for x, y in dl:
            x, y = x.to(DEV), remap[y.to(DEV)]
            with torch.autocast("cuda", dtype=torch.float16):
                z, _ = visual(model, x, feats=False)
                loss = torch.nn.functional.cross_entropy(100 * z @ T_t.T, y)
            snap = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras] if c_eps is not None else None
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if c_eps is not None:
                project_(snap, c_eps, keep)
            step += 1
            if gap_tau is not None and (step % chk == 0 or step == steps):
                d = abs(neg_sim(idx_sub, cls_t) - neg0) / abs(neg0)
                gap_log.append((step, round(d, 4)))
                model.train()
                if d > gap_tau:
                    with torch.no_grad():
                        for m, (A_, B_) in zip(loras, good):
                            m.A.copy_(A_); m.B.copy_(B_)
                    used, stop = gap_log[-2][0] if len(gap_log) > 1 else 0, True
                    break
                good = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
            if step >= steps:
                break
    for p in params: p.requires_grad_(False)
    model.eval()
    info = {"steps_budget": steps, "steps_used": used, "gap_log": gap_log}
    return (math.sqrt(keep[0] / keep[1]) if keep[1] > 0 else 1.0), float(loss), info


def reset_lora():
    for m in loras:
        with torch.no_grad():
            nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); m.B.zero_()
        m.S.zero_(); m.n = 0; m.S_cls.zero_(); m.n_cls = 0; m.P_in = None; m.Sbar = None


# ---------------------------------------------------------------- runs
for inc in CFG["SPLITS"]:
    reset_lora()
    torch.manual_seed(0)
    order_t, ttr, tte, ntask = task_split(REPO_ORDER, inc, ytr_all, yte_all)
    if CFG["MODE"].startswith("P2a"):
        # P2a: full budget; P2a-gap: MG-CLIP gap rule (tau=10%); P2a-prop: budget proportional to #classes (inc/10)
        kw = {"P2a": {}, "P2a-gap": {"gap_tau": 0.10}, "P2a-prop": {"frac": inc / 10}}[CFG["MODE"]]
        keep, loss, info = train_task(order_t[:inc], None, **kw)
        log(f"{CFG['MODE']} T={ntask}: task 1 ({inc} classes) loss {loss:.3f} steps {info['steps_used']}/{info['steps_budget']} gap {info['gap_log']}")
        Utr = extract(ds_tr, torch.arange(len(ds_tr))); Ute = extract(ds_te, torch.arange(len(ds_te)))
        r, _ = run_incremental(Utr, ytr_all, Ute, yte_all, REPO_ORDER, inc, M=M_RP, oracle=True)
        save({"exp": CFG["MODE"], "tasks": ntask, "M": M_RP, **info, **r})
        del Utr, Ute; torch.cuda.empty_cache()
        continue

    # ---------------- P2b: continual adaptation (+ soft projection) with stale head statistics
    st = RPStats(len(LAYERS) * 768, M_RP, seed=0)
    A = np.zeros((ntask, ntask)); accs, picks, keeps = [], [], []
    U_at_learn = {}                                  # diagnostic only: test features when each task was learned
    for t in range(ntask):
        cls_t = order_t[t * inc:(t + 1) * inc]
        refresh_projectors(CFG["C_EPS"])
        keep, loss, _ = train_task(cls_t, CFG["C_EPS"])
        keeps.append(round(keep, 4))
        idx_t = torch.nonzero(ttr == t).squeeze(1)
        st.add(extract(ds_tr, idx_t), ytr_all[idx_t])          # new-task stats with the CURRENT backbone
        sub = idx_t[torch.randperm(len(idx_t), generator=torch.Generator().manual_seed(t))[:S_IMGS_PER_TASK].to(DEV)]
        collect_cov(sub)                                     # covariances for the next tasks' projection
        seen = order_t[:(t + 1) * inc]
        idx_te = torch.nonzero(tte <= t).squeeze(1)
        Ute = extract(ds_te, idx_te)
        U_at_learn[t] = (idx_te[tte[idx_te] == t], Ute[tte[idx_te] == t].half())
        sol = gcv_solve(st.G, st.C[:, seen], st.N, lam_grid())
        yt = yte_all[idx_te]; y_idx = (yt[:, None] == seen[None]).float().argmax(1)
        pred = st.scores(Ute, sol["W"]).argmax(1)
        accs.append((pred == y_idx).float().mean().item() * 100); picks.append(sol["lam"])
        tt = tte[idx_te]
        for j in range(t + 1):
            A[t, j] = (pred[tt == j] == y_idx[tt == j]).float().mean().item() * 100
        log(f"T={ntask} task {t + 1}/{ntask} acc {accs[-1]:.2f} lam {sol['lam']:.3g} keep {keep:.3f} loss {loss:.3f}")
        del sol; torch.cuda.empty_cache()
    fr = forgetting(A)
    row = {"exp": "P2b", "tasks": ntask, "M": M_RP, "avg": round(float(np.mean(accs)), 2), "last": round(accs[-1], 2),
           "avg_fr": round(float(np.mean(fr)), 2), "last_fr": round(float(fr[-1]), 2),
           "acc_per_step": [round(a, 2) for a in accs], "picks": picks, "keep_ratio": keeps}
    # ---- diagnostics (use test images / all train images ONLY to measure, never to train or build the head)
    drift = []
    for j, (ij, Uj) in U_at_learn.items():
        Unow = extract(ds_te, ij)
        drift.append(float(((Unow - Uj.float()).norm(dim=1) / Uj.float().norm(dim=1)).mean()))
    row["drift_per_task"] = [round(d, 4) for d in drift]
    row["drift_mean_old"] = round(float(np.mean(drift[:-1])), 4) if len(drift) > 1 else 0.0
    st2 = RPStats(len(LAYERS) * 768, M_RP, seed=0)
    st2.add(extract(ds_tr, torch.arange(len(ds_tr))), ytr_all)
    sol2 = gcv_solve(st2.G, st2.C[:, order_t], st2.N, lam_grid())
    Ute = extract(ds_te, torch.arange(len(ds_te)))
    y_idx = (yte_all[:, None] == order_t[None]).float().argmax(1)
    row["last_refreshed_stats"] = round((st2.scores(Ute, sol2["W"]).argmax(1) == y_idx).float().mean().item() * 100, 2)
    save(row)
    del st, st2, sol2, Ute; torch.cuda.empty_cache()

os.system(f"rm -rf {OUT}/data")
log("TOTAL")
