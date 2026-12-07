
# ===================== P2: continual adaptation + analytic head (PLAN v0.6, section C3.3) =====================
# MODE "P2a": LoRA trained on task 1 only, then frozen -> analytic head is exact (equals joint head on those feats)
# MODE "P2b": LoRA trained on every task with SOFT SPECTRAL PROJECTION (C2) applied to the *post-optimizer* update
#             of both LoRA factors; old-class head statistics are kept (stale), drift bounded by eps (C3.1).
#             C_EPS = None -> no projection (plain sequential LoRA fine-tuning, the "eps = inf" baseline).
# Head everywhere: multi-layer CLS (blocks 8-12, LN + L2 each, concat 3840-d) -> RP M=10k -> ridge, lam by GCV.
import json, math, os, subprocess, sys, time
CFG = {"MODE": "P2b", "SPLITS": [10, 2], "C_EPS": None, "TAG": "seqft"}
if not os.environ.get("SPAN_NOPIP"):                            # server runs (env cl_clip) already have clip
    subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git", shell=True, check=True)
import torch.nn as nn
import torchvision, clip
from torchvision import transforms as Tf

# ---- multi-dataset / multi-backbone (PLAN 4.11). Defaults reproduce every earlier CIFAR-100 / OpenAI job exactly.
if CFG.get("GPU_FRAC"):                          # hard cap for a light 3rd job: it OOMs itself, never its neighbours
    torch.cuda.set_per_process_memory_fraction(CFG["GPU_FRAC"])
GCV_DF_FRAC = CFG.get("GCV_DF_FRAC", 1.0)     # see gcv_solve; protocol-B small datasets need < 1
GAP_T1 = CFG.get("GAP_T1")                     # MG-CLIP-style gap rule at task 1. Default None since 03/12 (rule dropped:
#                                                unstable on a 100-class first task, REPORT S2.0); 0.10 reproduces older runs
SEL_S = CFG.get("SEL_S")                       # S2.2: grid of update scales; s_t (t >= 2) chosen by simulated-forgetting accuracy
SEL_HOLD = float(CFG.get("SEL_HOLD", 0.1))     # S2.2: fraction of train images kept out of LoRA training (selection only)
SEL_M, SEL_NP = int(CFG.get("SEL_M", 2000)), 200   # S2.2: RP width / pseudo-samples per class of the selection heads
HOLD_IDX = None
KEEP_A = bool(CFG.get("KEEP_A", False))        # S2.1: per-task LoRA branch, A fixed from the softly projected gradient, train B, merge
KEEP_A_NB = int(CFG.get("KEEP_A_NB", 8))       # S2.1: batches used to estimate the full-weight gradient
GAP_CHK = CFG.get("GAP_CHK")                   # max steps between gap checks (default: 4 checks per epoch)
GCV_NEFF = CFG.get("GCV_NEFF", False)          # GCV with the Kish effective sample size (needed with class weights)
CLS_BAL = CFG.get("CLS_BAL")                   # None | "mean" | number: equal total weight per class in the head (S1.3)
TXT_POE = CFG.get("TXT_POE", False)            # PA.6: fuse the h125 head with CLIP zero-shot, weight chosen by LOO
DATASET = CFG.get("DATASET", "cifar100")       # cifar100 | C3Box ImageFolder names: imagenetr cub200 aircraft cars ...
BACKBONE = CFG.get("BACKBONE", "openai")       # openai (OpenAI CLIP, clip package) | laion400m (open_clip laion400m_e32)
INIT_CLS = CFG.get("INIT_CLS")                 # None -> B0 Inc<inc>; int -> B<init> Inc<inc> (C3Box "B-half")
SMOKE = CFG.get("SMOKE")                       # dict(max_per_class=, max_tasks=) for CPU smoke tests only
BATCH_FIRST = False                            # open_clip transformers are (N, L, D); OpenAI clip is (L, N, D)

OUT = os.environ.get("SPAN_OUT", "/kaggle/working")
DATA = os.environ.get("SPAN_DATA", f"{OUT}/data")             # shared dataset dir on the server: never deleted
EPOCHS, LR, RANK, ALPHA, BS, M_RP = 3, 1e-3, 8, 16, 64, 10000
if SMOKE:                        # CPU smoke test only: small RP head, 1 epoch (never used for reported numbers)
    M_RP, EPOCHS = SMOKE.get("M", 512), 1
LAYERS = [8, 9, 10, 11, 12]
S_IMGS_PER_TASK = 1000          # images of the just-finished task used to accumulate input covariances
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
res_path = f"{OUT}/p2_{CFG['TAG']}.jsonl"
open(res_path, "w").close()


def save(row):
    row.update({"mode": CFG["MODE"], "tag": CFG["TAG"], "c_eps": CFG.get("C_EPS"), "dataset": DATASET, "backbone": BACKBONE,
                "order": CFG.get("ORDER", "repo" if DATASET == "cifar100" else "seed1993"), "init_cls": INIT_CLS, "elapsed_min": round((time.time() - t0) / 60, 1)})
    open(res_path, "a").write(json.dumps(row) + "\n")
    log(json.dumps({k: v for k, v in row.items() if k not in ("acc_per_step", "picks", "drift_per_task", "keep_ratio", "comp_log")}))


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
        self.old = None           # H3: (A, B) of theta_{t-1}, used when use_old is set (no-grad reference pass)
        self.use_old = False
        # S2.1: merged updates of finished tasks (W_eff = W + D + scale B A); also the probe for dL/dW (D.grad)
        self.D = nn.Parameter(torch.zeros(base.out_features, d, device=base.weight.device), requires_grad=False) if KEEP_A else None

    def forward(self, x):
        out = self.base(x)
        if self.D is not None:
            out = out + x @ self.D.T
        if self.use_old:
            A, B = self.old
            return out + (x @ A.T @ B.T) * self.scale
        if self.collect:
            f = x.detach().reshape(-1, x.shape[-1]).float()
            self.S += (f.T @ f).double(); self.n += f.shape[0]
            c = (x.detach()[:, 0] if BATCH_FIRST else x.detach()[0]).float()   # token 0 is CLS -> (B, d)
            self.S_cls += (c.T @ c).double(); self.n_cls += c.shape[0]
        return out + (x @ self.A.T @ self.B.T) * self.scale


def build_model():
    global BATCH_FIRST, tokenize
    if BACKBONE == "openai":
        model, preprocess = clip.load("ViT-B/16", device=DEV)
        tokenize = clip.tokenize
    elif BACKBONE == "laion400m":                     # same weights as C3Box / VIS / BOFA / AREA / PACE
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion400m_e32", device=DEV)
        tokenize = open_clip.get_tokenizer("ViT-B-16")
        BATCH_FIRST = bool(getattr(model.visual.transformer, "batch_first", False))
    else:
        raise ValueError(BACKBONE)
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
    x = v.ln_pre(x + v.positional_embedding)
    if not BATCH_FIRST:
        x = x.permute(1, 0, 2)
    tok0 = (lambda h: h[:, 0]) if BATCH_FIRST else (lambda h: h[0])
    cls = []
    for i, blk in enumerate(v.transformer.resblocks):
        x = blk(x)
        if feats and i + 1 in LAYERS:
            c = tok0(x).float()
            cls.append(torch.nn.functional.normalize(torch.nn.functional.layer_norm(c, c.shape[-1:]), dim=-1))
    z = torch.nn.functional.normalize(v.ln_post(tok0(x)) @ v.proj, dim=-1)
    return z, (torch.cat(cls, 1) if feats else None)


# ---------------------------------------------------------------- data
model, preprocess, loras = build_model()
norm = preprocess.transforms[-1]
train_tf = Tf.Compose([Tf.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=Tf.InterpolationMode.BICUBIC),
                       Tf.RandomHorizontalFlip(), Tf.ToTensor(), norm])
if DATASET == "cifar100":
    ds_aug = torchvision.datasets.CIFAR100(DATA, train=True, download=True, transform=train_tf)
    ds_tr = torchvision.datasets.CIFAR100(DATA, train=True, transform=preprocess)
    ds_te = torchvision.datasets.CIFAR100(DATA, train=False, transform=preprocess)
    classnames = [c.replace("_", " ") for c in ds_tr.classes]
else:
    # C3Box layout: <C3BOX_DATA>/<name>/{train,val}/<class folder>/*.jpg; class names from C3Box utils/labels.json,
    # whose list order equals the sorted ImageFolder class index (checked by tools/check_c3box_data.py).
    root = os.path.join(os.environ.get("C3BOX_DATA", os.path.join(DATA, "..", "c3box")), DATASET)
    ds_aug = torchvision.datasets.ImageFolder(os.path.join(root, "train"), transform=train_tf)
    ds_tr = torchvision.datasets.ImageFolder(os.path.join(root, "train"), transform=preprocess)
    _te = "val" if os.path.isdir(os.path.join(root, "val")) else "test"      # C3Box archives use either name
    ds_te = torchvision.datasets.ImageFolder(os.path.join(root, _te), transform=preprocess)
    _lab = json.load(open(os.environ.get("C3BOX_LABELS", os.path.expanduser("~/CL_CLIP/third_party/C3Box/utils/labels.json"))))
    _xp = os.path.expanduser("~/CL_CLIP/data/extra_labels.json")             # datasets outside C3Box (e.g. tinyimagenet)
    if DATASET not in _lab and os.path.exists(_xp):
        _lab = json.load(open(_xp))
    if DATASET in _lab and len(_lab[DATASET]) == len(ds_tr.classes):
        classnames = [c.replace("_", " ") for c in _lab[DATASET]]
    else:                                   # e.g. C3Box cars: labels.json lists 102 names for 100 class folders
        classnames = [c.split(".", 1)[-1].replace("_", " ") for c in ds_tr.classes]
    assert len(classnames) == len(ds_tr.classes) == len(ds_te.classes), (len(classnames), len(ds_tr.classes))
N_CLS = len(classnames)
ytr_all = torch.tensor(ds_tr.targets, device=DEV); yte_all = torch.tensor(ds_te.targets, device=DEV)
if SMOKE:                                    # CPU smoke test: keep a few images per class (index masks, data untouched)
    def _cap(y, k):
        keep = torch.zeros_like(y, dtype=torch.bool)
        for c in y.unique():
            keep[torch.nonzero(y == c).squeeze(1)[:k]] = True
        return keep
    _ktr, _kte = _cap(ytr_all, SMOKE["max_per_class"]), _cap(yte_all, SMOKE["max_per_class"])
    ds_aug = torch.utils.data.Subset(ds_aug, torch.nonzero(_ktr).squeeze(1).tolist())
    ds_tr = torch.utils.data.Subset(ds_tr, torch.nonzero(_ktr).squeeze(1).tolist())
    ds_te = torch.utils.data.Subset(ds_te, torch.nonzero(_kte).squeeze(1).tolist())
    ytr_all, yte_all = ytr_all[_ktr], yte_all[_kte]
VAL_FRAC = float(CFG.get("VAL_FRAC", 0.0))   # V1: hold out a stratified fraction of TRAIN images as the evaluation set;
if VAL_FRAC > 0:                             # the real test set is never loaded into the evaluation. Used to choose c per dataset.
    _g = torch.Generator().manual_seed(2024)
    _val = torch.zeros(len(ytr_all), dtype=torch.bool)
    _yc = ytr_all.cpu()
    for c in _yc.unique():
        ic = torch.nonzero(_yc == c).squeeze(1)
        _val[ic[torch.randperm(len(ic), generator=_g)[:max(1, int(round(VAL_FRAC * len(ic))))]]] = True
    _tr_i, _va_i = torch.nonzero(~_val).squeeze(1).tolist(), torch.nonzero(_val).squeeze(1).tolist()
    ds_te = torch.utils.data.Subset(ds_tr, _va_i)                  # deterministic transform, like the test set
    ds_aug = torch.utils.data.Subset(ds_aug, _tr_i)
    ds_tr = torch.utils.data.Subset(ds_tr, _tr_i)
    ytr_all, yte_all = ytr_all[~_val.to(ytr_all.device)], ytr_all[_val.to(ytr_all.device)]
    print(f"VAL_FRAC {VAL_FRAC}: {len(_tr_i)} train / {len(_va_i)} validation images (test set unused)", flush=True)
with torch.no_grad():
    TXT = torch.nn.functional.normalize(
        model.encode_text(tokenize([f"a good photo of a {c}." for c in classnames]).to(DEV)).float(), dim=-1)
log(f"data ready: {DATASET} ({N_CLS} classes, {len(ytr_all)} train / {len(yte_all)} test), backbone {BACKBONE}, batch_first {BATCH_FIRST}")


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
def extract_zh(ds, idx):
    """(z, h): z = final projected CLIP image embedding (for zero-shot / text prior), h = multi-layer CLS features."""
    model.eval()
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=256, num_workers=4)
    zs, hs = [], []
    with torch.autocast("cuda", dtype=torch.float16):
        for x, _ in dl:
            z, h = visual(model, x.to(DEV))
            zs.append(z.float()); hs.append(h.float())
    return torch.nn.functional.normalize(torch.cat(zs), dim=-1), torch.cat(hs)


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


LOCO_BETA = float(CFG.get("LOCO_BETA", 0.0))      # H3: weight of the LOCO drift-predictability penalty (0 = off)
LOCO_LAM = float(CFG.get("LOCO_LAM", 3.0))        # ridge lam of the in-batch drift model (median LOCO pick in P2d-P4a)


def loco_penalty(u_old, u_new, y, k_sub=2, lam=LOCO_LAM):
    """H3 (PLAN 4.9): in-batch leave-one-group-out error of an affine ridge drift model, relative to the drift size.
    Groups = 2-means clusters of u_old inside each class (pseudo-classes, so 2-class tasks still give >= 4 folds).
    For group k: fit delta(u) = [u,1] W on the other groups (dual form, linear kernel), predict the MEAN drift of k.
    Gradient flows through the drift D = u_new - u_old only (u_old comes from the frozen theta_{t-1})."""
    D = u_new.float() - u_old
    X = torch.cat([u_old, torch.ones(len(u_old), 1, device=u_old.device)], 1)
    g = torch.full((len(y),), -1, device=y.device, dtype=torch.long); ng = 0
    with torch.no_grad():
        for c in y.unique():
            idx = torch.nonzero(y == c).squeeze(1)
            if len(idx) < 2 * k_sub:
                g[idx] = ng; ng += 1; continue
            Xc = u_old[idx]; cen = Xc[torch.randperm(len(idx), device=Xc.device)[:k_sub]]
            for _ in range(5):
                a = torch.cdist(Xc, cen).argmin(1)
                cen = torch.stack([Xc[a == j].mean(0) if (a == j).any() else cen[j] for j in range(k_sub)])
            g[idx] = ng + a; ng += k_sub
    err, ref, nf = 0.0, 0.0, 0
    for k in range(ng):
        mk = g == k
        if mk.sum() == 0 or (~mk).sum() < 2:
            continue
        Xr, Dr = X[~mk], D[~mk]
        alpha = torch.linalg.solve(Xr @ Xr.T + lam * torch.eye(len(Xr), device=X.device), Dr)    # (n_r, d)
        pred = (X[mk].mean(0, keepdim=True) @ Xr.T) @ alpha
        tgt = D[mk].mean(0, keepdim=True)
        err = err + ((pred - tgt) ** 2).sum(); ref = ref + float((tgt.detach() ** 2).sum()); nf += 1
    return err / (ref + 1e-8) if nf else torch.zeros((), device=u_old.device)


def train_task(cls_t, c_eps, frac=1.0, gap_tau=None, loco_beta=0.0):
    """Intra-task CE on the text classifier restricted to the current task's classes (old logits masked).
    frac: fraction of the EPOCHS budget (P2a-prop).  gap_tau: MG-CLIP gap rule (C4) — evaluate the relative drift
    of the negative similarity |neg - neg0|/neg0 every few steps, stop at the first violation of tau and restore
    the last parameters that satisfied it (P2a-gap)."""
    idx = torch.nonzero(torch.isin(ytr_all, cls_t)).squeeze(1)
    if HOLD_IDX is not None:
        idx = idx[~torch.isin(idx, HOLD_IDX)]
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_aug, idx.tolist()), batch_size=BS, shuffle=True,
                                     num_workers=4, drop_last=len(idx) > BS)
    params = [p for m in loras for p in ((m.B,) if KEEP_A else (m.A, m.B))]     # S2.1: A frozen, train B only
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = max(1, int(round(EPOCHS * frac * len(dl))))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.cuda.amp.GradScaler()
    remap = torch.full((N_CLS,), -1, device=DEV, dtype=torch.long); remap[cls_t] = torch.arange(len(cls_t), device=DEV)
    T_t = TXT[cls_t]
    keep = [0.0, 0.0]
    gap_log, used = [], steps
    if gap_tau is not None:
        idx_sub = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(1))[:500].to(DEV)]
        neg0 = neg_sim(idx_sub, cls_t)
        good = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
        chk = max(1, len(dl) // 4)
        if GAP_CHK:
            chk = min(chk, int(GAP_CHK))
    if loco_beta > 0:
        for m in loras: m.old = (m.A.detach().clone(), m.B.detach().clone())
    pen_log = []
    model.train()
    step, stop, loss = 0, False, torch.tensor(0.0)
    while step < steps and not stop:
        for x, y in dl:
            x, y = x.to(DEV), remap[y.to(DEV)]
            if loco_beta > 0:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for m in loras: m.use_old = True
                    u_old = visual(model, x, feats=True)[1].float()
                    for m in loras: m.use_old = False
            with torch.autocast("cuda", dtype=torch.float16):
                z, u_new = visual(model, x, feats=loco_beta > 0)
                loss = torch.nn.functional.cross_entropy(100 * z @ T_t.T, y)
            if loco_beta > 0:
                pen = loco_penalty(u_old, u_new.float(), y)
                loss = loss + loco_beta * pen
                if step % 20 == 0:
                    pen_log.append(round(float(pen), 4))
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
    for m in loras: m.old = None
    model.eval()
    info = {"steps_budget": steps, "steps_used": used, "gap_log": gap_log, "pen_log": pen_log}
    return (math.sqrt(keep[0] / keep[1]) if keep[1] > 0 else 1.0), float(loss), info


def keep_a_init(cls_t, c_eps):
    """S2.1 (PLAN 4.13): choose the down-projection A of task t's LoRA branch from the gradient, under the soft
    projection metric M = I + Sbar/eps of the earlier tasks' inputs (M = I at task 1):
        max_A tr(A G^T G A^T)  s.t.  A M A^T = I,   G = dL/dW on the current task (full-weight gradient, via D.grad).
    Solution: A = V_r^T M^{-1/2}, V_r = top-r eigenvectors of M^{-1/2} G^T G M^{-1/2} (generalised eigenproblem).
    A is then frozen and only B (zero-initialised) is trained, so the change of every layer, scale * B A x, is linear
    in B and small on old inputs (A M A^T = I penalises directions with large old input energy)."""
    idx = torch.nonzero(torch.isin(ytr_all, cls_t)).squeeze(1)
    idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(11)).to(DEV)[:KEEP_A_NB * BS]]
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_aug, idx.tolist()), batch_size=BS, num_workers=4)
    remap = torch.full((N_CLS,), -1, device=DEV, dtype=torch.long); remap[cls_t] = torch.arange(len(cls_t), device=DEV)
    T_t = TXT[cls_t]
    with torch.no_grad():
        for m in loras: m.B.zero_()
    for m in loras:
        m.D.requires_grad_(True); m.D.grad = None
    model.eval()
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            z = visual(model, x.to(DEV), feats=False)[0]
            loss = torch.nn.functional.cross_entropy(100 * z @ T_t.T, remap[y.to(DEV)]) / len(dl)
        (1024.0 * loss).backward()                       # constant factor against fp16 underflow; A is scale-free
    info = []
    with torch.no_grad():
        for m in loras:
            G = m.D.grad.double(); m.D.requires_grad_(False); m.D.grad = None
            d = G.shape[1]
            if m.Sbar is not None and m.eps is not None:
                e, U = torch.linalg.eigh(m.Sbar.double()); e = e.clamp_min(0)
                Mih = (U * (1.0 / torch.sqrt(1.0 + e / m.eps))) @ U.T          # M^{-1/2}
            else:
                Mih = torch.eye(d, device=DEV, dtype=torch.float64)
            Gm = G @ Mih
            ev, V = torch.linalg.eigh(Gm.T @ Gm)                              # ascending
            Vr = V[:, -m.A.shape[0]:].flip(1)
            m.A.copy_((Vr.T @ Mih).float())
            info.append(round(float(ev[-m.A.shape[0]:].sum() / ev.sum().clamp_min(1e-30)), 3))   # captured gradient energy
    return info


def keep_a_merge():
    """S2.1: fold the (already shrunk) branch into D and clear it: W_eff = W + D + scale B A is unchanged."""
    with torch.no_grad():
        for m in loras:
            m.D += m.scale * (m.B @ m.A); m.B.zero_()


def reset_lora():
    for m in loras:
        with torch.no_grad():
            nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); m.B.zero_()
            if m.D is not None:
                m.D.zero_()
        m.S.zero_(); m.n = 0; m.S_cls.zero_(); m.n_cls = 0; m.P_in = None; m.Sbar = None


N_PER = int(CFG.get("N_PER", 1000))   # pseudo-features per class in each Gaussian bank (weighted to 500 = real count)
BANK_MM = bool(CFG.get("BANK_MM", False))   # H1: moment-matched pseudo-features
HEAD_RB = bool(CFG.get("HEAD_RB", False))   # H1: Rao-Blackwellised C (closed-form E[ReLU] of Gaussian pre-activations)
STEP_T1 = CFG.get("STEP_T1")                # H2: shrink the task-1 update too (theta0 + s1 * Delta_1); None = off
BANKS = tuple(CFG.get("BANKS", ("none", "lin", "kern")))  # drift compensation of old-class banks (same training)
SUITE = ("lin_m", "loco", "loco_m", "rr_m")                   # P2d variants produced by drift_suite
STEP_S = float(CFG.get("STEP_S", 1.0))                         # P3a: scale of each task's LoRA update (t >= 2)
GATE_TAU = CFG.get("GATE_TAU")                                 # P4a: per-task update gate (None = off)
GATE_SMIN = 0.05                                               # below this the update is dropped (s = 0)
EPS_GRID = CFG.get("EPS_GRID")      # R2: candidate projection strengths, tried from the loosest to the tightest
U_MAX = float(CFG.get("U_MAX", 0.01))  # R2: per-task budget on the unpredictable drift u = drift_rel * (1 - R2_loco_m)
# B1 regret diagnostics (test data used ONLY to measure; the method's own rows are unchanged):
#   REG_ETAS: extra "shadow" banks eta_<v> = loco_m with the drift ridge fixed at v (each with its own trajectory);
#   REGRET:   for the loco_m head at every task, test accuracy over the whole lambda grid and over the (beta, a) grid,
#             plus the lambdas of the naive alternatives (GCV with the row count, LOO on the current task's images).
REGRET = bool(CFG.get("REGRET", False))
REG_ETAS = tuple(CFG.get("REG_ETAS", ()))
BANKS = BANKS + tuple(f"eta_{v:g}" for v in REG_ETAS)
SHADOW = lambda b: b.startswith("eta_")


def r2_choose_eps(cls_t, idx_t, Ub):
    """R2 (PLAN, 04/12): train task t at each eps of EPS_GRID (loosest first) from the same start, shrink by STEP_S,
    and keep the first eps whose unpredictable drift u = drift_rel * (1 - R2_loco_m), measured on the CURRENT task's
    training images only, is within U_MAX; the last (tightest) eps is the fallback. No test data, no old data."""
    snap = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
    tried, yb = [], ytr_all[idx_t]
    for k, ce in enumerate(EPS_GRID):
        if k > 0:
            with torch.no_grad():
                for m, (A0, B0) in zip(loras, snap):
                    m.A.copy_(A0); m.B.copy_(B0)
        refresh_projectors(ce)
        keep, loss, info = train_task(cls_t, ce)
        with torch.no_grad():
            for m, (A0, B0) in zip(loras, snap):
                m.A.copy_(A0 + STEP_S * (m.A - A0)); m.B.copy_(B0 + STEP_S * (m.B - B0))
        Ua_c = extract(ds_tr, idx_t)
        rel = float(((Ua_c - Ub).norm(dim=1) / Ub.norm(dim=1)).mean())
        r2 = loco_m_r2(Ub, Ua_c, yb)
        del Ua_c; torch.cuda.empty_cache()
        u = rel * (1.0 - r2)
        tried.append([ce, round(rel, 4), round(r2, 4), round(u, 5), round(keep, 4)])
        if u <= U_MAX:
            break
    del snap
    return ce, keep, loss, info, tried


def gate_update(loras, snap0, Ub, idx_t, t):
    """P4a: shrink task t's LoRA update to s so that the estimated residual drift of old-class means after LOCO
    compensation, risk(s) = drift_rel(s) * sqrt(1 - R2_loco_m(s)), meets the harmonic budget tau/sqrt(t).
    Cumulative residual (random walk) then grows like tau*sqrt(ln T): no knowledge of T needed. Current data only.
    p4a-gate-s50 v1 showed risk(s) is linear in s (R2 constant), so risk(1) is measured once and
    s = min(1, allow / risk(1)); the realised risk at the chosen s is measured again and logged as a check."""
    full = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
    allow, yb = GATE_TAU / math.sqrt(t), ytr_all[idx_t]
    def set_s(s):
        with torch.no_grad():
            for m, (A0, B0), (A1, B1) in zip(loras, snap0, full):
                m.A.copy_(A0 + s * (A1 - A0)); m.B.copy_(B0 + s * (B1 - B0))
    def risk_at(s):
        set_s(s); Ua_s = extract(ds_tr, idx_t)
        rel = float(((Ua_s - Ub).norm(dim=1) / Ub.norm(dim=1)).mean()); r2 = loco_m_r2(Ub, Ua_s, yb)
        del Ua_s
        return [round(s, 4), round(rel, 4), round(r2, 4), round(rel * math.sqrt(max(0.0, 1.0 - r2)), 4)]
    full_r = risk_at(1.0)
    s = min(1.0, allow / max(full_r[3], 1e-12))
    if s < GATE_SMIN:
        s = 0.0
    chk = risk_at(s) if 0.0 < s < 1.0 else None
    set_s(s)
    del full; torch.cuda.empty_cache()
    return s, {"allow": round(allow, 4), "risk_full": full_r, "risk_chosen": chk}


def select_step(loras, snap0, Ub, idx_t, cls_t, seen_old, bank, t):
    """S2.2 (PLAN 4.13): choose the scale s of task t's LoRA update, theta = theta_old + s * Delta_t, with no test data,
    no old data and no threshold. For each s in SEL_S the forgetting of the CURRENT classes is simulated: the classes
    are split in two folds; the classes of one fold are treated as if they were old, i.e. represented only by the
    Gaussian fitted under theta_old and moved by the drift model fitted on the OTHER fold (exactly what will happen
    to real old classes); the head is then solved from [real features of the other fold, pseudo fold, real old bank]
    and scored on images of the pseudo-old fold that were held out of LoRA training (HOLD_IDX), features at scale s.
    A(s) rises with s when the new features separate classes better and falls when the drift of an unseen class is
    not predictable. s = smallest scale within one standard error of the best A (one-standard-error rule)."""
    full = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras]
    y = ytr_all[idx_t]
    hold = torch.isin(idx_t, HOLD_IDX)
    perm = cls_t[torch.randperm(len(cls_t), generator=torch.Generator().manual_seed(100 + t)).to(cls_t.device)]
    folds = [perm[0::2], perm[1::2]]
    seen = torch.cat([seen_old, cls_t])
    old_sub = {c: Z[::max(1, len(Z) // SEL_NP)][:SEL_NP] for c, Z in bank.items()}
    dU = Ub.shape[1]

    def set_s(sc):
        with torch.no_grad():
            for m, (A0, B0), (A1, B1) in zip(loras, snap0, full):
                m.A.copy_(A0 + sc * (A1 - A0)); m.B.copy_(B0 + sc * (B1 - B0))
    curve = []
    for sc in SEL_S:
        if sc > 0:
            set_s(sc); Ua_s = extract(ds_tr, idx_t)
        else:
            Ua_s = Ub
        hit = n = 0
        for F in folds:
            inF = torch.isin(y, F)
            fit, ev = ~inF & ~hold, inF & hold
            if sc > 0:
                f = drift_suite(Ub[fit], Ua_s[fit], y[fit])[0]["loco_m"][0]
                mv = lambda bk: apply_bank_mean(bk, f)
            else:
                mv = lambda bk: bk
            pF = mv(gauss_bank(Ub[inF & ~hold], y[inF & ~hold], F, n_per=SEL_NP, seed=t, mm=BANK_MM))
            pO = mv(old_sub)
            st = RPStats(dU, SEL_M, seed=0, n_cls=N_CLS)
            st.add(Ua_s[fit], y[fit])
            w = float(fit.sum()) / max(len(cls_t) - len(F), 1) / SEL_NP      # pseudo class weighs as much as a real one
            add_bank(st, pF, w, rb=HEAD_RB); add_bank(st, pO, w, rb=HEAD_RB)
            sol = gcv_solve(st.G, st.C[:, seen], st.N, lam_grid(), n_eff=n_eff(st))
            pred = seen[st.scores(Ua_s[ev], sol["W"]).argmax(1)]
            hit += int((pred == y[ev]).sum()); n += int(ev.sum())
            del st, sol, pF, pO
        curve.append(hit / max(n, 1))
        if sc > 0:
            del Ua_s
        torch.cuda.empty_cache()
    best = max(curve)
    se = math.sqrt(max(best * (1 - best), 1e-12) / max(n, 1))
    s_t = float(next(sc for sc, a in zip(SEL_S, curve) if a >= best - se))
    set_s(s_t)
    del full; torch.cuda.empty_cache()
    return s_t, {"curve": [round(a, 4) for a in curve], "se": round(se, 4), "n_eval": n,
                 "s_argmax": float(SEL_S[curve.index(best)])}


def run_p2c(inc, order_t, ttr, tte, ntask, bounds=None):
    """P2c (PLAN C3.3): task 1 with the MG-CLIP gap rule (P2a-gap); tasks >= 2 with continual LoRA + soft projection
    (P2b-cls). Old classes live only as Gaussian pseudo-features (mean + rank-64 cov, E2.1) in u-space. At each task
    boundary the current task's images give pairs (u_before, u_after); the drift field estimated from them moves the
    old-class pseudo-features (lin: affine ridge + GCV; kern: Nadaraya-Watson, LOO bandwidth; none: no move).
    Head at task t = ridge on [old pseudo (weight 500/N_PER) + real current-task features], lam by GCV."""
    c_eps = CFG["C_EPS"]
    dU = len(LAYERS) * 768
    banks = {b: {} for b in BANKS}
    A = {b: np.zeros((ntask, ntask)) for b in BANKS}
    accs, picks = {b: [] for b in BANKS}, {b: [] for b in BANKS}
    comp_log, keeps, task1, gates = [], [], None, []
    U_at_learn = {}
    if SEL_S:
        global HOLD_IDX
        HOLD_IDX = torch.randperm(len(ytr_all), generator=torch.Generator().manual_seed(7))[:int(SEL_HOLD * len(ytr_all))].to(DEV)
    if TXT_POE:   # PA.6: zero-shot experts. "fz" = original CLIP (computed once, before any training: LoRA B = 0),
        # "ad" = current adapted backbone. Fusion weight a and head temperature beta chosen by closed-form LOO on the
        # current task's training images (loo_poe_select) -> no test data, no old data.
        Ztr0 = extract_zh(ds_tr, torch.arange(len(ds_tr)))[0]; Zte0 = extract_zh(ds_te, torch.arange(len(ds_te)))[0]
        for b in BANKS:
            if SHADOW(b):
                continue
            for src in ("fz", "ad"):
                accs[f"{b}+txt_{src}"], picks[f"{b}+txt_{src}"] = [], []
    regret_log = []
    for t in range(ntask):
        cls_t = order_t[bounds[t]:bounds[t + 1]]
        idx_t = torch.nonzero(ttr == t).squeeze(1)
        Ub = extract(ds_tr, idx_t) if t > 0 else None                # features under the PREVIOUS backbone
        r2_mode = bool(EPS_GRID) and t > 0
        if r2_mode:                                                   # R2: eps chosen by the unpredictable-drift budget
            ce, keep, loss, info, tried = r2_choose_eps(cls_t, idx_t, Ub)    # already shrunk by STEP_S
            gates.append({"t": t + 1, "eps": ce, "tried": tried}); log(f"  R2 t={t + 1}: eps={ce} tried {tried}")
            snap0 = None
        else:
            refresh_projectors(c_eps)
        if KEEP_A:                                                    # S2.1: new branch, A from the projected gradient
            ka = keep_a_init(cls_t, c_eps)
            log(f"  keepA t={t + 1}: gradient energy captured per layer {ka}")
        if not r2_mode:
            snap0 = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras] if (t > 0 and (STEP_S != 1.0 or GATE_TAU or SEL_S)) or (t == 0 and STEP_T1 is not None) else None
            keep, loss, info = train_task(cls_t, None if KEEP_A else c_eps, gap_tau=GAP_T1 if t == 0 else None,
                                          loco_beta=LOCO_BETA if t > 0 else 0.0)
        if info.get("pen_log"):
            log(f"  H3 penalty t={t + 1}: {info['pen_log']}")
        if snap0 is not None and GATE_TAU and t > 0:                  # P4a: data-driven per-task shrink
            s_t, ginfo = gate_update(loras, snap0, Ub, idx_t, t)
            gates.append({"t": t + 1, "s": s_t, **ginfo}); log(f"  gate t={t + 1}: s={s_t} {ginfo}")
            del snap0; snap0 = None
        if snap0 is not None and SEL_S and t > 0 and len(cls_t) >= 2:   # S2.2: test-free choice of the update scale
            bk = banks["loco_m" if "loco_m" in BANKS else BANKS[-1]]
            s_t, sinfo = select_step(loras, snap0, Ub, idx_t, cls_t, order_t[:bounds[t]], bk, t)
            gates.append({"t": t + 1, "s": s_t, **sinfo}); log(f"  select t={t + 1}: s={s_t} {sinfo}")
            del snap0; snap0 = None
        if snap0 is not None:                                         # P3a: shrink this task's update by STEP_S
            s_ = float(STEP_T1) if t == 0 else STEP_S                 # H2: task 1 shrunk by STEP_T1
            with torch.no_grad():
                for m, (A0, B0) in zip(loras, snap0):
                    m.A.copy_(A0 + s_ * (m.A - A0)); m.B.copy_(B0 + s_ * (m.B - B0))
            del snap0
        if KEEP_A:                                                    # S2.1: (A fixed, B0 = 0) -> merged update = s * scale * B A
            keep_a_merge()
        if t == 0:
            task1 = {"steps_used": info["steps_used"], "steps_budget": info["steps_budget"], "gap_log": info["gap_log"]}
        keeps.append(round(keep, 4))
        if TXT_POE:
            ZaTr, Ua = extract_zh(ds_tr, idx_t)                       # features (+ adapted CLIP embedding), NEW backbone
        else:
            Ua = extract(ds_tr, idx_t)                                # features under the NEW backbone
        sub = idx_t[torch.randperm(len(idx_t), generator=torch.Generator().manual_seed(t))[:S_IMGS_PER_TASK].to(DEV)]
        collect_cov(sub)
        if t > 0 and gates and gates[-1]["t"] == t + 1 and gates[-1].get("s") == 0.0:
            comp_log.append({"t": t + 1, "drift_cur": 0.0, "gated": True})   # backbone unchanged: nothing to move
        elif t > 0:                                                   # move old-class pseudo-features
            models, cinfo = {}, {}
            if "lin" in BANKS:
                f, cinfo["lin"] = lin_drift(Ub, Ua); models["lin"] = (f, False)
            if "kern" in BANKS:
                f, cinfo["kern"] = kern_drift(Ub, Ua); models["kern"] = (f, False)
            if "sldc" in BANKS:                                       # published baselines (P2e)
                f, cinfo["sldc"] = sldc_drift(Ub, Ua); models["sldc"] = (f, False)
            if "ot" in BANKS:
                f, cinfo["ot"] = ot_drift(Ub, Ua, ytr_all[idx_t]); models["ot"] = (f, False)
            if "sdc" in BANKS:
                f, cinfo["sdc"] = sdc_drift(Ub, Ua); models["sdc"] = (f, True)
            if any(b in SUITE or b == "loco_mu" for b in BANKS):
                suite, cinfo["suite"] = drift_suite(Ub, Ua, ytr_all[idx_t]); models.update(suite)
            if REG_ETAS:
                models.update(fixed_eta_drifts(Ub, Ua, REG_ETAS))
            for b in BANKS:
                if b != "none":
                    f, mean_only = models["loco_m" if b == "loco_mu" else b]
                    banks[b] = apply_bank_mean(banks[b], f) if mean_only else apply_bank(banks[b], f)
            if "loco_mu" in BANKS:                                    # H5: Sigma_c += Psi_t, Psi_t = (LOCO mse / d) I
                psi = cinfo["suite"]["mse_m"] / dU
                gN = torch.Generator(device=DEV).manual_seed(1000 + t)
                for c, Z in banks["loco_mu"].items():
                    h = torch.randn(len(Z) // 2, dU, device=DEV, generator=gN)
                    banks["loco_mu"][c] = (Z.to(DEV).float() + math.sqrt(psi) * torch.cat([h, -h])).half().cpu()
                cinfo["psi"] = psi
            rel = float(((Ua - Ub).norm(dim=1) / Ub.norm(dim=1)).mean())
            comp_log.append({"t": t + 1, "drift_cur": round(rel, 4), **cinfo})
            log(f"  comp t={t + 1}: drift {rel:.3f} {cinfo}")
            del models
        del Ub
        # ---- heads (one per bank), evaluated on test images of all seen classes
        seen = order_t[:bounds[t + 1]]
        idx_te = torch.nonzero(tte <= t).squeeze(1)
        if TXT_POE:
            ZaTe, Ute = extract_zh(ds_te, idx_te)
        else:
            Ute = extract(ds_te, idx_te)
        U_at_learn[t] = (idx_te[tte[idx_te] == t], Ute[tte[idx_te] == t].half())
        yt = yte_all[idx_te]; y_idx = (yt[:, None] == seen[None]).float().argmax(1); tt = tte[idx_te]
        for b in BANKS:
            st = RPStats(dU, M_RP, seed=0, n_cls=N_CLS)
            wt = class_weights(ytr_all[idx_t], CLS_BAL) if CLS_BAL else None
            if wt is None:
                st.add(Ua, ytr_all[idx_t])
            else:
                add_balanced(st, Ua, ytr_all[idx_t], wt)
            if banks[b]:
                add_bank(st, banks[b], 500 / N_PER, rb=HEAD_RB)
            n_rows = len(Ua) + sum(len(z) for z in banks[b].values())
            sol = gcv_solve(st.G, st.C[:, seen], st.N, lam_grid(), n_adm=n_rows if CLS_BAL else None,
                            n_eff=n_eff(st) if GCV_NEFF else None)
            S_head = st.scores(Ute, sol["W"])
            pred = S_head.argmax(1)
            accs[b].append((pred == y_idx).float().mean().item() * 100); picks[b].append(sol["lam"])
            if REGRET and b == "loco_m":
                lams = lam_grid()
                rg = {"t": t + 1, "lam": sol["lam"]}
                sol_n = gcv_solve(st.G, st.C[:, seen], st.N, lams, n_adm=n_rows if CLS_BAL else None)   # GCV, row count
                rg["lam_gcv_rows"] = sol_n["lam"]; del sol_n
                _, _, sel_, Q_, Y_ = loo_scores(st, sol, Ua, ytr_all[idx_t], seen, wts=wt)
                rg["lam_loo"] = loo_lambda(sol, Q_, Y_, lams, wq=None if wt is None else wt[sel_].double()[:, None])[0]
                del Q_, Y_
                PV = torch.cat([st.phi(Ute[i:i + 4096]).float() @ sol["V"].float() for i in range(0, len(Ute), 4096)])
                Chf, ef = sol["Ch"].float(), sol["e"].float()
                rg["lams"] = [float(l) for l in lams]
                rg["acc_lam"] = [round(((PV @ (Chf / (ef + float(l))[:, None])).argmax(1) == y_idx).float().mean().item() * 100, 2)
                                 for l in lams]
                del PV
                if TXT_POE:
                    a_grid, b_grid = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), (0.3, 1, 3, 10, 30, 100)
                    lt = torch.log_softmax(100 * ZaTe @ TXT_F[seen].T, 1)
                    rg["a_grid"], rg["b_grid"] = list(a_grid), list(b_grid)
                    rg["acc_ba"] = [[round(((torch.log_softmax(bb * S_head, 1) + aa * lt).argmax(1) == y_idx).float().mean().item() * 100, 2)
                                     for aa in a_grid] for bb in b_grid]
                    del lt
                regret_log.append(rg)
                log(f"  regret t={t + 1}: lam {rg['lam']:.3g} rows {rg['lam_gcv_rows']:.3g} loo {rg['lam_loo']:.3g} "
                    f"acc {accs[b][-1]:.2f} oracle {max(rg['acc_lam']):.2f}")
            if TXT_POE and not SHADOW(b):
                for src, (ztr, zte) in {"fz": (Ztr0[idx_t], Zte0[idx_te]), "ad": (ZaTr, ZaTe)}.items():
                    a_, b_ = loo_poe_select(st, sol, sol["W"], Ua, ytr_all[idx_t], ztr, TXT_F, seen, wts=wt)
                    f = torch.log_softmax(b_ * S_head, 1) + a_ * torch.log_softmax(100 * zte @ TXT_F[seen].T, 1)
                    accs[f"{b}+txt_{src}"].append((f.argmax(1) == y_idx).float().mean().item() * 100)
                    picks[f"{b}+txt_{src}"].append([a_, b_])
            for j in range(t + 1):
                A[b][t, j] = (pred[tt == j] == y_idx[tt == j]).float().mean().item() * 100
            del st, sol; torch.cuda.empty_cache()
        log(f"T={ntask} task {t + 1}/{ntask} " + " ".join(f"{b} {accs[b][-1]:.2f}" for b in accs) + f" keep {keep:.3f}")
        new = gauss_bank(Ua, ytr_all[idx_t], cls_t, n_per=N_PER, seed=t, mm=BANK_MM)   # current classes -> pseudo bank
        for b in BANKS:
            banks[b].update(new)
        del Ua, Ute; torch.cuda.empty_cache()

    row = {"exp": "P2c", "tasks": ntask, "M": M_RP, "n_per": N_PER, "bank_mm": BANK_MM, "head_rb": HEAD_RB, "step_t1": STEP_T1, "loco_beta": LOCO_BETA, "step_s": STEP_S, "gate_tau": GATE_TAU, "eps_grid": EPS_GRID, "u_max": U_MAX, "gates": gates, "task1": task1, "keep_ratio": keeps, "comp_log": comp_log, "regret_log": regret_log}
    for b in accs:
        if b not in BANKS:                                           # text-fused variants (PA.6)
            row[b] = {"avg": round(float(np.mean(accs[b])), 2), "last": round(accs[b][-1], 2),
                      "acc_per_step": [round(a, 2) for a in accs[b]], "picks": picks[b]}
            continue
        fr = forgetting(A[b])
        row[b] = {"avg": round(float(np.mean(accs[b])), 2), "last": round(accs[b][-1], 2),
                  "avg_fr": round(float(np.mean(fr)), 2) if fr else 0.0, "last_fr": round(float(fr[-1]), 2) if fr else 0.0,
                  "acc_per_step": [round(a, 2) for a in accs[b]], "picks": picks[b]}
    # ---- diagnostics (test images / all train images used ONLY to measure)
    drift = []
    for j, (ij, Uj) in U_at_learn.items():
        Unow = extract(ds_te, ij)
        drift.append(float(((Unow - Uj.float()).norm(dim=1) / Uj.float().norm(dim=1)).mean()))
    row["drift_per_task"] = [round(d, 4) for d in drift]
    row["drift_mean_old"] = round(float(np.mean(drift[:-1])), 4) if len(drift) > 1 else 0.0
    Utr = extract(ds_tr, torch.arange(len(ds_tr)))
    old = order_t[:bounds[ntask - 1]].tolist()                       # classes whose bank was moved at least once
    for b in BANKS:                                                  # error of pseudo class means vs true current means
        err = [float((banks[b][c].float().mean(0).to(DEV) - Utr[ytr_all == c].mean(0)).norm()
                     / Utr[ytr_all == c].mean(0).norm()) for c in old]
        row[b]["mean_err_old"] = round(float(np.mean(err)), 4)
    st2 = RPStats(dU, M_RP, seed=0, n_cls=N_CLS); st2.add(Utr, ytr_all)
    sol2 = gcv_solve(st2.G, st2.C[:, order_t], st2.N, lam_grid())
    Ute = extract(ds_te, torch.arange(len(ds_te)))
    y_idx = (yte_all[:, None] == order_t[None]).float().argmax(1)
    row["last_refreshed_stats"] = round((st2.scores(Ute, sol2["W"]).argmax(1) == y_idx).float().mean().item() * 100, 2)
    del st2, sol2, Utr, Ute; torch.cuda.empty_cache()
    st3 = RPStats(dU, M_RP, seed=0, n_cls=N_CLS)                                   # Gaussian re-generated from TRUE final feats
    Utr = extract(ds_tr, torch.arange(len(ds_tr)))
    gb = gauss_bank(Utr, ytr_all, order_t, n_per=N_PER, seed=123, mm=BANK_MM)
    del Utr; torch.cuda.empty_cache()
    add_bank(st3, gb, 500 / N_PER, rb=HEAD_RB)
    sol3 = gcv_solve(st3.G, st3.C[:, order_t], st3.N, lam_grid())
    Ute = extract(ds_te, torch.arange(len(ds_te)))
    row["last_refreshed_gauss"] = round((st3.scores(Ute, sol3["W"]).argmax(1) == y_idx).float().mean().item() * 100, 2)
    save(row)
    del st3, sol3, gb, Ute; torch.cuda.empty_cache()


# ---------------------------------------------------------------- runs
# ---------------------------------------------------------------- S1 (PLAN 4.13): frozen features, test-free selection
TEMPLATES80 = [   # the generic 80 CLIP prompt templates (Radford et al. 2021); not tuned to any benchmark here
    'a bad photo of a {}.', 'a photo of many {}.', 'a sculpture of a {}.', 'a photo of the hard to see {}.',
    'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.', 'a bad photo of the {}.',
    'a cropped photo of the {}.', 'a tattoo of a {}.', 'the embroidered {}.', 'a photo of a hard to see {}.',
    'a bright photo of a {}.', 'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.',
    'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.', 'a photo of the cool {}.',
    'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.',
    'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.',
    'a plastic {}.', 'a photo of the dirty {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.',
    'a photo of the {}.', 'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.',
    'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.', 'a photo of a {}.',
    'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.', 'a doodle of the {}.',
    'a origami {}.', 'a low resolution photo of a {}.', 'the toy {}.', 'a rendition of the {}.',
    'a photo of the clean {}.', 'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.',
    'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.',
    'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.', 'itap of the {}.',
    'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a plushie {}.', 'a photo of the nice {}.',
    'a photo of the small {}.', 'a photo of the weird {}.', 'the cartoon {}.', 'art of the {}.',
    'a drawing of the {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'the plushie {}.',
    'a dark photo of a {}.', 'itap of a {}.', 'graffiti of the {}.', 'a toy {}.',
    'itap of my {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'a tattoo of the {}.',
]
assert len(TEMPLATES80) == 80


@torch.no_grad()
def txt_ens(names, templates):
    """Class text embedding = normalised mean of the normalised embeddings of all templates."""
    out = []
    for c in names:
        e = torch.nn.functional.normalize(model.encode_text(tokenize([t.format(c) for t in templates]).to(DEV)).float(), dim=-1)
        out.append(torch.nn.functional.normalize(e.mean(0), dim=-1))
    return torch.stack(out)


def txt_desc(names, path):
    """S3.A: class text embedding = normalised mean of the embeddings of per-class descriptions (CuPL-style).
    The descriptions (spanclip/desc/<dataset>_desc.json) were written once by an LLM, without looking at any image."""
    d = json.load(open(path, encoding="utf-8"))
    out = []
    with torch.no_grad():
        for c in names:
            e = torch.nn.functional.normalize(model.encode_text(tokenize(d[c], truncate=True).to(DEV)).float(), dim=-1)
            out.append(torch.nn.functional.normalize(e.mean(0), dim=-1))
    return torch.stack(out)


def add_bal_z(st, H, Z, y, w, bs=4096):
    """Weighted accumulation of the augmented features psi = [ReLU(h R); z] (S3.B)."""
    for i in range(0, len(H), bs):
        P = st.phi(H[i:i + bs].float(), Z[i:i + bs].float())
        wi = (torch.ones(len(P), device=DEV) if w is None else w[i:i + bs].float())[:, None]
        st.G += ((P * wi).T @ P).double()
        st.C += ((P * wi).T @ torch.nn.functional.one_hot(y[i:i + bs], st.K).float()).double()
    st.N += float(len(H) if w is None else w.sum()); st.W2 += float(len(H) if w is None else (w.float() ** 2).sum())
    st.zsum += Z.double().sum(0)


def loo_prior(Q, P, sol, Y, wq):
    """Closed-form leave-one-out scores of a ridge head with prior mean W0 (S3.B). With Y~ = Y - P W0 the fit of Y~ is
    plain ridge, so  S_-i = p_i W0 + (F~_i - w_i h_ii y~_i) / (1 - w_i h_ii),  F~ = Q (V^T (C - G W0)) / (e + lam)."""
    e, lam, W0 = sol["e"], sol["lam"], sol["W0"]
    h = ((Q ** 2) / (e + lam)).sum(1, keepdim=True)
    if wq is not None:
        h = h * wq
    base = P @ W0
    Ft = Q @ (sol["Ch"] / (e + lam)[:, None])
    return (base + (Ft - h * (Y - base)) / (1 - h).clamp_min(1e-6)).float()


def run_s1(inc, order_t, ttr, tte, ntask, bounds):
    """S1.1 text expert (1 template vs 80), S1.2 fusion form + weights by LOO NLL, S1.4 lambda by current-task LOO,
    S1.3 Gaussian-head study at the final stage. Frozen backbone; test images are used only to MEASURE.
    Entries named *_oracle (best grid point on test) and the whole Gaussian study are diagnostics, not methods."""
    from collections import defaultdict
    Ztr, Utr = extract_zh(ds_tr, torch.arange(len(ds_tr))); Zte, Ute = extract_zh(ds_te, torch.arange(len(ds_te)))
    TX = {"t1": TXT, "t80": txt_ens(classnames, TEMPLATES80)}
    if CFG.get("TXT_DESC"):                                   # S3.A: LLM class descriptions
        TX["desc"] = txt_desc(classnames, os.path.expanduser(CFG["TXT_DESC"]))
        TX["t80desc"] = torch.nn.functional.normalize(TX["t80"] + TX["desc"], dim=-1)
    dU, lams = Utr.shape[1], lam_grid()
    st = RPStats(dU, M_RP, seed=0, n_cls=N_CLS)
    ANCHOR_S = CFG.get("ANCHOR_S")                            # S3.B: ridge head anchored at the text classifier
    if ANCHOR_S:
        TA = TX[CFG.get("ANCHOR_T", "t1")]
        st_a = RPStats(dU, M_RP, seed=0, z_dim=Ztr.shape[1], n_cls=N_CLS)   # same R (same seed) + z block
    acc, picks = defaultdict(list), defaultdict(list)
    for t in range(ntask):
        m = ttr == t
        wt = class_weights(ytr_all[m], CLS_BAL) if CLS_BAL else None
        if wt is None:
            st.add(Utr[m], ytr_all[m])
        else:
            add_balanced(st, Utr[m], ytr_all[m], wt)
        seen = order_t[:bounds[t + 1]]; mte = tte <= t
        y_idx = (yte_all[mte][:, None] == seen[None]).float().argmax(1)
        hit = lambda L: (L.argmax(1) == y_idx).float().mean().item() * 100
        n_rows = int((ttr <= t).sum())
        sol = gcv_solve(st.G, st.C[:, seen], st.N, lams, n_adm=n_rows if CLS_BAL else None,
                        n_eff=n_eff(st) if GCV_NEFF else None)
        S = st.scores(Ute[mte], sol["W"])
        acc["head"].append(hit(S)); picks["head"].append(sol["lam"])
        Sl, yi, sel, Q, Y = loo_scores(st, sol, Utr[m], ytr_all[m], seen, wts=wt)
        lam2, W2 = loo_lambda(sol, Q, Y, lams, wq=None if wt is None else wt[sel].double()[:, None])
        acc["head_lamloo"].append(hit(st.scores(Ute[mte], W2))); picks["head_lamloo"].append(lam2)
        del Q, Y, W2
        ztr = Ztr[m][sel]
        for tx, T in TX.items():
            cs_tr, cs_te = ztr @ T[seen].T, Zte[mte] @ T[seen].T
            acc[f"{tx}_zs"].append(hit(cs_te))
            fs = fuse_select(Sl, yi, cs_tr)
            for form in FUSE_GRID:
                acc[f"{tx}_{form}"].append(hit(fuse_logits(form, S, cs_te, fs["beta"], fs[form]["p"])))
                picks[f"{tx}_{form}"].append(fs[form]["p"])
                acc[f"{tx}_{form}_oracle"].append(max(hit(fuse_logits(form, S, cs_te, fs["beta"], q)) for q in FUSE_GRID[form]))
            a = fs["all"]
            acc[f"{tx}_all"].append(hit(fuse_logits(a["form"], S, cs_te, fs["beta"], a["p"])))
            picks[f"{tx}_all"].append({"form": a["form"], **a["p"]})
        if ANCHOR_S:
            # S3.B: min ||Y - Psi W||^2_w + lam ||W - W0||^2, psi = [ReLU(hR); z], W0 = [0; s T^T] (prior logit s cos(z, t_c)).
            # lam by GCV for every s (as before, C1.2), but s by the LOO NLL of the final PoE classifier (C1.2 used GCV,
            # which always picked s = 0: squared error on the training distribution cannot see the text's benefit).
            add_bal_z(st_a, Utr[m], Ztr[m], ytr_all[m], wt)
            Ga, Ca = st_a.G, st_a.C[:, seen]
            Ts = TA[seen].double()
            Y = torch.nn.functional.one_hot(yi, len(seen)).double()          # (the Y of loo_scores was freed above)
            P = torch.cat([st_a.phi(Utr[m][sel[i:i + 2048]], Ztr[m][sel[i:i + 2048]]).double() for i in range(0, len(sel), 2048)])
            wq = None if wt is None else wt[sel].double()[:, None]
            eig, best, rows = None, None, []
            for s_ in ANCHOR_S:
                W0 = torch.zeros(st_a.D, len(seen), device=DEV, dtype=F64); W0[st_a.Mf:] = s_ * Ts.T
                sol_a = gcv_solve(Ga, Ca, st_a.N, lams, W0=W0, eig=eig, n_adm=n_rows if CLS_BAL else None,
                                  n_eff=n_eff(st_a) if GCV_NEFF else None)
                if eig is None:
                    eig = (sol_a["e"], sol_a["V"]); Qa = P @ sol_a["V"]
                Sla = loo_prior(Qa, P, sol_a, Y, wq)
                cs_tr = ztr @ TX["t1"][seen].T
                fs = fuse_select(Sla, yi, cs_tr)
                Sa = st_a.scores(Ute[mte], sol_a["W"], Zte[mte])
                cs_te = Zte[mte] @ TX["t1"][seen].T
                r_ = {"s": s_, "lam": sol_a["lam"], "nll": fs["poe"]["nll"], "head": hit(Sa),
                      "poe": hit(fuse_logits("poe", Sa, cs_te, fs["beta"], fs["poe"]["p"])), "a": fs["poe"]["p"]["a"]}
                rows.append(r_)
                if best is None or r_["nll"] < best["nll"]:
                    best = r_
                del sol_a, Sla, Sa
            acc["anchor_s0_head"].append(rows[0]["head"]); acc["anchor_s0_poe"].append(rows[0]["poe"])
            acc["anchor_head"].append(best["head"]); acc["anchor_poe"].append(best["poe"])
            acc["anchor_poe_oracle"].append(max(r_["poe"] for r_ in rows))       # diagnostic only (test)
            picks["anchor"].append({"s": best["s"], "lam": best["lam"], "a": best["a"]})
            picks["anchor_curve"].append([(r_["s"], round(r_["nll"], 4), round(r_["poe"], 2)) for r_ in rows])
            del P, Qa, eig; torch.cuda.empty_cache()
        log(f"S1 task {t + 1}/{ntask} " + " ".join(f"{k} {v[-1]:.2f}" for k, v in acc.items() if "oracle" not in k))
        del sol, S, Sl; torch.cuda.empty_cache()
    res = {k: {"avg": round(float(np.mean(v)), 2), "last": round(v[-1], 2), "acc_per_step": [round(x, 2) for x in v]} for k, v in acc.items()}
    save({"exp": "S1", "part": "fusion", "tasks": ntask, "inc": inc, "M": M_RP, "cls_bal": CLS_BAL, "res": res, "picks": dict(picks)})
    if CFG.get("NO_STUDY"):
        return

    # ---- S1.3: why does a head trained on Gaussian pseudo-features (G) beat one trained on true statistics (T)?
    y_all = (yte_all[:, None] == order_t[None]).float().argmax(1)
    new = lambda: RPStats(dU, M_RP, seed=0, n_cls=N_CLS)

    def head(stx):
        sol = gcv_solve(stx.G, stx.C[:, order_t], stx.N, lams)
        k = int(np.argmin(sol["gcv"]))
        r = {"last": round((stx.scores(Ute, sol["W"]).argmax(1) == y_all).float().mean().item() * 100, 2),
             "lam": sol["lam"], "dfN": round(float(sol["df"][k]) / float(stx.N), 3)}
        del sol; torch.cuda.empty_cache()
        return r

    study = {"T": head(st)}
    del st; torch.cuda.empty_cache()
    cnt = torch.bincount(ytr_all, minlength=N_CLS).float()
    s_ = new()                                                        # (i) class-balanced true statistics
    for c in order_t.tolist():
        mc = ytr_all == c
        add_weighted(s_, Utr[mc], ytr_all[mc], float(cnt[order_t].mean() / cnt[c]))
    study["T_balanced"] = head(s_); del s_
    cache, pool = class_gauss_cache(Utr, ytr_all, order_t)
    vbar = float(np.mean([float(e.sum()) / dU for (_, e, _, _) in cache.values()]))
    for sj in (0.25, 1.0):                                            # (iv) real samples + isotropic jitter (vicinal)
        s_ = new(); s_.add(Utr, ytr_all)
        g = torch.Generator(device=DEV).manual_seed(7)
        for i in range(0, len(Utr), 4096):
            X = Utr[i:i + 4096]
            for _ in range(2):
                add_weighted(s_, X + math.sqrt(sj * vbar) * torch.randn(X.shape, device=DEV, generator=g), ytr_all[i:i + 4096], 0.5)
        study[f"T+jitter{sj}"] = head(s_); del s_
    s_ = new()                                                        # the generator used inside h125 (mm + RB)
    gb = gauss_bank(Utr, ytr_all, order_t, n_per=N_PER, seed=123, mm=True)
    add_bank(s_, gb, 500 / N_PER, rb=True)
    study["G_h125"] = head(s_); del s_, gb
    arms = {"G_r64": {}, "G_s0": {"scale": 0.0}, "G_s0.5": {"scale": 0.5}, "G_s2": {"scale": 2.0}, "G_s4": {"scale": 4.0},
            "G_r8": {"rank": 8}, "G_r16": {"rank": 16}, "G_pool0.5": {"a_pool": 0.5}, "G_pool0.9": {"a_pool": 0.9},
            "G_ntrue": {"n_per": None}}
    for name, kw in arms.items():                                     # (ii), (iii): sample size, shrinkage, rank
        s_ = new(); add_gauss(s_, cache, pool, **kw)
        study[name] = head(s_); del s_
        log(f"S1 gauss {name} {study[name]}")
    s_ = new(); s_.add(Utr, ytr_all); add_gauss(s_, cache, pool)      # true statistics + Gaussian augmentation
    study["T+G_r64"] = head(s_); del s_
    save({"exp": "S1", "part": "gauss", "tasks": ntask, "inc": inc, "M": M_RP, "vbar": vbar, "study": study})
    del Utr, Ute, Ztr, Zte, cache, pool; torch.cuda.empty_cache()


TXT_F = TXT                                    # text classifier of the fusion step (the LoRA training loss keeps TXT)
if CFG.get("TXT_FUSE") == "t80desc":           # S3.A: 80 templates + LLM class descriptions
    TXT_F = torch.nn.functional.normalize(txt_ens(classnames, TEMPLATES80) + txt_desc(classnames, os.path.expanduser(CFG["TXT_DESC"])), dim=-1)

for inc in CFG["SPLITS"]:
    reset_lora()
    torch.manual_seed(0)
    _order = get_order(CFG.get("ORDER", "repo" if DATASET == "cifar100" else "seed1993"), N_CLS)
    order_t, ttr, tte, ntask = task_split(_order, inc, ytr_all, yte_all, INIT_CLS)
    bounds = task_bounds(N_CLS, inc, INIT_CLS)
    if SMOKE and SMOKE.get("max_tasks"):
        ntask = min(ntask, SMOKE["max_tasks"])
    log(f"split B{bounds[1] if INIT_CLS else 0} Inc{inc}: {ntask} tasks, bounds {bounds}")
    if CFG["MODE"] == "FROZEN":                 # frozen multi-layer analytic head (P1 baseline) on this dataset/backbone
        Utr = extract(ds_tr, torch.arange(len(ds_tr))); Ute = extract(ds_te, torch.arange(len(ds_te)))
        r, _ = run_incremental(Utr, ytr_all, Ute, yte_all, _order, inc, M=M_RP, oracle=True, init=INIT_CLS)
        save({"exp": "FROZEN", "dataset": DATASET, "backbone": BACKBONE, "tasks": ntask, "init": INIT_CLS, "inc": inc, "M": M_RP, **r})
        del Utr, Ute; torch.cuda.empty_cache()
        continue
    if CFG["MODE"] == "S1":
        run_s1(inc, order_t, ttr, tte, ntask, bounds)
        continue
    if CFG["MODE"] == "FROZEN_TXT":             # PA.3: does CLIP's text side help the frozen analytic head? (C1.2 / C1.3)
        Ztr, Utr = extract_zh(ds_tr, torch.arange(len(ds_tr))); Zte, Ute = extract_zh(ds_te, torch.arange(len(ds_te)))
        zs_last = float(((100 * Zte @ TXT.T).argmax(1) == yte_all).float().mean()) * 100     # zero-shot, all classes
        # (a) late fusion (C1.3, product of experts): a = 1 is the pre-registered rule; other a values = diagnostic only
        r, _ = run_incremental(Utr, ytr_all, Ute, yte_all, _order, inc, M=M_RP, oracle=True, init=INIT_CLS,
                               poe=[0.25, 0.5, 1.0, 2.0, 4.0, 1000.0], Zte=Zte, T=TXT, Ztr=Ztr, poe_loo=True)
        save({"exp": "FROZEN_TXT", "part": "poe", "dataset": DATASET, "backbone": BACKBONE, "tasks": ntask, "inc": inc,
              "zs_last_all": round(zs_last, 2), **r})
        # (b) generalized-ridge text prior (C1.2): (r, s) selected by GCV -> test-free (PA.3: no effect; skipped with NO_PRIOR)
        for prior in (() if CFG.get("NO_PRIOR") else ("noshift", "shift")):
            r, _ = run_incremental(Utr, ytr_all, Ute, yte_all, _order, inc, M=M_RP, init=INIT_CLS, Ztr=Ztr, Zte=Zte, T=TXT,
                                   prior=prior, rs=(0.1, 1.0, 10.0), ss=(0.0, 1.0, 2.0, 4.0, 8.0))
            save({"exp": "FROZEN_TXT", "part": f"prior-{prior}", "dataset": DATASET, "tasks": ntask, "inc": inc, **r})
        del Utr, Ute, Ztr, Zte; torch.cuda.empty_cache()
        continue
    if CFG["MODE"] == "P2c":
        run_p2c(inc, order_t, ttr, tte, ntask, bounds)
        continue
    if CFG["MODE"].startswith("P2a"):
        # P2a: full budget; P2a-gap: MG-CLIP gap rule (tau=10%); P2a-prop: budget proportional to #classes (inc/10)
        kw = {"P2a": {}, "P2a-gap": {"gap_tau": 0.10}, "P2a-prop": {"frac": inc / 10}}[CFG["MODE"]]
        keep, loss, info = train_task(order_t[:inc], None, **kw)
        log(f"{CFG['MODE']} T={ntask}: task 1 ({inc} classes) loss {loss:.3f} steps {info['steps_used']}/{info['steps_budget']} gap {info['gap_log']}")
        Utr = extract(ds_tr, torch.arange(len(ds_tr))); Ute = extract(ds_te, torch.arange(len(ds_te)))
        r, _ = run_incremental(Utr, ytr_all, Ute, yte_all, _order, inc, M=M_RP, oracle=True, init=INIT_CLS)
        save({"exp": CFG["MODE"], "tasks": ntask, "M": M_RP, **info, **r})
        del Utr, Ute; torch.cuda.empty_cache()
        continue

    # ---------------- P2b: continual adaptation (+ soft projection) with stale head statistics
    st = RPStats(len(LAYERS) * 768, M_RP, seed=0, n_cls=N_CLS)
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
    st2 = RPStats(len(LAYERS) * 768, M_RP, seed=0, n_cls=N_CLS)
    st2.add(extract(ds_tr, torch.arange(len(ds_tr))), ytr_all)
    sol2 = gcv_solve(st2.G, st2.C[:, order_t], st2.N, lam_grid())
    Ute = extract(ds_te, torch.arange(len(ds_te)))
    y_idx = (yte_all[:, None] == order_t[None]).float().argmax(1)
    row["last_refreshed_stats"] = round((st2.scores(Ute, sol2["W"]).argmax(1) == y_idx).float().mean().item() * 100, 2)
    save(row)
    del st, st2, sol2, Ute; torch.cuda.empty_cache()

if "SPAN_DATA" not in os.environ:
    os.system(f"rm -rf {OUT}/data")
log("TOTAL")
