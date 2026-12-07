# PLAN.md P0: frozen OpenAI CLIP ViT-B/16 + analytic heads on CIFAR-100 class-incremental.
# Measures the "floor" a frozen backbone reaches in OUR protocol (same weights/class order as the
# MG-CLIP / DMNSP reproductions). No training of the backbone.
#
# Heads (all exemplar-free, built only from accumulated statistics):
#   ZS      zero-shot text classifier, "a good photo of a {}."
#   NCM     cosine to class means
#   LDA     shared covariance + shrinkage (gamma picked on current-task holdout)
#   RIDGE   ridge regression on raw features  W=(G+lam I)^-1 C   (RanPAC without RP)
#   RP{M}   RanPAC: phi=ReLU(x R), R~N(0,1) frozen, ridge on phi  (lam picked on holdout, RanPAC rule)
# Features: z = L2-normalised image embedding (512), h = ln_post CLS before projection (768).
import os, sys, json, time, subprocess
import numpy as np

subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git",
               shell=True, check=True)
import torch, torchvision, clip

t_start = time.time()
dev = "cuda"
OUT = "/kaggle/working"
torch.backends.cuda.matmul.allow_tf32 = False

REPO_ORDER = [87, 0, 52, 58, 44, 91, 68, 97, 51, 15, 94, 92, 10, 72, 49, 78, 61, 14, 8, 86, 84, 96, 18, 24,
              32, 45, 88, 11, 4, 67, 69, 66, 77, 47, 79, 93, 29, 50, 57, 83, 17, 81, 41, 12, 37, 59, 25, 20,
              80, 73, 1, 28, 6, 46, 62, 82, 53, 9, 31, 75, 38, 63, 33, 74, 27, 22, 36, 3, 16, 21, 60, 19, 70,
              90, 89, 43, 5, 42, 65, 76, 40, 30, 23, 85, 2, 95, 56, 48, 71, 64, 98, 13, 99, 7, 34, 55, 54, 26,
              35, 39]  # MindtheGap/DMNSP class_orders/cifar100.yaml (identical in both repos)
ORDERS = {"repo": REPO_ORDER,
          "seed1993": np.random.RandomState(1993).permutation(100).tolist(),  # PyCIL / C3Box protocol
          "seed0": np.random.RandomState(0).permutation(100).tolist()}
ONLY = None  # set per Kaggle job, e.g. ["repo"], to run orders in parallel on several accounts
if ONLY: ORDERS = {k: v for k, v in ORDERS.items() if k in ONLY}
INCS = [10, 5, 2]                       # 10, 20, 50 tasks
LAMS = [10.0 ** k for k in range(-1, 7)]
GAMMAS = [1e-4, 1e-3, 1e-2, 1e-1, 0.3, 0.6, 0.9]
RP_DIMS = {"repo": [5000, 10000], "seed1993": [5000], "seed0": [5000]}

# ---------------------------------------------------------------- features (extracted once)
model, preprocess = clip.load("ViT-B/16", device=dev)
model.eval()


@torch.no_grad()
def encode(imgs):
    v = model.visual
    x = v.conv1(imgs.type(model.dtype))
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(x).permute(1, 0, 2)
    x = v.transformer(x).permute(1, 0, 2)
    h = v.ln_post(x[:, 0, :])
    z = h @ v.proj
    return h.float(), z.float()


feat_path = f"{OUT}/features_openai_vitb16_cifar100.pt"
F = {}
for split, train in [("train", True), ("test", False)]:
    ds = torchvision.datasets.CIFAR100(f"{OUT}/data", train=train, download=True, transform=preprocess)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=4)
    hs, zs = [], []
    for x, _ in dl:
        h, z = encode(x.to(dev))
        hs.append(h.cpu()); zs.append(z.cpu())
    F[split] = {"h": torch.cat(hs), "z": torch.cat(zs), "y": torch.tensor(ds.targets)}
    classnames = [c.replace("_", " ") for c in ds.classes]
with torch.no_grad():
    tok = clip.tokenize([f"a good photo of a {c}." for c in classnames]).to(dev)
    T = model.encode_text(tok).float()
    T = T / T.norm(dim=-1, keepdim=True)
F["text"] = T.cpu()
torch.save(F, feat_path)
print(f"features done in {(time.time() - t_start) / 60:.1f} min", flush=True)
del model
torch.cuda.empty_cache()

Xtr = {"z": torch.nn.functional.normalize(F["train"]["z"], dim=-1).to(dev),
       "h": F["train"]["h"].to(dev)}
Xte = {"z": torch.nn.functional.normalize(F["test"]["z"], dim=-1).to(dev),
       "h": F["test"]["h"].to(dev)}
ytr, yte, T = F["train"]["y"].to(dev), F["test"]["y"].to(dev), F["text"].to(dev)


# ---------------------------------------------------------------- incremental heads
class NCM:
    def __init__(self, d): self.S = torch.zeros(100, d, device=dev, dtype=torch.float64); self.n = torch.zeros(100, device=dev)
    def add(self, X, y): self.S.index_add_(0, y, X.double()); self.n += torch.bincount(y, minlength=100)
    def scores(self, X, seen):
        mu = torch.nn.functional.normalize((self.S[seen] / self.n[seen, None]).float(), dim=-1)
        return torch.nn.functional.normalize(X, dim=-1) @ mu.T


class LDA:
    """Shared within-class covariance (exact, order-invariant) + shrinkage to scaled identity."""
    def __init__(self, d):
        self.d = d; self.S = torch.zeros(100, d, device=dev, dtype=torch.float64)
        self.n = torch.zeros(100, device=dev, dtype=torch.float64); self.XX = torch.zeros(d, d, device=dev, dtype=torch.float64)
    def stats(self, X, y):
        Xd = X.double()
        S = torch.zeros(100, self.d, device=dev, dtype=torch.float64).index_add_(0, y, Xd)
        return S, torch.bincount(y, minlength=100).double(), Xd.T @ Xd
    def add_stats(self, st): self.S += st[0]; self.n += st[1]; self.XX += st[2]
    def fit(self, seen, gamma, extra=None):
        S, n, XX = self.S.clone(), self.n.clone(), self.XX.clone()
        if extra is not None: S += extra[0]; n += extra[1]; XX += extra[2]
        mu = S[seen] / n[seen, None]
        Sw = (XX - (mu.T * n[seen]) @ mu) / (n[seen].sum() - len(seen))
        Sig = (1 - gamma) * Sw + gamma * torch.trace(Sw) / self.d * torch.eye(self.d, device=dev, dtype=torch.float64)
        W = torch.linalg.solve(Sig, mu.T)                      # d x K
        b = -0.5 * (mu * W.T).sum(1)
        return W.float(), b.float()


class Ridge:
    """RanPAC phase-2 head: G=sum phi phi^T, C=sum phi y^T, W=(G+lam I)^-1 C (equals joint ridge)."""
    def __init__(self, d_in, M=None, seed=0):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.R = None if M is None else torch.randn(d_in, M, device=dev, generator=g)
        D = d_in if M is None else M
        self.G = torch.zeros(D, D, device=dev, dtype=torch.float64); self.C = torch.zeros(D, 100, device=dev, dtype=torch.float64)
        self.D = D
    def phi(self, X): return X if self.R is None else torch.relu(X @ self.R)
    def stats(self, X, y):
        G = torch.zeros_like(self.G); C = torch.zeros_like(self.C)
        for i in range(0, len(X), 4096):
            P = self.phi(X[i:i + 4096]).double()   # fp64 accumulation: fp32 rounding made G indefinite (v1 crash)
            G += P.T @ P
            C += P.T @ torch.nn.functional.one_hot(y[i:i + 4096], 100).double()
        return G, C
    def add_stats(self, st): self.G += st[0]; self.C += st[1]
    def fit(self, seen, lam, extra=None):
        G = self.G + (extra[0] if extra is not None else 0)
        C = (self.C + (extra[1] if extra is not None else 0))[:, seen]
        A = G + lam * torch.eye(self.D, device=dev, dtype=torch.float64)
        L, info = torch.linalg.cholesky_ex(A)
        if info.item() == 0:
            return torch.cholesky_solve(C, L).float()
        return torch.linalg.solve(A, C).float()          # LU fallback if numerically not PD
    def scores(self, X, W):
        return torch.cat([self.phi(X[i:i + 4096]) @ W for i in range(0, len(X), 4096)])


def acc(scores, y, seen_t):
    return (seen_t[scores.argmax(1)] == y).float().mean().item() * 100


def run(order_name, order, inc, feat, method, M=None):
    order_t = torch.tensor(order, device=dev)
    rank = torch.empty(100, dtype=torch.long, device=dev); rank[order_t] = torch.arange(100, device=dev)
    task_of_tr, task_of_te = rank[ytr] // inc, rank[yte] // inc
    ntask = 100 // inc
    X, Xt = Xtr[feat], Xte[feat]
    d = X.shape[1]
    head = {"NCM": lambda: NCM(d), "LDA": lambda: LDA(d), "RIDGE": lambda: Ridge(d),
            "RP": lambda: Ridge(d, M), "ZS": lambda: None}[method]()
    gen = torch.Generator(device="cpu").manual_seed(0)
    A = np.zeros((ntask, ntask)); accs, picks = [], []
    for t in range(ntask):
        seen = order_t[:(t + 1) * inc]
        mtr = task_of_tr == t
        Xc, yc = X[mtr], ytr[mtr]
        if method in ("LDA", "RIDGE", "RP"):
            # hyper-parameter chosen RanPAC-style: old stats + 80% of current task, evaluate on the other 20%
            perm = torch.randperm(len(yc), generator=gen).to(dev)
            k = int(0.8 * len(yc)); a_idx, b_idx = perm[:k], perm[k:]
            st80 = head.stats(Xc[a_idx], yc[a_idx])
            best = None
            for hp in (GAMMAS if method == "LDA" else LAMS):
                if method == "LDA":
                    W, b = head.fit(seen, hp, st80); s = Xc[b_idx] @ W + b
                else:
                    W = head.fit(seen, hp, st80); s = head.scores(Xc[b_idx], W)
                a = acc(s, yc[b_idx], seen)
                if best is None or a > best[0]: best = (a, hp)
            picks.append(best[1])
            head.add_stats(head.stats(Xc, yc))
        elif method == "NCM":
            head.add(Xc, yc)
        mte = task_of_te < t + 1
        if method == "ZS":
            s = Xt[mte] @ T[seen].T
        elif method == "NCM":
            s = head.scores(Xt[mte], seen)
        elif method == "LDA":
            W, b = head.fit(seen, best[1]); s = Xt[mte] @ W + b
        else:
            W = head.fit(seen, best[1]); s = head.scores(Xt[mte], W)
        pred = seen[s.argmax(1)]
        yt, tt = yte[mte], task_of_te[mte]
        accs.append((pred == yt).float().mean().item() * 100)
        for j in range(t + 1):
            A[t, j] = (pred[tt == j] == yt[tt == j]).float().mean().item() * 100
    fr = [np.mean([A[:t, j].max() - A[t, j] for j in range(t)]) for t in range(1, ntask)]
    return {"order": order_name, "tasks": ntask, "feat": feat, "method": method + (str(M) if M else ""),
            "avg": round(float(np.mean(accs)), 2), "last": round(accs[-1], 2),
            "avg_fr": round(float(np.mean(fr)), 2), "last_fr": round(float(fr[-1]), 2),
            "acc_per_step": [round(a, 2) for a in accs], "hparams": picks}


results = []
res_path = f"{OUT}/p0_results.jsonl"
open(res_path, "w").close()
for oname, order in ORDERS.items():
    for inc in INCS:
        jobs = [("z", "ZS", None)] + [(f, m, None) for f in ("z", "h") for m in ("NCM", "LDA", "RIDGE")] \
             + [(f, "RP", M) for f in ("z", "h") for M in RP_DIMS[oname]]
        for feat, method, M in jobs:
            t0 = time.time()
            try:
                r = run(oname, order, inc, feat, method, M)
            except Exception as e:                       # never lose the whole run (and features) to one job
                print(f"FAILED {oname} inc={inc} {feat} {method}{M or ''}: {e!r}", flush=True)
                torch.cuda.empty_cache()
                continue
            r["sec"] = round(time.time() - t0, 1)
            results.append(r)
            with open(res_path, "a") as f: f.write(json.dumps(r) + "\n")
            print(f"{oname:9s} T={r['tasks']:2d} {feat} {r['method']:8s} avg {r['avg']:6.2f} last {r['last']:6.2f} "
                  f"lastFR {r['last_fr']:5.2f} ({r['sec']}s) hp={r['hparams'][-1] if r['hparams'] else '-'}", flush=True)
        torch.cuda.empty_cache()

print(f"\nTOTAL {(time.time() - t_start) / 60:.1f} min")
print("\n=== repo order summary (Avg / Last) ===")
for r in results:
    if r["order"] == "repo":
        print(f"T={r['tasks']:2d} {r['feat']} {r['method']:8s} {r['avg']:6.2f} / {r['last']:6.2f}")
os.system(f"rm -rf {OUT}/data")
