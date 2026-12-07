
# ===================== E2.1: cost of Gaussian re-generation of head statistics (PLAN v0.8, section 4.3) =====
# Precondition for P2c (drift compensation through stored per-class Gaussians). On the FROZEN multi-layer features
# (L8-12n, 3840-d, from job p1-E14), compare the RP-ridge head (M=10k, GCV) built from:
#   exact      : real features (reference, = P1 best 82.81)
#   mean       : per-class mean only (Sigma = 0)
#   shared     : per-class mean + pooled within-class covariance (LDA-type Gaussian)
#   lowrank64  : per-class mean + rank-64 per-class covariance + isotropic residual
#   full       : per-class mean + full per-class covariance (matches 1st and 2nd moments exactly in u-space)
# Pseudo-features are pushed through phi = ReLU(R^T u) to build G, C. Last only (head is order-invariant).
import glob, json, os, time
OUT = os.environ.get("OUT", "/kaggle/working")
MRP = int(os.environ.get("MRP", "10000"))  # local smoke test only
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
fp = glob.glob(os.environ.get("FEAT_GLOB", "/kaggle/input/**/features_multilayer_openai_vitb16_cifar100.pt"), recursive=True)
log("features:", fp)
Fm = torch.load(fp[0])


def build(split):
    f = Fm[split]
    return torch.cat([torch.nn.functional.normalize(f[l].float(), dim=-1) for l in (8, 9, 10, 11, 12)], 1).to(DEV)


Utr, Ute = build("train"), build("test")
ytr, yte = Fm["train"]["y"].to(DEV), Fm["test"]["y"].to(DEV)
d = Utr.shape[1]
res_path = f"{OUT}/e21.jsonl"
open(res_path, "w").close()
lams = lam_grid()


def evaluate(name, st, extra=None):
    sol = gcv_solve(st.G, st.C, st.N, lams)
    P = st.phi(Ute)
    oa = oracle_accs(sol, P, yte, lams)
    last = (st.scores(Ute, sol["W"]).argmax(1) == yte).float().mean().item() * 100
    row = {"exp": "E2.1", "variant": name, "last_gcv": round(last, 2), "lam_gcv": sol["lam"],
           "last_oracle": round(float(oa.max()), 2), "lam_oracle": float(lams[int(oa.argmax())]),
           "elapsed_min": round((time.time() - t0) / 60, 1), **(extra or {})}
    open(res_path, "a").write(json.dumps(row) + "\n")
    log(json.dumps(row))
    del sol, P
    torch.cuda.empty_cache()


def gauss_stats(kind, n_per=500, rank=64, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    st = RPStats(d, MRP, seed=0)
    pooled = None
    if kind == "shared":
        Sw = torch.zeros(d, d, device=DEV, dtype=F64)
        for c in range(100):
            X = Utr[ytr == c].double(); Xc = X - X.mean(0)
            Sw += Xc.T @ Xc
        Sw /= (len(Utr) - 100)
        e, V = torch.linalg.eigh(Sw.float()); pooled = V * e.clamp_min(0).sqrt()       # Sw = pooled pooled^T
    for c in range(100):
        X = Utr[ytr == c]
        mu = X.mean(0)
        if kind == "mean":
            Z = mu[None].expand(n_per, d)
        else:
            eps_ = torch.randn(n_per, d, device=DEV, generator=g)
            if kind == "shared":
                Z = mu + eps_ @ pooled.T
            else:
                Xc = (X - mu).float()
                Sc = Xc.T @ Xc / (len(X) - 1)
                e, V = torch.linalg.eigh(Sc)
                e = e.clamp_min(0)
                if kind == "full":
                    Z = mu + (eps_ * e.sqrt()) @ V.T
                else:  # lowrank + isotropic residual: Sigma ~ V_r diag(e_r) V_r^T + s2 (I - V_r V_r^T)
                    er, Vr = e[-rank:], V[:, -rank:]
                    s2 = float((e.sum() - er.sum()) / (d - rank))
                    a = eps_ @ Vr                         # coordinates of the same N(0,I) draw in span(V_r)
                    Z = mu + (a * er.sqrt()) @ Vr.T + math.sqrt(s2) * (eps_ - a @ Vr.T)   # exact N(mu, Sigma_r)
        st.add(Z, torch.full((n_per,), c, device=DEV, dtype=torch.long))
    return st


st = RPStats(d, MRP, seed=0); st.add(Utr, ytr)
evaluate("exact", st)
del st
for kind, n_per in (("mean", 500), ("shared", 500), ("lowrank64", 500), ("full", 500), ("full", 2000)):
    try:
        st = gauss_stats(kind, n_per)
        evaluate(kind, st, {"n_per_class": n_per})
        del st
    except Exception as e:
        log(f"FAILED {kind} {n_per}: {e!r}")
    torch.cuda.empty_cache()
log("TOTAL")
