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


def safe_eigh(G):
    """eigh with fallbacks: symmetrize + float64, then a tiny relative jitter, then CPU.
    Guards against cuSOLVER 'failed to converge' on ill-conditioned Gram matrices (seen in P3 SeqFT-50)."""
    G = 0.5 * (G + G.T)
    try:
        return torch.linalg.eigh(G)
    except Exception:
        pass
    G64 = G.double(); jit = 1e-10 * float(G64.diagonal().abs().mean().clamp_min(1e-30))
    I = torch.eye(G.shape[0], dtype=G64.dtype, device=G.device)
    for g in (G64, G64 + jit * I, (G64 + jit * I).cpu()):
        try:
            e, V = torch.linalg.eigh(g)
            return e.to(G.dtype).to(G.device), V.to(G.dtype).to(G.device)
        except Exception:
            continue
    raise RuntimeError("safe_eigh: all fallbacks failed")


def gcv_solve(G, C, N, lams, W0=None, eig=None, yy=None):
    """Exact GCV for multi-output ridge from sufficient statistics (Prop. C1.1), optional prior mean W0:
        W = W0 + (G + lam I)^-1 (C - G W0)
    With Y~ = Y - Psi W0:  ||Y~||^2 = N - 2 tr(W0^T C) + tr(W0^T G W0),  Psi^T Y~ = C - G W0.
    RSS(lam) = ||Y~||^2 - sum_i ||c_i||^2 (e_i + 2 lam)/(e_i + lam)^2,  df = sum e_i/(e_i+lam),
    GCV = N RSS / (N - df)^2.  Returns dict with best lam, W, gcv curve, and (optionally) eigen-cache."""
    if eig is None:
        e, V = safe_eigh(G)
        e = e.clamp_min(0)
    else:
        e, V = eig                                  # reuse decomposition (same G, different prior mean)
    if W0 is None:
        # yy = ||Y||_F^2; equals N for one-hot (or weighted one-hot with N = sum of weights) targets.
        # Pass it explicitly for real-valued targets (e.g. drift regression in P2c).
        Ct, yy = C, float(N) if yy is None else float(yy)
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
    # GCV is only defined for df < N. With weighted pseudo-rows (w < 1) the row count exceeds N, so df -> rank(G) > N
    # as lam -> 0 and (N - df)^2 passes through 0: the formula then spuriously favours the smallest lam (interpolating
    # head at chance level; seen at tasks 2-5 of every 50-task P2c-P4a run). Restrict to admissible lam.
    gcv = torch.where(df < N, gcv, torch.full_like(gcv, float("inf")))
    k = int(torch.argmin(gcv)) if bool(torch.isfinite(gcv).any()) else len(lams) - 1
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


# ===================== P2c helpers: Gaussian pseudo-feature banks + drift compensation (PLAN C3.3, E2.1) =========
def gauss_bank(U, y, classes, n_per=1000, rank=64, seed=0, mm=False):
    """Per class: mean + rank-r covariance + isotropic residual (E2.1 'lowrank64', -1.6 pt at 500 samples).
    Returns {class: fp16 CPU tensor n_per x d} of samples from N(mu_c, Sigma_c^(r)).
    mm (H1, PLAN 4.9): moment-matched draws. Antithetic pairs (+xi, -xi) make the sample mean exactly mu_c; the
    coordinates in span(V_r) are whitened so their sample covariance is exactly diag(e_r). The residual keeps
    E = s2 (I - V_r V_r^T) but is only antithetic (n < d). Affine/mean-shift drift maps preserve both properties."""
    g = torch.Generator(device=U.device).manual_seed(seed)
    d, out = U.shape[1], {}
    for c in classes.tolist():
        X = U[y == c].float(); mu = X.mean(0); Xc = X - mu
        e, V = torch.linalg.eigh(Xc.T @ Xc / max(len(X) - 1, 1))
        e = e.clamp_min(0)
        er, Vr = e[-rank:], V[:, -rank:]
        s2 = float((e.sum() - er.sum()) / (d - rank))
        if mm:
            h = torch.randn(n_per // 2, d, device=U.device, generator=g)
            eps_ = torch.cat([h, -h])
            a = eps_ @ Vr                                              # mean exactly 0 (antithetic)
            Ca = a.T @ a / len(a)
            Lc = torch.linalg.cholesky(Ca.double() + 1e-10 * torch.eye(rank, device=U.device, dtype=F64))
            aw = torch.linalg.solve_triangular(Lc, a.double().T, upper=False).T.float()   # aw^T aw / n = I
            res = eps_ - a @ Vr.T
            Z = mu + (aw * er.sqrt()) @ Vr.T + math.sqrt(max(s2, 0.0)) * res
        else:
            eps_ = torch.randn(n_per, d, device=U.device, generator=g)
            a = eps_ @ Vr
            Z = mu + (a * er.sqrt()) @ Vr.T + math.sqrt(max(s2, 0.0)) * (eps_ - a @ Vr.T)
        out[c] = Z.half().cpu()
    return out


def add_bank(st, bank, w, rb=False, dev=DEV):
    """Add pseudo-features of every class to (G, C, N) with weight w.
    rb (H1): Rao-Blackwellised C. Each pre-activation a_j = r_j^T z is exactly Gaussian when z is, so
    E[ReLU(a_j)] = m_j Phi(m_j/s_j) + s_j phi(m_j/s_j) with (m_j, s_j) the class' pre-activation mean/std:
    C_c = w n E[phi] has no Monte-Carlo noise; only G is estimated from samples."""
    sq2 = math.sqrt(2.0)
    for c, Z in bank.items():
        Z = Z.to(dev).float()
        A = Z @ st.R
        P = torch.relu(A)
        st.G += (P.T @ P).double() * w
        if rb:
            m, sd = A.mean(0).double(), A.std(0).double().clamp_min(1e-12)
            r = m / sd
            Ephi = m * 0.5 * (1 + torch.erf(r / sq2)) + sd * torch.exp(-0.5 * r * r) / math.sqrt(2 * math.pi)
            st.C[:, c] += w * len(Z) * Ephi
        else:
            st.C[:, c] += P.sum(0).double() * w
        st.N += w * len(Z)
        del Z, A, P


def lin_drift(Ub, Ua, lams=None):
    """Affine drift model u_after = u_before + [u_before, 1] W, W by multi-output ridge with GCV (Prop. C1.1).
    Large lam -> W -> 0 (no compensation): GCV decides how much of the drift is predictable."""
    one = torch.ones(len(Ub), 1, device=Ub.device)
    X = torch.cat([Ub.float(), one], 1).double(); Y = (Ua.float() - Ub.float()).double()
    sol = gcv_solve(X.T @ X, X.T @ Y, len(X), lam_grid() if lams is None else lams, yy=float((Y ** 2).sum()))
    W = sol["W"].float()
    k = int(np.argmin(sol["gcv"]))
    info = {"lam": sol["lam"], "r2_in": round(1 - float(sol["rss"][k]) / float((Y ** 2).sum()), 4)}
    del sol
    return (lambda Z: Z + torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1) @ W), info


def kern_drift(Ub, Ua, qs=(0.01, 0.03, 0.1, 0.3, 1.0, 1e9)):
    """Nadaraya-Watson drift field (SDC / HopDC): delta(z) = sum_i softmax_i(-||z-u_i||^2 / 2s2) delta_i.
    Bandwidth s2 = q * median pairwise sq. distance, q by leave-one-out error on the current-task pairs.
    q = 1e9 is the constant mean shift."""
    Ub, D = Ub.float(), (Ua.float() - Ub.float())
    sq = (Ub * Ub).sum(1)
    D2 = (sq[:, None] + sq[None] - 2 * Ub @ Ub.T).clamp_min(0)
    off = ~torch.eye(len(Ub), dtype=torch.bool, device=Ub.device)
    med = float(D2[off].median())
    tot = float((D ** 2).sum(1).mean())
    errs = []
    for q in qs:
        K = (-D2 / (2 * q * med)).masked_fill(~off, float("-inf")).softmax(1)
        errs.append(float(((K @ D - D) ** 2).sum(1).mean()))
    k = int(np.argmin(errs)); s2 = qs[k] * med
    info = {"q": qs[k], "r2_loo": round(1 - errs[k] / tot, 4), "r2_loo_all": [round(1 - e / tot, 4) for e in errs]}
    del D2

    def f(Z, bs=2048):
        out = []
        for i in range(0, len(Z), bs):
            z = Z[i:i + bs]
            d2 = ((z * z).sum(1)[:, None] + sq[None] - 2 * z @ Ub.T).clamp_min(0)
            out.append(z + (-d2 / (2 * s2)).softmax(1) @ D)
        return torch.cat(out)
    return f, info


def apply_bank(bank, fn, dev=DEV):
    return {c: fn(Z.to(dev).float()).half().cpu() for c, Z in bank.items()}


def add_weighted(st, Z, y, w, bs=4096):
    """Weighted sufficient statistics: G += w sum phi phi^T, C += w sum phi y^T, N += w n (fp32 chunk products)."""
    for i in range(0, len(Z), bs):
        P = st.phi(Z[i:i + bs].float())
        st.G += (P.T @ P).double() * w
        st.C += (P.T @ torch.nn.functional.one_hot(y[i:i + bs], st.K).float()).double() * w
    st.N += w * len(Z)


# ===================== P2e: published drift-compensation baselines re-implemented in our pipeline ==============
def sldc_drift(Ub, Ua, gamma=1e-4, alpha=1.0):
    """alpha1-SLDC (Rao et al., arXiv 2511.09926, Eqs. 6-8): linear operator on L2-normalised current-task features,
    A = F_t F_{t-1}^T (F_{t-1} F_{t-1}^T + gamma I)^-1, no bias, fixed gamma = 1e-4; shrink A <- (1-w)A + wI,
    w = exp(-n_t / (alpha d)), alpha = 1 (Alg. 1). Applied to every pseudo-sample (mu -> A mu, Sigma -> A Sigma A^T).
    Our u has norm sqrt(5) for every sample, so L2-normalisation is a uniform rescaling and the linear map applies to raw u."""
    Xb = torch.nn.functional.normalize(Ub.float(), dim=1).double()
    Xa = torch.nn.functional.normalize(Ua.float(), dim=1).double()
    n, d = Xb.shape
    I = torch.eye(d, dtype=F64, device=Xb.device)
    At = torch.linalg.solve(Xb.T @ Xb + gamma * I, Xb.T @ Xa)           # = A^T  (row-vector convention z -> z A^T)
    w = math.exp(-n / (alpha * d))
    At = ((1 - w) * At + w * I).float()
    r2 = 1 - float(((Xb.float() @ At - Xa.float()) ** 2).sum() / ((Xa - Xb) ** 2).sum())
    return (lambda Z: Z @ At), {"w": round(w, 4), "r2_in_vs_identity": round(r2, 4)}


def _ledoit_wolf(Xc, nobs):
    """Ledoit-Wolf (2004) shrinkage of S = Xc^T Xc / nobs towards (tr S / d) I. Xc: centred rows (double)."""
    d = Xc.shape[1]
    S = Xc.T @ Xc / nobs
    m = float(torch.trace(S)) / d
    d2 = float(((S - m * torch.eye(d, dtype=S.dtype, device=S.device)) ** 2).sum())
    b2 = (float(((Xc * Xc).sum(1) ** 2).sum()) - nobs * float((S ** 2).sum())) / nobs ** 2
    rho = min(max(b2, 0.0), d2) / d2 if d2 > 0 else 1.0
    return (1 - rho) * S + rho * m * torch.eye(d, dtype=S.dtype, device=S.device), rho


def _sym_fn(S, fn):
    e, V = torch.linalg.eigh(S)
    return (V * fn(e.clamp_min(1e-12))) @ V.T


def ot_drift(Ub, Ua, yb):
    """DMC-OT (Chen et al., arXiv 2511.10974, Eqs. 3-4): one global Gaussian W2 optimal-transport affine map between
    class-averaged pre/post statistics of the current task: T = S0^-1/2 (S0^1/2 S1 S0^1/2)^1/2 S0^-1/2,
    b = m1 - T m0, with S = mean_y Sigma_y (pooled within-class) + Ledoit-Wolf shrinkage. z -> T z + b (full)."""
    Xb, Xa = Ub.double(), Ua.double()
    cls = yb.unique()
    mb = torch.stack([Xb[yb == c].mean(0) for c in cls]); ma = torch.stack([Xa[yb == c].mean(0) for c in cls])
    Cb = torch.cat([Xb[yb == c] - mb[i] for i, c in enumerate(cls)])
    Ca = torch.cat([Xa[yb == c] - ma[i] for i, c in enumerate(cls)])
    S0, r0 = _ledoit_wolf(Cb, len(Cb)); S1, r1 = _ledoit_wolf(Ca, len(Ca))
    h = _sym_fn(S0, torch.sqrt); hi = _sym_fn(S0, lambda e: 1 / torch.sqrt(e))
    T = hi @ _sym_fn(h @ S1 @ h, torch.sqrt) @ hi
    T = (T + T.T) / 2
    m0, m1 = mb.mean(0), ma.mean(0)
    b = (m1 - T @ m0).float(); Tf = T.float()
    return (lambda Z: Z @ Tf + b), {"lw_pre": round(r0, 4), "lw_post": round(r1, 4)}


def sdc_drift(Ub, Ua, sigma=0.2):
    """SDC (Yu et al., CVPR 2020) as used by SSIAT / EFC: Gaussian-kernel weighted mean of current-task drifts around
    the old prototype, FIXED sigma (0.2 for CIFAR-100 on unit-norm embeddings). Our u = 5 unit-norm blocks, i.e.
    sqrt(5) x a unit vector, so the equivalent bandwidth is s2 = 5 sigma^2. Mean-only application (prototype shift)."""
    Ub, D = Ub.float(), (Ua.float() - Ub.float())
    sq = (Ub * Ub).sum(1); s2 = float((Ub[0] * Ub[0]).sum()) * sigma ** 2

    def f(Z, bs=2048):
        out = []
        for i in range(0, len(Z), bs):
            z = Z[i:i + bs]
            d2 = ((z * z).sum(1)[:, None] + sq[None] - 2 * z @ Ub.T).clamp_min(0)
            out.append(z + (-d2 / (2 * s2)).softmax(1) @ D)
        return torch.cat(out)
    return f, {"s2": round(s2, 4)}


# ===================== P2d: mean-only compensation + leave-one-class-out (LOCO) model selection (PLAN 4.5) ======
def apply_bank_mean(bank, fn, dev=DEV):
    """Move every pseudo-feature of class c by the SAME vector fn(mu_c) - mu_c (shape of Sigma_c preserved)."""
    out = {}
    for c, Z in bank.items():
        Z = Z.to(dev).float(); m = Z.mean(0, keepdim=True)
        out[c] = (Z + (fn(m) - m)).half().cpu()
    return out


def loco_m_r2(Ub, Ua, yb, lams=None):
    """P4a gate: LOCO class-mean R^2 of the affine-ridge drift model (best lam), i.e. how well the drift of an
    UNSEEN class mean is predicted from the other current classes. Same estimator as drift_suite's loco_m."""
    lams = torch.logspace(-3, 5, 17, dtype=F64) if lams is None else lams
    X = torch.cat([Ub.float(), torch.ones(len(Ub), 1, device=Ub.device)], 1).double()
    Y = (Ua.float() - Ub.float()).double()
    G, C = X.T @ X, X.T @ Y
    err_m = torch.zeros(len(lams), dtype=F64); base_m = 0.0
    for k in yb.unique().tolist():
        mk = yb == k
        Xk, Yk = X[mk], Y[mk]
        e, V = safe_eigh(G - Xk.T @ Xk); e = e.clamp_min(0)
        B = (V.T @ (C - Xk.T @ Yk)).float()
        a, ym = (Xk.mean(0) @ V).float(), Yk.mean(0).float()
        for i, l in enumerate(lams.tolist()):
            err_m[i] += float((((a / (e.float() + l)) @ B - ym) ** 2).sum())
        base_m += float((ym ** 2).sum())
    return 1 - float(err_m.min()) / max(base_m, 1e-30)


def drift_suite(Ub, Ua, yb, lams=None, ranks=(0, 1, 2, 4, 8, 16, 32, 64)):
    """Affine drift models delta(u) = [u,1] W fitted on the current task, with hyper-parameters chosen for
    EXTRAPOLATION TO OTHER CLASSES: leave-one-class-out over the current task's classes.
      lin_m  : lam by GCV (in-distribution), mean-only application
      loco   : lam minimising LOCO per-sample error, full affine application
      loco_m : lam minimising LOCO class-mean error, mean-only application
      rr_m   : reduced-rank (rank r of the fitted drift, r by LOCO class-mean error; r=0 = constant mean shift),
               lam = loco_m's, mean-only application.
    Returns {name: (fn, mean_only)}, info."""
    lams = torch.logspace(-3, 5, 17, dtype=F64) if lams is None else lams
    X = torch.cat([Ub.float(), torch.ones(len(Ub), 1, device=Ub.device)], 1).double()
    Y = (Ua.float() - Ub.float()).double()
    G, C = X.T @ X, X.T @ Y
    classes = yb.unique().tolist()
    err_s = torch.zeros(len(lams), dtype=F64); err_m = torch.zeros(len(lams), dtype=F64)
    base_s = base_m = 0.0
    for k in classes:
        mk = yb == k
        Xk, Yk = X[mk], Y[mk]
        e, V = torch.linalg.eigh(G - Xk.T @ Xk); e = e.clamp_min(0)
        A, B = (Xk @ V).float(), (V.T @ (C - Xk.T @ Yk)).float()
        a, ym, Ykf = (Xk.mean(0) @ V).float(), Yk.mean(0).float(), Yk.float()
        for i, l in enumerate(lams.tolist()):
            dd = 1.0 / (e.float() + l)
            err_s[i] += float((((A * dd) @ B - Ykf) ** 2).sum())
            err_m[i] += float((((a * dd) @ B - ym) ** 2).sum())
        base_s += float((Ykf ** 2).sum()); base_m += float((ym ** 2).sum())
    lam_s, lam_m = float(lams[int(err_s.argmin())]), float(lams[int(err_m.argmin())])
    # rank selection (LOCO, class-mean error) at lam_m
    err_r = torch.zeros(len(ranks), dtype=F64)
    for k in classes:
        mk = yb == k
        Xk, Yk, Xr, Yr = X[mk], Y[mk], X[~mk], Y[~mk]
        e, V = torch.linalg.eigh(G - Xk.T @ Xk); e = e.clamp_min(0)
        W = (V @ ((V.T @ (C - Xk.T @ Yk)) / (e + lam_m)[:, None])).float()
        F = Xr.float() @ W
        _, Q = torch.linalg.eigh(F.T @ F); Q = Q.flip(1)            # right singular vectors, descending
        pm, ym = Xk.float().mean(0) @ W, Yk.float().mean(0)
        for j, r in enumerate(ranks):
            pr = Yr.float().mean(0) if r == 0 else (pm @ Q[:, :r]) @ Q[:, :r].T
            err_r[j] += float(((pr - ym) ** 2).sum())
    r_best = ranks[int(err_r.argmin())]
    # final models on all current pairs
    sol = gcv_solve(G, C, len(X), lams, yy=float((Y ** 2).sum()))
    e, V, Ch = sol["e"], sol["V"], sol["Ch"]
    Wof = lambda l: (V @ (Ch / (e + l)[:, None])).float()
    W_gcv, W_s, W_m = Wof(sol["lam"]), Wof(lam_s), Wof(lam_m)
    if r_best == 0:
        shift = Y.float().mean(0)
        f_rr = lambda Z: Z + shift
    else:
        F = X.float() @ W_m
        _, Q = torch.linalg.eigh(F.T @ F); Qr = Q.flip(1)[:, :r_best]
        W_r = (W_m @ Qr) @ Qr.T
        f_rr = lambda Z: Z + torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1) @ W_r
    aff = lambda W: (lambda Z: Z + torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1) @ W)
    info = {"lam_gcv": sol["lam"], "lam_loco": lam_s, "lam_loco_m": lam_m, "rank": r_best,
            "r2_loco": round(1 - float(err_s.min()) / max(base_s, 1e-30), 4), "r2_loco_m": round(1 - float(err_m.min()) / max(base_m, 1e-30), 4),
            "r2_rank": round(1 - float(err_r.min()) / max(base_m, 1e-30), 4),
            "mse_m": float(err_m.min()) / len(classes),            # LOCO squared error of a class-mean drift (H5)
            "r2_loco_m_at_gcv": round(1 - float(err_m[int((lams - sol["lam"]).abs().argmin())]) / max(base_m, 1e-30), 4)}
    del sol
    return {"lin_m": (aff(W_gcv), True), "loco": (aff(W_s), False), "loco_m": (aff(W_m), True),
            "rr_m": (f_rr, True)}, info
# ===================== H1 (PLAN v0.17, 4.9): cutting the Gaussian tax tau_G on FROZEN features ==============
# Same protocol as E2.1 (features L8-12n from p1-E14, RP M=10k + ridge/GCV, Last only, head order-invariant), but
# with the exact P2c bank code path: lowrank64 Gaussian, weight 500/n per pseudo-sample.
#   iid      : current P2c bank (i.i.d. draws)
#   mm       : moment-matched draws (antithetic + whitened low-rank coordinates)
#   rb       : i.i.d. draws, Rao-Blackwellised C (closed-form E[ReLU])
#   mm+rb    : both
import json, os, time
OUT = os.environ.get("SPAN_OUT", ".")
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
Fm = torch.load(os.environ["FEAT"])
U = {sp: torch.cat([torch.nn.functional.normalize(Fm[sp][l].float(), dim=-1) for l in (8, 9, 10, 11, 12)], 1).to(DEV)
     for sp in ("train", "test")}
ytr, yte = Fm["train"]["y"].to(DEV), Fm["test"]["y"].to(DEV)
d, M = U["train"].shape[1], 10000
res = f"{OUT}/e21b.jsonl"; open(res, "w").close()


def ev(name, st, extra):
    sol = gcv_solve(st.G, st.C, st.N, lam_grid())
    acc = (st.scores(U["test"], sol["W"]).argmax(1) == yte).float().mean().item() * 100
    row = {"variant": name, "last": round(acc, 2), "lam": sol["lam"], **extra, "min": round((time.time() - t0) / 60, 1)}
    open(res, "a").write(json.dumps(row) + "\n"); log(json.dumps(row))
    del sol; torch.cuda.empty_cache()


st = RPStats(d, M, seed=0); st.add(U["train"], ytr); ev("exact", st, {}); del st
for n in (1000, 4000):
    for mm, rb in ((False, False), (True, False), (False, True), (True, True)):
        if n == 4000 and not (mm and rb) and not (not mm and not rb):
            continue
        accs = []
        for seed in (0, 1):
            bank = gauss_bank(U["train"], ytr, torch.arange(100), n_per=n, seed=seed, mm=mm)
            st = RPStats(d, M, seed=0); add_bank(st, bank, 500 / n, rb=rb)
            sol = gcv_solve(st.G, st.C, st.N, lam_grid())
            accs.append((st.scores(U["test"], sol["W"]).argmax(1) == yte).float().mean().item() * 100)
            del bank, st, sol; torch.cuda.empty_cache()
        row = {"variant": ("mm" if mm else "iid") + ("+rb" if rb else ""), "n_per": n, "last_seeds": [round(a, 2) for a in accs],
               "last": round(float(np.mean(accs)), 2), "min": round((time.time() - t0) / 60, 1)}
        open(res, "a").write(json.dumps(row) + "\n"); log(json.dumps(row))
log("DONE")
