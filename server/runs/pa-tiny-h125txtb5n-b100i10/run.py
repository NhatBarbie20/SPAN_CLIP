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
        self.W2 = 0.0                               # sum of squared row weights -> Kish effective sample size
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
        self.N += len(H); self.W2 += len(H)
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


GCV_DF_FRAC = 1.0   # admissible df < GCV_DF_FRAC * N (1.0 = original behaviour); set from CFG by the job


def n_eff(st):
    """Kish effective sample size (sum w)^2 / sum w^2 of the rows behind the statistics."""
    return float(st.N) ** 2 / max(float(st.W2), 1e-12)


def gcv_solve(G, C, N, lams, W0=None, eig=None, yy=None, n_adm=None, n_eff=None):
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
    # Weighted rows: the leverage of row i is w_i h_ii, and its weighted average is df * sum(w^2) / (sum w)^2 = df / n_eff.
    # So the GCV denominator must use the Kish effective sample size, not the weight sum N (S1.e: with class weights
    # 500 / n_c, N overstates the information and GCV drifts to interpolating heads).
    if n_eff is not None:
        gcv = rss / (1 - df / n_eff) ** 2
        n_adm = n_eff if n_adm is None else min(n_adm, n_eff)
    else:
        gcv = N * rss / (N - df) ** 2
    # GCV is only defined for df < N. With weighted pseudo-rows (w < 1) the row count exceeds N, so df -> rank(G) > N
    # as lam -> 0 and (N - df)^2 passes through 0: the formula then spuriously favours the smallest lam (interpolating
    # head at chance level; seen at tasks 2-5 of every 50-task P2c-P4a run). Restrict to admissible lam.
    # GCV_DF_FRAC < 1 additionally excludes the near-interpolating regime df -> N (seen when N < M on small
    # fine-grained datasets: GCV picks the grid minimum lam and the head collapses, e.g. CUB task 8 at 56%).
    # n_adm: number of actual rows. With class weights > 1 (CLS_BAL = 500) the weight sum N exceeds the row count, so
    # df < N would again admit interpolating heads (seen: task 1 of ImageNet-R at 5% accuracy). Use the smaller one.
    gcv = torch.where(df < GCV_DF_FRAC * (N if n_adm is None else min(N, n_adm)), gcv, torch.full_like(gcv, float("inf")))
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


def task_bounds(n, inc, init=None):
    """Class-count boundaries of the tasks: B<init> Inc<inc> (init=None -> B0 Inc<inc>, i.e. init = inc).
    Matches C3Box/PyCIL DataManager: first task has `init` classes, then `inc` per task (last one takes the rest)."""
    init = inc if init is None else init
    b = [0, min(init, n)]
    while b[-1] < n:
        b.append(min(b[-1] + inc, n))
    return b


def task_split(order, inc, ytr, yte, init=None):
    """order: class ids in arrival order (len n). Returns (order_t, task id of every train / test sample, ntask).
    The task boundaries themselves are available through task_bounds(len(order), inc, init)."""
    n = len(order)
    order_t = torch.tensor(order, device=DEV)
    rank = torch.empty(n, dtype=torch.long, device=DEV)
    rank[order_t] = torch.arange(n, device=DEV)
    b = torch.tensor(task_bounds(n, inc, init)[1:], device=DEV)
    tid = lambda y: torch.bucketize(rank[y], b, right=True)
    return order_t, tid(ytr), tid(yte), len(b)


REPO_ORDER = [87, 0, 52, 58, 44, 91, 68, 97, 51, 15, 94, 92, 10, 72, 49, 78, 61, 14, 8, 86, 84, 96, 18, 24,
              32, 45, 88, 11, 4, 67, 69, 66, 77, 47, 79, 93, 29, 50, 57, 83, 17, 81, 41, 12, 37, 59, 25, 20,
              80, 73, 1, 28, 6, 46, 62, 82, 53, 9, 31, 75, 38, 63, 33, 74, 27, 22, 36, 3, 16, 21, 60, 19, 70,
              90, 89, 43, 5, 42, 65, 76, 40, 30, 23, 85, 2, 95, 56, 48, 71, 64, 98, 13, 99, 7, 34, 55, 54, 26,
              35, 39]
def get_order(name, n):
    """Class arrival order. 'repo' = the MG-CLIP/DMNSP CIFAR-100 order (n = 100 only);
    'seedK' = np.random.RandomState(K).permutation(n) == C3Box/PyCIL's np.random.seed(K); np.random.permutation(n)."""
    if name == "repo":
        assert n == 100, "the repo order exists for CIFAR-100 only"
        return REPO_ORDER
    if not name.startswith("seed"):          # baselines' orders mapped into our label space (data/tools/prep_baselines.py)
        import json, os
        o = json.load(open(os.path.expanduser("~/CL_CLIP/data/extra_orders.json")))[name]
        assert len(o) == n and sorted(o) == list(range(n)), name
        return o
    return np.random.RandomState(int(name[4:])).permutation(n).tolist()


ORDERS = {"repo": REPO_ORDER,
          "seed1993": np.random.RandomState(1993).permutation(100).tolist(),
          "seed0": np.random.RandomState(0).permutation(100).tolist()}


def run_incremental(Htr, ytr, Hte, yte, order, inc, M, seed=0, lams=None, oracle=False,
                    Ztr=None, Zte=None, T=None, prior=None, rs=(1.0,), ss=(0.0,), poe=None, log=None, init=None, poe_loo=False):
    """Class-incremental run of the RP-ridge head with GCV-selected hyper-parameters.
    prior: None | 'noshift' | 'shift' (C1.2; requires Ztr/Zte/T). rs = lam2/lam1 ratios, ss = prior scales.
    poe: list of a-values for late fusion with zero-shot (C1.3; requires Zte, T)."""
    lams = lam_grid() if lams is None else lams
    order_t, ttr, tte, ntask = task_split(order, inc, ytr, yte, init)
    bnd = task_bounds(len(order), inc, init)
    use_z = prior is not None
    st = RPStats(Htr.shape[1], M, seed=seed, z_dim=(Ztr.shape[1] if use_z else 0), n_cls=len(order))
    A = np.zeros((ntask, ntask)); accs, picks, oracle_rows = [], [], []
    poe_accs = {a: [] for a in (poe or [])}
    loo_accs, loo_picks = [], []
    for t in range(ntask):
        m = ttr == t
        st.add(Htr[m], ytr[m], Ztr[m] if use_z else None)
        seen = order_t[:bnd[t + 1]]
        mte = tte <= t
        yt = yte[mte]
        y_idx = (yt[:, None] == seen[None]).float().argmax(1)
        C = st.C[:, seen]
        if not use_z:
            sol = gcv_solve(st.G, C, st.N, lams)
            kk = int(np.argmin(sol["gcv"])); pick = {"lam": sol["lam"], "dfN": round(float(sol["df"][kk]) / float(st.N), 3)}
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
            if poe_loo:                                   # PA.4: test-free choice of the fusion weight a
                a_, b_ = loo_poe_select(st, sol, W, Htr[m], ytr[m], Ztr[m], T, seen)
                f = torch.log_softmax(b_ * S, 1) + a_ * torch.log_softmax(cs, 1)
                loo_accs.append((f.argmax(1) == y_idx).float().mean().item() * 100); loo_picks.append((a_, b_))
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
    if loo_accs:
        out["poe_loo"] = {"avg": round(float(np.mean(loo_accs)), 2), "last": round(loo_accs[-1], 2),
                          "acc_per_step": [round(x, 2) for x in loo_accs], "picks": loo_picks}
    return out, (S, y_idx)


def loo_poe_select(st, sol, W, H, y, Z, T, seen, a_grid=(0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
                   betas=(0.3, 1, 3, 10, 30, 100), max_n=6000, bs=2048, wts=None):
    """Choose the product-of-experts weight a (and head temperature beta) WITHOUT test data (PA.4).
    Ridge leave-one-out scores in closed form on the current task's training images:
        S_-i = (S_i - h_ii y_i) / (1 - h_ii),   h_ii = phi_i^T (G + lam I)^-1 phi_i = sum_k (V^T phi_i)_k^2 / (e_k + lam).
    Zero-shot logits never saw these images, so they are already out-of-sample. Pick (beta, a) minimising the LOO NLL."""
    e, V, lam = sol["e"], sol["V"], sol["lam"]
    if len(H) > max_n:
        idx = torch.randperm(len(H), generator=torch.Generator(device="cpu").manual_seed(0))[:max_n].to(H.device)
        H, y, Z = H[idx], y[idx], Z[idx]
        wts = None if wts is None else wts[idx]
    yi = (y[:, None] == seen[None]).float().argmax(1)
    Sl = []
    for i in range(0, len(H), bs):
        P = st.phi(H[i:i + bs]).double()
        Q = P @ V
        h = ((Q ** 2) / (e + lam)).sum(1, keepdim=True)
        if wts is not None:
            h = h * wts[i:i + bs].double()[:, None]
        S = P @ W.double()
        Y = torch.nn.functional.one_hot(yi[i:i + bs], len(seen)).double()
        Sl.append(((S - h * Y) / (1 - h).clamp_min(1e-6)).float())
    Sl = torch.cat(Sl)
    ce = torch.nn.functional.cross_entropy
    beta = betas[int(np.argmin([ce(b * Sl, yi).item() for b in betas]))]
    lc = torch.log_softmax(100 * Z @ T[seen].T, 1)
    nll = [ce(torch.log_softmax(beta * Sl, 1) + a * lc, yi).item() for a in a_grid]
    return float(a_grid[int(np.argmin(nll))]), float(beta)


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
        s2 = float((e.sum() - er.sum()) / (d - rank)) if d > rank else 0.0      # rank = d: full Sigma_c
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
        st.N += w * len(Z); st.W2 += w * w * len(Z)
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
    st.N += w * len(Z); st.W2 += w * w * len(Z)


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


# ===================== S1 (PLAN 4.13): closed-form, test-free selection of lambda and of the text-visual fusion ======
def class_weights(y, mode):
    """Per-sample weights that equalise the total weight of every class in y (S1.3: class imbalance explains G > T).
    mode 'mean': w = mean class count / n_c (keeps N);  number: w = mode / n_c (e.g. 500 = weight of a replayed class)."""
    cls, inv, cnt = torch.unique(y, return_inverse=True, return_counts=True)
    ref = cnt.float().mean() if mode == "mean" else float(mode)
    return (ref / cnt.float())[inv]


def add_balanced(st, H, y, w, bs=4096):
    """Like RPStats.add but with per-sample weights w (G += sum w phi phi^T, C += sum w phi y^T, N += sum w)."""
    for i in range(0, len(H), bs):
        P = st.phi(H[i:i + bs].float()); wi = w[i:i + bs].float()[:, None]
        st.G += ((P * wi).T @ P).double()
        st.C += ((P * wi).T @ torch.nn.functional.one_hot(y[i:i + bs], st.K).float()).double()
    st.N += float(w.sum()); st.W2 += float((w.float() ** 2).sum())


def loo_scores(st, sol, H, y, seen, max_n=4000, bs=2048, wts=None):
    """Closed-form ridge leave-one-out scores of the current task's training images (see loo_poe_select).
    Returns Sl (n x K), class indices yi, the rows used, and (Q = phi V, Y) so other lambdas can be scored."""
    e, V, lam = sol["e"], sol["V"], sol["lam"]
    sel = torch.arange(len(H), device=H.device)
    if len(H) > max_n:
        sel = torch.randperm(len(H), generator=torch.Generator(device="cpu").manual_seed(0))[:max_n].to(H.device)
    yi = (y[sel][:, None] == seen[None]).float().argmax(1)
    Q = torch.cat([st.phi(H[sel[i:i + bs]]).double() @ V for i in range(0, len(sel), bs)])
    Y = torch.nn.functional.one_hot(yi, len(seen)).double()
    h = ((Q ** 2) / (e + lam)).sum(1, keepdim=True)
    if wts is not None:                       # weighted ridge: leverage of sample i is w_i h_ii
        h = h * wts[sel].double()[:, None]
    S = Q @ (sol["Ch"] / (e + lam)[:, None])
    return ((S - h * Y) / (1 - h).clamp_min(1e-6)).float(), yi, sel, Q, Y


def loo_lambda(sol, Q, Y, lams, wq=None):
    """lambda minimising the leave-one-out squared error on the current task's images (alternative to GCV, S1.4).
    Unlike GCV it needs no df < N restriction: near-interpolating lambdas have h_ii -> 1 and a huge LOO error."""
    e, Ch, Q2, best = sol["e"], sol["Ch"], Q ** 2, None
    for lam in lams.tolist():
        den = e + lam
        h = (Q2 / den).sum(1, keepdim=True)
        if wq is not None:
            h = h * wq
        Sl = (Q @ (Ch / den[:, None]) - h * Y) / (1 - h).clamp_min(1e-6)
        err = float(((Sl - Y) ** 2).sum(1).mean())
        if best is None or err < best[0]:
            best = (err, lam)
    lam = best[1]
    return lam, sol["V"] @ (Ch / (e + lam)[:, None])


_TAUS = (50.0, 100.0)
FUSE_GRID = {   # cs = cosine(image embedding, text embedding); tau = text temperature
    "poe": [{"a": a, "tau": t} for t in _TAUS for a in (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)],
    "mix": [{"w": w, "tau": t} for t in _TAUS for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)],
    "mg": [{"b": b, "tau": t} for t in _TAUS for b in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)],
}


def fuse_logits(form, S, cs, beta, p):
    """poe: product of experts; mix: mixture of the two posteriors; mg: MG-CLIP style text logits + b * visual probs."""
    lh = torch.log_softmax(beta * S, 1)
    if form == "poe":
        return lh + p["a"] * torch.log_softmax(p["tau"] * cs, 1)
    if form == "mix":
        lt, w = torch.log_softmax(p["tau"] * cs, 1), p["w"]
        if w <= 0:
            return lh
        if w >= 1:
            return lt
        return torch.logsumexp(torch.stack([lh + math.log(1 - w), lt + math.log(w)]), 0)
    return p["tau"] * cs + p["b"] * lh.exp()


def fuse_select(Sl, yi, cs, betas=(0.3, 1, 3, 10, 30, 100)):
    """Pick the head temperature, then per fusion form the parameters minimising the LOO NLL on the current task's
    images (Sl = leave-one-out head scores, cs = zero-shot cosines of the same images). 'all' = best form as well."""
    ce = torch.nn.functional.cross_entropy
    beta = float(betas[int(np.argmin([ce(b * Sl, yi).item() for b in betas]))])
    out = {"beta": beta}
    for form, grid in FUSE_GRID.items():
        nll = [ce(fuse_logits(form, Sl, cs, beta, q), yi).item() for q in grid]
        k = int(np.argmin(nll))
        out[form] = {"p": grid[k], "nll": nll[k]}
    f = min(FUSE_GRID, key=lambda k: out[k]["nll"])
    out["all"] = {"form": f, "p": out[f]["p"], "nll": out[f]["nll"]}
    return out


def class_gauss_cache(U, y, classes, rmax=64):
    """Per class (mean, all eigenvalues, top-rmax eigenvectors, n) and the pooled within-class covariance (top-rmax)."""
    d, cache, dof = U.shape[1], {}, 0
    Sw = torch.zeros(d, d, device=U.device, dtype=F64)
    for c in classes.tolist():
        X = U[y == c].float(); mu = X.mean(0); Xc = X - mu
        Sc = Xc.T @ Xc
        Sw += Sc.double(); dof += max(len(X) - 1, 1)
        e, V = torch.linalg.eigh(Sc / max(len(X) - 1, 1))
        cache[c] = (mu, e.clamp_min(0), V[:, -rmax:].clone(), len(X))
        del Sc, V
    ep, Vp = torch.linalg.eigh((Sw / dof).float())
    return cache, (ep.clamp_min(0), Vp[:, -rmax:].clone())


def add_gauss(st, cache, pool, n_per=1000, rank=64, a_pool=0.0, scale=1.0, w=0.5, seed=0):
    """Streamed Gaussian pseudo-features of every cached class, with a regularised covariance (S1.3):
        Sigma = (1 - a_pool) [rank-r part of Sigma_c + scale * s2_c P_perp] + a_pool [low-rank Sigma_pool + scale * s2_p P_perp].
    n_per=None -> the class' true sample count with weight 1 (isolates the sample-size / class-balance effect)."""
    dev = st.G.device
    g = torch.Generator(device=dev).manual_seed(seed)
    ep, Vp = pool
    d, rp = Vp.shape
    s2p = float((ep.sum() - ep[-rp:].sum()) / (d - rp))

    def draw(n, er, Vr, s2):
        eps_ = torch.randn(n, d, device=dev, generator=g)
        a = eps_ @ Vr
        return (a * er.sqrt()) @ Vr.T + math.sqrt(max(s2 * scale, 0.0)) * (eps_ - a @ Vr.T)

    for c, (mu, e, V, n_c) in cache.items():
        n, wc = (n_c, 1.0) if n_per is None else (n_per, w)
        er, Vr = e[-rank:], V[:, -rank:]
        s2 = float((e.sum() - er.sum()) / (d - rank))
        Z = mu + math.sqrt(1 - a_pool) * draw(n, er, Vr, s2)
        if a_pool > 0:
            Z = Z + math.sqrt(a_pool) * draw(n, ep[-rp:], Vp, s2p)
        add_weighted(st, Z, torch.full((n,), c, device=dev, dtype=torch.long), wc)
        del Z


# ===================== P2: continual adaptation + analytic head (PLAN v0.6, section C3.3) =====================
# MODE "P2a": LoRA trained on task 1 only, then frozen -> analytic head is exact (equals joint head on those feats)
# MODE "P2b": LoRA trained on every task with SOFT SPECTRAL PROJECTION (C2) applied to the *post-optimizer* update
#             of both LoRA factors; old-class head statistics are kept (stale), drift bounded by eps (C3.1).
#             C_EPS = None -> no projection (plain sequential LoRA fine-tuning, the "eps = inf" baseline).
# Head everywhere: multi-layer CLS (blocks 8-12, LN + L2 each, concat 3840-d) -> RP M=10k -> ridge, lam by GCV.
import json, math, os, subprocess, sys, time
CFG = {"MODE": "P2c", "C_EPS": 0.01, "CLS_COV": True, "BANK_MM": True, "HEAD_RB": True, "BANKS": ["none", "loco_m"], "STEP_S": 0.5, "GCV_DF_FRAC": 0.9, "TXT_POE": True, "BACKBONE": "openai", "DATASET": "tinyimagenet", "INIT_CLS": 100, "ORDER": "dmnsp_tinyimagenet", "SPLITS": [10], "STEP_T1": 0.5, "CLS_BAL": 500, "GCV_NEFF": True, "TAG": "pa-tiny-h125txtb5n-b100i10"}
if not os.environ.get("SPAN_NOPIP"):                            # server runs (env cl_clip) already have clip
    subprocess.run(f"{sys.executable} -m pip install -q ftfy regex git+https://github.com/openai/CLIP.git", shell=True, check=True)
import torch.nn as nn
import torchvision, clip
from torchvision import transforms as Tf

# ---- multi-dataset / multi-backbone (PLAN 4.11). Defaults reproduce every earlier CIFAR-100 / OpenAI job exactly.
if CFG.get("GPU_FRAC"):                          # hard cap for a light 3rd job: it OOMs itself, never its neighbours
    torch.cuda.set_per_process_memory_fraction(CFG["GPU_FRAC"])
GCV_DF_FRAC = CFG.get("GCV_DF_FRAC", 1.0)     # see gcv_solve; protocol-B small datasets need < 1
GAP_T1 = CFG.get("GAP_T1", 0.10)               # MG-CLIP gap-rule threshold at task 1 (None = train the full budget)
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

    def forward(self, x):
        if self.use_old:
            A, B = self.old
            return self.base(x) + (x @ A.T @ B.T) * self.scale
        if self.collect:
            f = x.detach().reshape(-1, x.shape[-1]).float()
            self.S += (f.T @ f).double(); self.n += f.shape[0]
            c = (x.detach()[:, 0] if BATCH_FIRST else x.detach()[0]).float()   # token 0 is CLS -> (B, d)
            self.S_cls += (c.T @ c).double(); self.n_cls += c.shape[0]
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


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
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_aug, idx.tolist()), batch_size=BS, shuffle=True,
                                     num_workers=4, drop_last=len(idx) > BS)
    params = [p for m in loras for p in (m.A, m.B)]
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


def reset_lora():
    for m in loras:
        with torch.no_grad():
            nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); m.B.zero_()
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
    if TXT_POE:   # PA.6: zero-shot experts. "fz" = original CLIP (computed once, before any training: LoRA B = 0),
        # "ad" = current adapted backbone. Fusion weight a and head temperature beta chosen by closed-form LOO on the
        # current task's training images (loo_poe_select) -> no test data, no old data.
        Ztr0 = extract_zh(ds_tr, torch.arange(len(ds_tr)))[0]; Zte0 = extract_zh(ds_te, torch.arange(len(ds_te)))[0]
        for b in BANKS:
            for src in ("fz", "ad"):
                accs[f"{b}+txt_{src}"], picks[f"{b}+txt_{src}"] = [], []
    for t in range(ntask):
        cls_t = order_t[bounds[t]:bounds[t + 1]]
        idx_t = torch.nonzero(ttr == t).squeeze(1)
        Ub = extract(ds_tr, idx_t) if t > 0 else None                # features under the PREVIOUS backbone
        refresh_projectors(c_eps)
        snap0 = [(m.A.detach().clone(), m.B.detach().clone()) for m in loras] if (t > 0 and (STEP_S != 1.0 or GATE_TAU)) or (t == 0 and STEP_T1 is not None) else None
        keep, loss, info = train_task(cls_t, c_eps, gap_tau=GAP_T1 if t == 0 else None,
                                      loco_beta=LOCO_BETA if t > 0 else 0.0)
        if info.get("pen_log"):
            log(f"  H3 penalty t={t + 1}: {info['pen_log']}")
        if snap0 is not None and GATE_TAU and t > 0:                  # P4a: data-driven per-task shrink
            s_t, ginfo = gate_update(loras, snap0, Ub, idx_t, t)
            gates.append({"t": t + 1, "s": s_t, **ginfo}); log(f"  gate t={t + 1}: s={s_t} {ginfo}")
            del snap0; snap0 = None
        if snap0 is not None:                                         # P3a: shrink this task's update by STEP_S
            s_ = float(STEP_T1) if t == 0 else STEP_S                 # H2: task 1 shrunk by STEP_T1
            with torch.no_grad():
                for m, (A0, B0) in zip(loras, snap0):
                    m.A.copy_(A0 + s_ * (m.A - A0)); m.B.copy_(B0 + s_ * (m.B - B0))
            del snap0
        if t == 0:
            task1 = {"steps_used": info["steps_used"], "steps_budget": info["steps_budget"], "gap_log": info["gap_log"]}
        keeps.append(round(keep, 4))
        if TXT_POE:
            ZaTr, Ua = extract_zh(ds_tr, idx_t)                       # features (+ adapted CLIP embedding), NEW backbone
        else:
            Ua = extract(ds_tr, idx_t)                                # features under the NEW backbone
        sub = idx_t[torch.randperm(len(idx_t), generator=torch.Generator().manual_seed(t))[:S_IMGS_PER_TASK].to(DEV)]
        collect_cov(sub)
        if t > 0 and gates and gates[-1]["t"] == t + 1 and gates[-1]["s"] == 0.0:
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
            if TXT_POE:
                for src, (ztr, zte) in {"fz": (Ztr0[idx_t], Zte0[idx_te]), "ad": (ZaTr, ZaTe)}.items():
                    a_, b_ = loo_poe_select(st, sol, sol["W"], Ua, ytr_all[idx_t], ztr, TXT, seen, wts=wt)
                    f = torch.log_softmax(b_ * S_head, 1) + a_ * torch.log_softmax(100 * zte @ TXT[seen].T, 1)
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

    row = {"exp": "P2c", "tasks": ntask, "M": M_RP, "n_per": N_PER, "bank_mm": BANK_MM, "head_rb": HEAD_RB, "step_t1": STEP_T1, "loco_beta": LOCO_BETA, "step_s": STEP_S, "gate_tau": GATE_TAU, "gates": gates, "task1": task1, "keep_ratio": keeps, "comp_log": comp_log}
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


def run_s1(inc, order_t, ttr, tte, ntask, bounds):
    """S1.1 text expert (1 template vs 80), S1.2 fusion form + weights by LOO NLL, S1.4 lambda by current-task LOO,
    S1.3 Gaussian-head study at the final stage. Frozen backbone; test images are used only to MEASURE.
    Entries named *_oracle (best grid point on test) and the whole Gaussian study are diagnostics, not methods."""
    from collections import defaultdict
    Ztr, Utr = extract_zh(ds_tr, torch.arange(len(ds_tr))); Zte, Ute = extract_zh(ds_te, torch.arange(len(ds_te)))
    TX = {"t1": TXT, "t80": txt_ens(classnames, TEMPLATES80)}
    dU, lams = Utr.shape[1], lam_grid()
    st = RPStats(dU, M_RP, seed=0, n_cls=N_CLS)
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
