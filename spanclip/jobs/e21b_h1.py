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
