# ===================== H1b: is tau_G covariance-model bias (rank) rather than Monte-Carlo noise? =============
# e21b showed moment matching / Rao-Blackwell / n=4000 do NOT reduce tau_G (~1.3 pt) with rank-64 banks.
# Here: vary the covariance rank r of the per-class Gaussian (r = d -> full Sigma_c), weight 500/n.
import json, os, time
OUT = os.environ.get("SPAN_OUT", ".")
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
Fm = torch.load(os.environ["FEAT"])
U = {sp: torch.cat([torch.nn.functional.normalize(Fm[sp][l].float(), dim=-1) for l in (8, 9, 10, 11, 12)], 1).to(DEV)
     for sp in ("train", "test")}
ytr, yte = Fm["train"]["y"].to(DEV), Fm["test"]["y"].to(DEV)
d, M = U["train"].shape[1], 10000
res = f"{OUT}/e21c.jsonl"; open(res, "w").close()
for r, n, mm in ((64, 2000, False), (128, 2000, True), (256, 2000, True), (512, 2000, True), (d, 2000, False), (d, 4000, False)):
    bank = gauss_bank(U["train"], ytr, torch.arange(100), n_per=n, rank=r, seed=0, mm=mm)
    st = RPStats(d, M, seed=0); add_bank(st, bank, 500 / n, rb=False)
    sol = gcv_solve(st.G, st.C, st.N, lam_grid())
    acc = (st.scores(U["test"], sol["W"]).argmax(1) == yte).float().mean().item() * 100
    row = {"rank": r, "n_per": n, "mm": mm, "last": round(acc, 2), "lam": sol["lam"], "min": round((time.time() - t0) / 60, 1)}
    open(res, "a").write(json.dumps(row) + "\n"); log(json.dumps(row))
    del bank, st, sol; torch.cuda.empty_cache()
log("DONE")
