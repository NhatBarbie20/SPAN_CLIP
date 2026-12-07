
# ===================== P1 job: analytic-head experiments on frozen P0 features (PLAN v0.3, section 4.2) =====
# PART "A1": E1.1 (GCV vs oracle) with M=10k on the repo order + E1.3 (late fusion with zero-shot, error overlap)
# PART "A2": E1.1 with M=5k on 3 orders, E1.2 (text prior), E1.5 (convergence in M)
import glob, json, os, time
PART = "A1"
OUT = os.environ.get("OUT", "/kaggle/working")
MS = float(os.environ.get("MSCALE", "1"))  # local smoke test only
Mm = lambda m: max(64, int(m * MS))
t0 = time.time()
fp = glob.glob(os.environ.get("FEAT_GLOB", "/kaggle/input/**/features_openai_vitb16_cifar100.pt"), recursive=True)
print("features:", fp, flush=True)
F = torch.load(fp[0])
Htr, Hte = F["train"]["h"].to(DEV), F["test"]["h"].to(DEV)
Ztr = torch.nn.functional.normalize(F["train"]["z"], dim=-1).to(DEV)
Zte = torch.nn.functional.normalize(F["test"]["z"], dim=-1).to(DEV)
ytr, yte, T = F["train"]["y"].to(DEV), F["test"]["y"].to(DEV), F["text"].to(DEV)
res_path = f"{OUT}/p1_{PART}.jsonl"
open(res_path, "w").close()


def save(row):
    row["elapsed_min"] = round((time.time() - t0) / 60, 1)
    with open(res_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    short = {k: v for k, v in row.items() if k not in ("acc_per_step", "picks")}
    print(json.dumps(short), flush=True)


def guarded(fn, **meta):
    try:
        fn()
    except Exception as e:
        print(f"FAILED {meta}: {e!r}", flush=True)
        torch.cuda.empty_cache()


if PART == "A1":
    # E1.1 + E1.3: M=10k, repo order, 3 splits. Avg/Last with GCV, oracle (diagnostic), and PoE sweep.
    for inc in (10, 5, 2):
        def job(inc=inc):
            r, (S, yidx) = run_incremental(Htr, ytr, Hte, yte, ORDERS["repo"], inc, M=Mm(10000), oracle=True,
                                           poe=[0, 0.1, 0.25, 0.5, 1.0], Zte=Zte, T=T)
            save({"exp": "E1.1+E1.3", "order": "repo", "tasks": 100 // inc, "M": Mm(10000), "lam_rule": "gcv", **r})
            if inc == 10:   # error overlap at the final task (all 100 classes), E1.3 precondition
                seen = torch.tensor(ORDERS["repo"], device=DEV)
                zs = (100 * Zte @ T[seen].T).argmax(1)
                head_ok, zs_ok = S.argmax(1) == yidx, zs == yidx
                save({"exp": "E1.3-overlap", "head_acc": head_ok.float().mean().item() * 100,
                      "zs_acc": zs_ok.float().mean().item() * 100,
                      "zs_right_when_head_wrong": zs_ok[~head_ok].float().mean().item() * 100,
                      "both_wrong": (~head_ok & ~zs_ok).float().mean().item() * 100})
        guarded(job, inc=inc)

if PART == "A2":
    # E1.5 first (cheap, order-invariant: only the final full-data solve matters for Last)
    for M in (5000, 10000, 15000, 20000):
        def job(M=M):
            st = RPStats(Htr.shape[1], Mm(M), seed=0)
            st.add(Htr, ytr)
            lams = lam_grid()
            sol = gcv_solve(st.G, st.C, st.N, lams)
            P = st.phi(Hte)
            oa = oracle_accs(sol, P, yte, lams)
            last = (st.scores(Hte, sol["W"]).argmax(1) == yte).float().mean().item() * 100
            save({"exp": "E1.5", "M": M, "last_gcv": round(last, 2), "lam_gcv": sol["lam"],
                  "last_oracle": round(float(oa.max()), 2), "lam_oracle": float(lams[int(oa.argmax())])})
            del st, sol, P; torch.cuda.empty_cache()
        guarded(job, M=M)
    # E1.1 with M=5k on all orders (Prop C1.2 check: Last must be identical everywhere)
    for oname in ("repo", "seed1993", "seed0"):
        for inc in (10, 5, 2):
            def job(oname=oname, inc=inc):
                r, _ = run_incremental(Htr, ytr, Hte, yte, ORDERS[oname], inc, M=Mm(5000), oracle=True)
                save({"exp": "E1.1", "order": oname, "tasks": 100 // inc, "M": Mm(5000), "lam_rule": "gcv", **r})
            guarded(job, oname=oname, inc=inc)
    # E1.2: text prior (generalized ridge), M=5k, repo order, 10 and 50 tasks
    for prior in ("noshift", "shift"):
        for inc in (10, 2):
            def job(prior=prior, inc=inc):
                r, _ = run_incremental(Htr, ytr, Hte, yte, ORDERS["repo"], inc, M=Mm(5000), Ztr=Ztr, Zte=Zte, T=T,
                                       prior=prior, rs=(0.1, 1.0, 10.0), ss=(0.0, 1.0, 2.0, 4.0, 8.0))
                save({"exp": "E1.2", "prior": prior, "order": "repo", "tasks": 100 // inc, "M": 5000, **r})
            guarded(job, prior=prior, inc=inc)

print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)
