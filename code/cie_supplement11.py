"""Eleventh protocol driver (SUPPLEMENT_PROTOCOL_11.md). Run from code/: python cie_supplement11.py"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp11")


def par():
    import cie_supplement8 as S8
    return S8.tuned()


def task_U(seed, plant, kind):
    import cie_supplement6 as S6, cie_supplement8 as S8, misspec
    S6.costs(); L = S6.dev_line() if plant == "M0" else misspec.misspecified_line(S6.dev_line(), plant, seed)
    p = par()[kind]
    O = S6.run(L, 200, seed, corr_var=True, **S8.opt_of(kind, p))
    return dict(part="U11", seed=seed, plant=plant, variant=kind + "_var", par=p, m=S6.stats(O, L))


def task_X(regime, seed):
    import cie_transfer as CT, cie_supplement6 as S6, cie_supplement8 as S8, twin_ops as twin
    S6.costs(); b = par()
    line = CT.make_line(regime, seed); mdl, _ = CT.base_model(); mdl.m.rng = np.random.default_rng(1729)
    pred = mdl.predict(line["Xrec"]); rows = []
    common = dict(CT.REGIMES[regime][1], seed=1000 + seed, observable_events=True, refresh=False, refresh_audit=True,
                  shadow=True, risk_voi=True, n_commission=CT.START, adm="value", policy="ro_only", corr_var=True)
    q = CT.QUOTAS[0]
    o = twin.run_gate(line, mdl, pred, dict(common, **S8.opt_of("rls", b["rls"]), budget=q, fixed_quota_rate=q))
    m = o["metrics"]
    rows.append(dict(regime=regime, seed=seed, quota=q, arm="rls_var_ro", **{z: m[z] for z in ("cost", "FA", "FR", "hold", "acc", "n")}))
    return dict(part="X11", regime=regime, seed=seed, rows=rows)


def task_V(seed, nt, c_fa):
    import cie_supplement6 as S6
    return dict(S6.task_V(seed, nt, c_fa, "bayes"), part="V11")


def tasks():
    T = [("U11_M0_%s_s%d" % (k, s), task_U, (s, "M0", k)) for k in ("ridge_slope", "rls") for s in range(101, 121)]
    T += [("U11_%s_%s_s%d" % (pl, k, s), task_U, (s, pl, k)) for pl in ("Mall", "M4") for k in ("ridge_slope", "rls") for s in range(121, 129)]
    T += [("V11_n%d_fa%d_s%d" % (nt, fa, s), task_V, (s, nt, fa)) for nt in (40, 200) for fa in (500, 1500) for s in range(131, 139)]
    regimes = ("nominal", "short_runs", "variable_material")
    T += [("X11_%s_%d" % (r, s), task_X, (r, s)) for j, r in enumerate(regimes) for s in range(301 + 4 * j, 305 + 4 * j)]
    return T


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, indent=1, default=float, allow_nan=True)); return name, "%.0f s" % r["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks() if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                import traceback
                print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
