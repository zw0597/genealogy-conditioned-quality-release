"""Fourteenth protocol driver (SUPPLEMENT_PROTOCOL_14.md). Run from code/: python cie_supplement14.py"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp"))
OUT = Path("results/supp14")
GRID = {"none": [None], "global_kf": [0.5, 1.0, 2.0, 5.0, 10.0],
        "ewma": [(0.005, 0.02), (0.01, 0.05), (0.02, 0.1), (0.05, 0.2), (0.1, 0.4)],
        "ridge": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0], "ridge_var": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        "rls": [(f, p) for f in (0.98, 0.99, 0.995, 0.999, 1.0) for p in (0.1, 1.0, 10.0)],
        "rls_var": [(f, p) for f in (0.98, 0.99, 0.995, 0.999, 1.0) for p in (0.1, 1.0, 10.0)],
        "filter": [(s, q) for s in (0.5, 0.71, 1.0, 1.41, 2.0) for q in (0.5, 1.0, 2.0)]}
_C = {}


def data():
    if "D" not in _C:
        import cmp_release as C
        D = C.load(); mu0, sd0 = C.ro_channel(D); _C["D"] = (D, mu0, sd0)
    return _C["D"]


def tune_task(method, par):
    import cmp_release as C
    D, mu0, sd0 = data(); R = C.replay(D, mu0, sd0, method, par, k=3.0, rho=1.0, seed=0)
    seg = slice(C.N0, C.TUNE_END); l = R["lpd"][seg]
    return dict(part="tune", method=method, par=par, lpd=float(np.nanmean(l)))


def eval_task(method, par, k, rho, seed):
    import cmp_release as C
    D, mu0, sd0 = data(); R = C.replay(D, mu0, sd0, method, par, k=k, rho=rho, seed=seed)
    return dict(part="eval", method=method, par=par, k=k, rho=rho, seed=seed, m=C.metrics(R, C.TUNE_END, D["N"]))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, default=float)); return name, "%.0f s" % r["wall_s"]


def run(T, w=10):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


def tuned():
    best = {}
    for m in GRID:
        rs = [json.loads(p.read_text()) for p in OUT.glob("tune_%s_*.json" % m)]
        rs = [r for r in rs if r["method"] == m]
        best[m] = max(rs, key=lambda r: r["lpd"])["par"]
    return best


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run([("tune_%s_%d" % (m, j), tune_task, (m, p)) for m in GRID for j, p in enumerate(GRID[m])])
    b = tuned(); (OUT / "tuned.json").write_text(json.dumps(b)); print("tuned", b, flush=True)
    T = []
    for m in GRID:
        for k in (3.0, 4.0):
            T.append(("eval_%s_k%g_rho1_s0" % (m, k), eval_task, (m, b[m], k, 1.0, 0)))
            T += [("eval_%s_k%g_rho0.2_s%d" % (m, k, s), eval_task, (m, b[m], k, 0.2, s)) for s in range(1, 21)]
    run(T)
    print("all done", flush=True)
