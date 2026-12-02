"""Eighteenth protocol driver (SUPPLEMENT_PROTOCOL_18.md). Run from code/: python cie_supplement18.py"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pharma"))
OUT = Path("results/supp18")
GRID = {"none": [None], "global_kf": [0.5, 1.0, 2.0, 5.0, 10.0],
        "ewma": [(0.005, 0.02), (0.01, 0.05), (0.02, 0.1), (0.05, 0.2), (0.1, 0.4)],
        "ridge": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0], "ridge_var": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        "rls": [(f, p) for f in (0.98, 0.99, 0.995, 0.999, 1.0) for p in (0.1, 1.0, 10.0)],
        "rls_var": [(f, p) for f in (0.98, 0.99, 0.995, 0.999, 1.0) for p in (0.1, 1.0, 10.0)],
        "filter": [(s, q) for s in (0.5, 0.71, 1.0, 1.41, 2.0) for q in (0.5, 1.0, 2.0)]}
EXTRA = ("gbm_ent", "filter_api", "filter_exc")
CELLS = [(c, h) for c in ("imp", "dis") for h in ("S", "W")]
_C = {}


def data(char, chan):
    import pharma_release as P
    if "D" not in _C:
        _C["D"] = P.load()
    if (char, chan) not in _C:
        _C[(char, chan)] = P.ro_channel(_C["D"], char, chan)
    return _C["D"], *_C[(char, chan)]


def tune_task(char, chan, method, par):
    import pharma_release as P
    D, mu0, sd0 = data(char, chan); R = P.replay(D, mu0, sd0, char, chan, method, par, k=3.0, rho=1.0, seed=0)
    return dict(part="tune", char=char, chan=chan, method=method, par=par, lpd=float(np.nanmean(R["lpd"][P.N0:P.TUNE_END])))


def eval_task(char, chan, method, par, k, rho, seed):
    import pharma_release as P
    D, mu0, sd0 = data(char, chan); R = P.replay(D, mu0, sd0, char, chan, method, par, k=k, rho=rho, seed=seed)
    return dict(part="eval", char=char, chan=chan, method=method, par=par, k=k, rho=rho, seed=seed, m=P.metrics(R, P.TUNE_END, D["N"]))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, default=float)); return name, "%.0f s" % r["wall_s"]


def run(T, w=10):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True); done = 0
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result(); done += 1
                if done % 200 == 0:
                    print("done", done, flush=True)
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


def tuned():
    best = {}
    for c, h in CELLS:
        for m in GRID:
            rs = [json.loads(p.read_text()) for p in OUT.glob("tune_%s_%s_%s_*.json" % (c, h, m))]
            rs = [r for r in rs if r["method"] == m]
            best["%s_%s_%s" % (c, h, m)] = max(rs, key=lambda r: r["lpd"])["par"]
    return best


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run([("tune_%s_%s_%s_%d" % (c, h, m, j), tune_task, (c, h, m, p)) for c, h in CELLS for m in GRID for j, p in enumerate(GRID[m])])
    b = tuned(); (OUT / "tuned.json").write_text(json.dumps(b, indent=1)); print("tuned", b, flush=True)
    T = []
    for c, h in CELLS:
        for m in list(GRID) + list(EXTRA):
            par = b["%s_%s_%s" % (c, h, "filter" if m.startswith("filter") else m)] if m != "gbm_ent" else None
            for k in (3.0, 4.0):
                T.append(("eval_%s_%s_%s_k%g_rho1_s0" % (c, h, m, k), eval_task, (c, h, m, par, k, 1.0, 0)))
                for rho in (0.2, 0.5):
                    T += [("eval_%s_%s_%s_k%g_rho%g_s%d" % (c, h, m, k, rho, s), eval_task, (c, h, m, par, k, rho, s)) for s in range(1, 21)]
    run(T)
    print("all done", flush=True)
