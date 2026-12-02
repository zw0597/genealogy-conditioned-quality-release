"""Eighth pre-specified protocol (SUPPLEMENT_PROTOCOL_8.md). Run from code/:
python cie_supplement8.py [T8|U8|X8 ...] [--workers N]   (resumable; U8 and X8 need T8)"""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import twin_ops as twin
import misspec
import cie_supplement6 as S6

OUT = Path("results/supp8")
RIDGE_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
RLS_GRID = tuple((phi, p0) for phi in (0.99, 0.995, 0.998, 0.999, 1.0) for p0 in (1.0, 10.0, 100.0))


def opt_of(kind, par):
    return dict(corr=kind, corr_kw=dict(lam=par) if kind == "ridge_slope" else dict(phi=par[0], p0=par[1]))


def tuned():
    acc = defaultdict(list)
    for p in OUT.glob("T8_*.json"):
        r = json.loads(p.read_text()); acc[(r["kind"], json.dumps(r["par"]))].append(r["m"]["lpd"])
    best = {}
    for kind in ("ridge_slope", "rls"):
        cand = {k: np.mean(v) for (kk, k), v in acc.items() if kk == kind and len(v) == 4}
        best[kind] = json.loads(max(cand, key=cand.get))
    return best


def task_T8(seed, kind, par):
    S6.costs(); L = S6.dev_line()
    return dict(part="T8", seed=seed, kind=kind, par=par, m=S6.stats(S6.run(L, 200, seed, **opt_of(kind, par)), L))


def task_U8(seed, plant, kind):
    S6.costs(); L = S6.dev_line() if plant == "M0" else misspec.misspecified_line(S6.dev_line(), plant, seed)
    par = tuned()[kind]
    return dict(part="U8", seed=seed, plant=plant, variant=kind, par=par, m=S6.stats(S6.run(L, 200, seed, **opt_of(kind, par)), L))


def task_X8(regime, seed):
    import cie_transfer as CT
    S6.costs(); b = tuned()
    line = CT.make_line(regime, seed); mdl, _ = CT.base_model(); mdl.m.rng = np.random.default_rng(1729)
    pred = mdl.predict(line["Xrec"]); rows = []
    common = dict(CT.REGIMES[regime][1], seed=1000 + seed, observable_events=True, refresh=False, refresh_audit=True,
                  shadow=True, risk_voi=True, n_commission=CT.START, adm="value", policy="ro_only")
    for q in CT.QUOTAS:
        for kind in ("ridge_slope", "rls"):
            o = twin.run_gate(line, mdl, pred, dict(common, **opt_of(kind, b[kind]), budget=q, fixed_quota_rate=q))
            m = o["metrics"]
            rows.append(dict(regime=regime, seed=seed, quota=q, arm=kind + "_ro", calls=int(o["esc"][CT.START:].sum()),
                             **{z: m[z] for z in ("cost", "FA", "FR", "hold", "acc", "n")}))
    return dict(part="X8", regime=regime, seed=seed, rows=rows)


def tasks(parts):
    T = []
    if "T8" in parts:
        T += [("T8_ridge_slope_%g_s%02d" % (p, s), task_T8, (s, "ridge_slope", p)) for p in RIDGE_GRID for s in range(11, 15)]
        T += [("T8_rls_%g_%g_s%02d" % (p[0], p[1], s), task_T8, (s, "rls", p)) for p in RLS_GRID for s in range(11, 15)]
    if "U8" in parts:
        T += [("U8_M0_%s_s%d" % (k, s), task_U8, (s, "M0", k)) for k in ("ridge_slope", "rls") for s in range(101, 121)]
        T += [("U8_%s_%s_s%d" % (pl, k, s), task_U8, (s, pl, k)) for pl in ("Mall", "M4")
              for k in ("ridge_slope", "rls") for s in range(121, 129)]
    if "X8" in parts:
        regimes = ("nominal", "short_runs", "variable_material")
        T += [("X8_%s_%d" % (r, s), task_X8, (r, s)) for j, r in enumerate(regimes) for s in range(301 + 4 * j, 305 + 4 * j)]
    return T


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic(); res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=True, default=float))
    return name, "%.0f s" % res["wall_s"]


def run_parts(parts, workers):
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), parts, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                import traceback
                print(time.strftime("%H:%M:%S"), "FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]; workers = 12
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    OUT.mkdir(parents=True, exist_ok=True)
    parts = argv or ["T8", "U8", "X8"]
    if "T8" in parts:
        run_parts(["T8"], workers)
        print("tuned:", tuned(), flush=True)
    rest = [p for p in parts if p != "T8"]
    if rest:
        run_parts(rest, workers)
    print("all done", flush=True)
