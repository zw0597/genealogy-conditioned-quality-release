"""Sixth pre-specified protocol (SUPPLEMENT_PROTOCOL_6.md). Run from code/:
python cie_supplement6.py [T6|U|V|W|X ...] [--workers N]   (resumable; U needs T6)"""
import json
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import twin_ops as twin
import misspec

OUT = Path("results/supp6")
BASE = dict(budget=0.05, refresh=False, refresh_audit=True, shadow=True, risk_voi=True, policy="voi",
            observable_events=True, adm="value")
EWMA_GRID = ((0.005, 0.02), (0.01, 0.05), (0.02, 0.1), (0.05, 0.2), (0.1, 0.4))
RIDGE_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def costs(c_fa=50.0):
    twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF = float(c_fa), 5.0, 1.5, 0.3


def stats(O, L, n0=300):
    import cie_supplement5 as S5
    m = S5.stats(O, L, n0)
    m["forced"] = len(O.get("forced", []))
    return m


_LINE = {}


def dev_line():
    if "dev" not in _LINE:
        _LINE["dev"] = twin.load_line()
    return _LINE["dev"]


def model(nt):
    return pickle.load(open("data/ro_podgp%d.pkl" % nt, "rb"))


def run(L, nt, seed, **opt):
    mdl, pred = model(nt)
    return twin.run_gate(L, mdl, (pred[0].copy(), pred[1].copy()), dict(BASE, seed=seed, **opt))


def tuned():
    acc = defaultdict(list)
    for p in OUT.glob("T6_*.json"):
        r = json.loads(p.read_text()); acc[(r["kind"], json.dumps(r["par"]))].append(r["m"]["lpd"])
    best = {}
    for kind in ("ewma", "ridge"):
        cand = {k: np.mean(v) for (kk, k), v in acc.items() if kk == kind and len(v) == 4}
        best[kind] = json.loads(max(cand, key=cand.get))
    return best


VARIANT = {
    "static_aci": lambda b: dict(kf=False, aci=True, tau=False),
    "global_kf": lambda b: dict(context=False, decompose=False, q_scale=10.0),
    "ewma": lambda b: dict(corr="ewma", corr_kw=dict(lam_g=b["ewma"][0], lam_e=b["ewma"][1])),
    "ridge": lambda b: dict(corr="ridge", corr_kw=dict(lam=b["ridge"])),
    "contextual_kf": lambda b: dict(context=True, decompose=False),
    "final": lambda b: dict(context=True, decompose=True),
}


# ----------------------------------------------------------------------------- tasks
def task_T6(seed, kind, par):
    costs(); L = dev_line()
    opt = dict(corr="ewma", corr_kw=dict(lam_g=par[0], lam_e=par[1])) if kind == "ewma" else dict(corr="ridge", corr_kw=dict(lam=par))
    return dict(part="T6", seed=seed, kind=kind, par=par, m=stats(run(L, 200, seed, **opt), L))


def task_U(seed, plant, variant):
    costs(); L = dev_line() if plant == "M0" else misspec.misspecified_line(dev_line(), plant, seed)
    b = tuned() if variant in ("ewma", "ridge") else None
    return dict(part="U", seed=seed, plant=plant, variant=variant, par=b, m=stats(run(L, 200, seed, **VARIANT[variant](b)), L))


def task_V(seed, nt, c_fa, g):
    costs(c_fa); L = dev_line()
    opt = {"fixed": {}, "cost_alpha": dict(alpha_cost=True), "bayes": dict(gate_mode="bayes")}[g]
    try:
        m = stats(run(L, nt, seed, **opt), L)
    finally:
        costs()
    return dict(part="V", seed=seed, nt=nt, c_fa=c_fa, gate=g, m=m)


def task_W(seed, nt, cap, arm):
    costs(); L = dev_line()
    opt = dict(policy="ro_only") if arm == "ro" else {}
    if cap is not None:
        opt["hold_cap"] = cap
    if arm == "ro" and cap is None:
        opt["oracle_log"] = True
    O = run(L, nt, seed, **opt)
    return dict(part="W", seed=seed, nt=nt, cap=cap, arm=arm, m=stats(O, L), oracle=O.get("oracle", []))


_KERN = None


def task_X(regime, seed):
    import cie_transfer as CT
    costs()
    line = CT.make_line(regime, seed); mdl, _ = CT.base_model(); mdl.m.rng = np.random.default_rng(1729)
    pred = mdl.predict(line["Xrec"]); rows = []
    common = dict(CT.REGIMES[regime][1], seed=1000 + seed, observable_events=True, refresh=False, refresh_audit=True,
                  shadow=True, risk_voi=True, n_commission=CT.START, adm="value")
    arms = {"static_ro": dict(policy="ro_only", kf=False, aci=True, tau=False),
            "final_ro": dict(policy="ro_only"), "final_voi": dict(policy="voi")}
    for q in CT.QUOTAS:
        for a, opt in arms.items():
            o = twin.run_gate(line, mdl, pred, dict(common, **opt, budget=q, fixed_quota_rate=q))
            m = o["metrics"]
            rows.append(dict(regime=regime, seed=seed, quota=q, arm=a, calls=int(o["esc"][CT.START:].sum()),
                             **{z: m[z] for z in ("cost", "FA", "FR", "hold", "acc", "n")}))
    return dict(part="X", regime=regime, seed=seed, rows=rows)


def tasks(parts):
    T = []
    if "T6" in parts:
        T += [("T6_ewma_%g_%g_s%02d" % (p[0], p[1], s), task_T6, (s, "ewma", p)) for p in EWMA_GRID for s in range(11, 15)]
        T += [("T6_ridge_%g_s%02d" % (p, s), task_T6, (s, "ridge", p)) for p in RIDGE_GRID for s in range(11, 15)]
    if "U" in parts:
        T += [("U_M0_%s_s%d" % (v, s), task_U, (s, "M0", v)) for v in VARIANT for s in range(101, 121)]
        T += [("U_%s_%s_s%d" % (k, v, s), task_U, (s, k, v)) for k in ("Mall", "M4")
              for v in ("static_aci", "ewma", "ridge", "final") for s in range(121, 129)]
    if "V" in parts:
        T += [("V_n%d_fa%g_%s_s%d" % (nt, fa, g, s), task_V, (s, nt, fa, g)) for nt in (40, 200) for fa in (15, 50, 150)
              for g in ("fixed", "cost_alpha", "bayes") for s in range(131, 139)]
    if "W" in parts:
        T += [("W_n%d_cap%s_%s_s%d" % (nt, "inf" if c is None else "%g" % c, a, s), task_W, (s, nt, c, a))
              for nt in (40, 200) for c in (None, 0.2, 0.1) for a in ("ro", "voi") for s in range(141, 161)]
    if "X" in parts:
        regimes = ("nominal", "short_runs", "variable_material")
        T += [("X_%s_%d" % (r, s), task_X, (r, s)) for j, r in enumerate(regimes) for s in range(301 + 4 * j, 305 + 4 * j)]
    return T


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic(); res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=True, default=float))
    return name, "%.0f s" % res["wall_s"]


if __name__ == "__main__":
    argv = sys.argv[1:]; workers = 14
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    parts = argv or ["T6", "V", "W", "X"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "FAILED", repr(e), flush=True)
    print("all done", flush=True)
