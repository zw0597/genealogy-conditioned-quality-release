"""Protocol 25 driver (SUPPLEMENT_PROTOCOL_25.md). Run from code/: python cie_supplement25.py
Parts D (delay x drift, delayed-update approximation), A (audit frequency), H (heavy tails, abrupt shifts)."""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp25")
SEEDS = tuple(range(161, 169))
S_TOOL = np.array([0.0045, 0.00046, 0.111])
DRIFTS = {"none": None, "slow": (0.999, 0.5), "fast": (0.99, 0.5), "fast_strong": (0.99, 1.0)}
DELAYS = (10, 40, 100, 200)
AUDITS = (0.0, 0.001, 0.005, 0.02)


def drift_line(L, kind, seed):
    if DRIFTS[kind] is None:
        return L
    phi, amp = DRIFTS[kind]
    rng = np.random.default_rng([seed, 2525, 1])
    N = len(L["i"]); e = rng.normal(0.0, 1.0, (N, 3)); z = np.zeros((N, 3))
    for j in range(1, N):
        z[j] = phi * z[j - 1] + e[j]
    z = (z - z.mean(0)) / z.std(0)
    Lm = dict(L); Lm["Yplant"] = L["Yplant"] + amp * S_TOOL * z
    return Lm


def robust_line(L, kind, seed):
    rng = np.random.default_rng([seed, 2525, 2])
    N = len(L["i"]); P = np.zeros((N, 3))
    if kind == "heavy":
        t = rng.standard_t(3, (N, 3)); P = 0.5 * S_TOOL * t / np.sqrt(3.0)     # Var(t_3) = 3
    elif kind == "steps":
        at = np.sort(rng.integers(0, N, 6)); lvl = np.zeros(3)
        for j0, j1 in zip(at, list(at[1:]) + [N]):
            lvl = rng.normal(0.0, 1.5 * S_TOOL); P[j0:j1] = lvl
    Lm = dict(L); Lm["Yplant"] = L["Yplant"] + P
    return Lm


def _m(S6, O, L):
    m = S6.stats(O, L)
    return {k: m[k] for k in ("cost", "FA", "FR", "hold", "acc", "esc", "miscov", "escape_ppm", "n")}


def task_D(seed, drift, delay, arm):
    import cie_supplement6 as S6
    S6.costs(); L = drift_line(S6.dev_line(), drift, seed)
    O = S6.run(L, 200, seed, context=True, decompose=True, delay=delay, lag_update=(arm == "lag"))
    return dict(part="D", seed=seed, drift=drift, delay=delay, arm=arm, m=_m(S6, O, L), fallback=O["kf_fallback"])


def task_A(seed, audit):
    import cie_supplement6 as S6
    S6.costs(); L = S6.dev_line()
    O = S6.run(L, 200, seed, context=True, decompose=True, audit=audit)
    n0 = 300; true = L["Yhf"] - O["ro_mu_final"]
    roll = np.array([np.convolve(true[:, k], np.ones(600) / 600, mode="same") for k in range(3)]).T
    err = np.abs(O["eps_hat"][n0:] - roll[n0:]) / S_TOOL
    return dict(part="A", seed=seed, audit=audit, m=_m(S6, O, L), eps_mae_rel=err.mean(0).tolist(),
                n_audit=int(O["audit"][n0:].sum()))


def task_H(seed, kind, arm):
    import cie_supplement6 as S6, cie_supplement8 as S8
    S6.costs(); L = robust_line(S6.dev_line(), kind, seed)
    if arm == "rls_var":
        O = S6.run(L, 200, seed, corr_var=True, **S8.opt_of("rls", S8.tuned()["rls"]))
    elif arm == "static_aci":
        O = S6.run(L, 200, seed, kf=False, aci=True, tau=False)
    else:
        O = S6.run(L, 200, seed, context=True, decompose=True)
    return dict(part="H", seed=seed, kind=kind, arm=arm, m=_m(S6, O, L))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, indent=1, default=float, allow_nan=True)); return name, "%.0f s" % r["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    T = [("D_%s_D%d_%s_s%d" % (dr, d, a, s), task_D, (s, dr, d, a))
         for dr in DRIFTS for d in DELAYS for a in ("approx", "lag") for s in SEEDS]
    T += [("A_%g_s%d" % (a, s), task_A, (s, a)) for a in AUDITS for s in SEEDS]
    T += [("H_%s_%s_s%d" % (k, a, s), task_H, (s, k, a)) for k in ("heavy", "steps")
          for a in ("final", "rls_var", "static_aci") for s in SEEDS]
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                print(*f.result(), flush=True)
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
