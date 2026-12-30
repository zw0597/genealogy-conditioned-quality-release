"""Protocol 27 driver (SUPPLEMENT_PROTOCOL_27.md). Run from code/: python cie_supplement27.py [S C U T]"""
import json, os, sys, time, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("cmp", "pharma"):
    sys.path.insert(0, os.path.join(HERE, sub))
OUT = Path("results/supp27")
G_CP = {"ctx_rw": [(p0, q) for p0 in (0.5, 1.0, 2.0) for q in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)],
        "rls_cw": [(g, e, p0) for g in (0.99, 0.995, 0.998, 0.999) for e in (0.999, 0.9995, 1.0) for p0 in (0.1, 1.0, 10.0)]}
G_SP = {"ctx_rw": [(p0, q) for p0 in (1.0, 10.0, 100.0) for q in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)],
        "rls_cw": [(g, e, p0) for g in (0.99, 0.995, 0.998, 0.999) for e in (0.999, 0.9995, 1.0) for p0 in (1.0, 10.0, 100.0)]}
CELLS = [(c, h) for c in ("imp", "dis") for h in ("S", "W")]


def _kw(kind, par):
    return dict(p0=par[0], q=par[1]) if kind == "ctx_rw" else dict(phi_g=par[0], phi_e=par[1], p0=par[2])


# ----------------------------------------------------------------------------- spinning line
def sp_tune(kind, par, seed):
    import ctx_baselines as X; X.install()
    import cie_supplement6 as S6
    S6.costs(); L = S6.dev_line()
    O = S6.run(L, 200, seed, corr_var=True, corr=kind, corr_kw=_kw(kind, par))
    return dict(part="ST", kind=kind, par=par, seed=seed, m=S6.stats(O, L))


def sp_eval(kind, par, plant, seed):
    import ctx_baselines as X; X.install()
    import cie_supplement6 as S6, misspec
    S6.costs(); L = S6.dev_line() if plant == "M0" else misspec.misspecified_line(S6.dev_line(), plant, seed)
    O = S6.run(L, 200, seed, corr_var=True, corr=kind, corr_kw=_kw(kind, par))
    return dict(part="SU", kind=kind, par=par, plant=plant, seed=seed, m=S6.stats(O, L))


# ----------------------------------------------------------------------------- CMP and tablets
def cmp_task(usage, kind, par, k, rho, seed):
    import ctx_baselines as X; X.install()
    import cmp_release as C
    D = C.load()
    if usage:
        import cmp_followup as F
        mu0, sd0 = F.ro_usage(D)
    else:
        mu0, sd0 = C.ro_channel(D)
    R = C.replay(D, mu0, sd0, kind, par, k=k, rho=rho, seed=seed)
    if rho == 1.0 and seed == 0:
        return dict(part="tune", usage=usage, kind=kind, par=par, lpd=float(np.nanmean(R["lpd"][C.N0:C.TUNE_END])))
    m = C.metrics(R, C.TUNE_END, D["N"]); m.pop("cost_i", None)
    return dict(part="eval", usage=usage, kind=kind, par=par, k=k, rho=rho, seed=seed, m=m)


def tab_task(char, chan, kind, par, k, rho, seed):
    import ctx_baselines as X; X.install()
    import pharma_release as P
    D = P.load(); mu0, sd0 = P.ro_channel(D, char, chan)
    R = P.replay(D, mu0, sd0, char, chan, kind, par, k=k, rho=rho, seed=seed)
    if rho == 1.0 and seed == 0:
        return dict(part="tune", char=char, chan=chan, kind=kind, par=par, lpd=float(np.nanmean(R["lpd"][P.N0:P.TUNE_END])))
    m = P.metrics(R, P.TUNE_END, D["N"]); m.pop("cost_i", None)
    return dict(part="eval", char=char, chan=chan, kind=kind, par=par, k=k, rho=rho, seed=seed, m=m)


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, default=float)); return name


def run(T, w=10):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True); done = 0
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result(); done += 1
                if done % 50 == 0:
                    print("done", done, flush=True)
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


def load(prefix):
    return [json.loads(p.read_text()) for p in OUT.glob(prefix + "*.json")]


def best_lpd(rows):
    return max(rows, key=lambda r: r["lpd"])["par"]


def tuned_spin():
    out = {}
    for kind in G_SP:
        acc = {}
        for r in load("ST_%s_" % kind):
            acc.setdefault(json.dumps(r["par"]), []).append(r["m"]["lpd"])
        cand = {k: np.mean(v) for k, v in acc.items() if len(v) == 4}
        out[kind] = json.loads(max(cand, key=cand.get))
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); parts = sys.argv[1:] or ["C", "U", "T", "S"]
    tuned = {}
    if "C" in parts or "U" in parts:
        for usage, tag in ((False, "C"), (True, "U")):
            if tag not in parts:
                continue
            run([("%s_tune_%s_%d" % (tag, kd, j), cmp_task, (usage, kd, p, 3.0, 1.0, 0)) for kd in G_CP for j, p in enumerate(G_CP[kd])])
            b = {kd: best_lpd([r for r in load("%s_tune_%s_" % (tag, kd))]) for kd in G_CP}; tuned[tag] = b; print(tag, "tuned", b, flush=True)
            ks = (3.0, 4.0) if tag == "C" else (3.0,)
            run([("%s_eval_%s_k%g_s%d" % (tag, kd, k, s), cmp_task, (usage, kd, b[kd], k, 0.2, s)) for kd in G_CP for k in ks for s in range(1, 21)])
    if "T" in parts:
        run([("T_tune_%s_%s_%s_%d" % (c, h, kd, j), tab_task, (c, h, kd, p, 3.0, 1.0, 0)) for c, h in CELLS for kd in G_CP for j, p in enumerate(G_CP[kd])])
        b = {"%s_%s_%s" % (c, h, kd): best_lpd(load("T_tune_%s_%s_%s_" % (c, h, kd))) for c, h in CELLS for kd in G_CP}; tuned["T"] = b; print("T tuned", b, flush=True)
        run([("T_eval_%s_%s_%s_k%g_rho%g_s%d" % (c, h, kd, k, rho, s), tab_task, (c, h, kd, b["%s_%s_%s" % (c, h, kd)], k, rho, s))
             for c, h in CELLS for kd in G_CP for k in (3.0, 4.0) for rho in (0.2, 0.5) for s in range(1, 21)])
    if "S" in parts:
        run([("ST_%s_%d_s%d" % (kd, j, s), sp_tune, (kd, p, s)) for kd in G_SP for j, p in enumerate(G_SP[kd]) for s in range(11, 15)])
        b = tuned_spin(); tuned["S"] = b; print("S tuned", b, flush=True)
        T = [("SU_M0_%s_s%d" % (kd, s), sp_eval, (kd, b[kd], "M0", s)) for kd in G_SP for s in range(101, 121)]
        T += [("SU_%s_%s_s%d" % (pl, kd, s), sp_eval, (kd, b[kd], pl, s)) for pl in ("Mall", "M4") for kd in G_SP for s in range(121, 129)]
        run(T)
    old = json.loads((OUT / "tuned.json").read_text()) if (OUT / "tuned.json").is_file() else {}
    old.update(tuned); (OUT / "tuned.json").write_text(json.dumps(old, indent=1)); print("all done", flush=True)
