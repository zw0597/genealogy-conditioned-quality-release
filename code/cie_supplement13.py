"""Thirteenth protocol driver (SUPPLEMENT_PROTOCOL_13.md). Run from code/: python cie_supplement13.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp13")
SCALES = (0.5, 0.71, 1.0, 1.41, 2.0)
SEG = 1000


def early_lpd(O, L, lo=300, hi=SEG):
    Y = L["Yplant"]; sel = O["meas"].copy(); sel[:lo] = False; sel[hi:] = False; sel &= O["chan"] == 0
    z = (Y[sel] - O["mu_ro"][sel]) / O["sd_ro"][sel]
    return float(np.mean(np.sum(-0.5 * z ** 2 - np.log(O["sd_ro"][sel]) - 0.5 * np.log(2 * np.pi), 1)))


def task(seed, plant, arm):
    import cie_supplement6 as S6, cie_supplement8 as S8, misspec
    S6.costs(); L = S6.dev_line() if plant == "M0" else misspec.misspecified_line(S6.dev_line(), plant, seed)
    if arm == "rls_var":
        O = S6.run(L, 200, seed, corr_var=True, **S8.opt_of("rls", S8.tuned()["rls"]))
    else:
        O = S6.run(L, 200, seed, context=True, decompose=True, prior_scale=float(arm))
    m = S6.stats(O, L); seg = __import__("cie_supplement4").summarise(O, L, 300, SEG)["seg"]
    return dict(part="P13", seed=seed, plant=plant, arm=arm, lpd_early=early_lpd(O, L), seg=seg, m=m)


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, indent=1, default=float, allow_nan=True)); return name, "%.0f s" % r["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [("M0", s) for s in range(101, 121)] + [(pl, s) for pl in ("Mall", "M4") for s in range(121, 129)]
    T = [("P13_%s_%s_s%d" % (pl, a, s), task, (s, pl, a)) for pl, s in cells for a in [str(x) for x in SCALES] + ["rls_var"]]
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                print(*f.result(), flush=True)
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
