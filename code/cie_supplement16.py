"""Sixteenth protocol driver (SUPPLEMENT_PROTOCOL_16.md). Run from code/: python cie_supplement16.py"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp"))
OUT = Path("results/supp16"); CMP_GRID = ((0.5, 1.0, 2.0), (1.0, 0.99, 0.95))


def spin(a):
    seed, plant = a
    import cie_supplement6 as S6, misspec
    S6.costs(); L = S6.dev_line() if plant == "M0" else misspec.misspecified_line(S6.dev_line(), plant, seed)
    m = S6.stats(S6.run(L, 200, seed, context=True, decompose=True, kf_bank=True), L)
    return dict(seed=seed, plant=plant, m=m)


def cmp(a):
    vm, k, rho, seed = a
    import cmp_release as C, cmp_followup as F
    D = C.load(); mu0, sd0 = C.ro_channel(D) if vm == "process" else F.ro_usage(D)
    R = C.replay(D, mu0, sd0, "adgf", CMP_GRID, k=k, rho=rho, seed=seed)
    return dict(vm=vm, k=k, rho=rho, seed=seed, m={x: v for x, v in C.metrics(R, C.TUNE_END, D["N"]).items()})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(12) as p:
        T = [("process", k, 0.2, s) for k in (3.0, 4.0) for s in range(1, 21)] + [("process", k, 1.0, 0) for k in (3.0, 4.0)] + [("usage", 3.0, 0.2, s) for s in range(1, 21)]
        (OUT / "cmp.json").write_text(json.dumps(list(p.map(cmp, T)), default=float)); print("cmp done", flush=True)
        S = [(s, "M0") for s in range(101, 121)] + [(s, pl) for pl in ("Mall", "M4") for s in range(121, 129)]
        (OUT / "spin.json").write_text(json.dumps(list(p.map(spin, S)), default=float)); print("spin done", flush=True)
