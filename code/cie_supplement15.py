"""Fifteenth protocol driver (SUPPLEMENT_PROTOCOL_15.md). Run from code/: python cie_supplement15.py"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp"))
import cmp_followup as F
import cie_supplement14 as S14

OUT = Path("results/supp15")
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(max_workers=10) as pool:
        tune = [(m, p, 3.0, 1.0, 0) for m in ("rls_var", "filter") for p in S14.GRID[m]]
        res = list(pool.map(F.run_a, tune))
        best = {m: max([r for r in res if r["method"] == m], key=lambda r: r["lpd"])["par"] for m in ("rls_var", "filter")}
        best["none"] = None
        (OUT / "a_tuned.json").write_text(json.dumps(best)); print("tuned usage-aware", best, flush=True)
        ev = [(m, best[m], 3.0, 0.2, s) for m in ("none", "rls_var", "filter") for s in range(1, 21)]
        (OUT / "a_eval.json").write_text(json.dumps(list(pool.map(F.run_a, ev)), default=float)); print("a done", flush=True)
        t14 = json.loads(Path("results/supp14/tuned.json").read_text())
        tb = [(m, t14[m], n, e, g) for m in ("none", "rls_var", "filter") for n in (12, 50, 200, 800) for e in range(1, 11) for g in range(1, 6)]
        (OUT / "b_eval.json").write_text(json.dumps(list(pool.map(F.run_b, tb, chunksize=4)), default=float)); print("b done", flush=True)
