"""Twelfth protocol driver (SUPPLEMENT_PROTOCOL_12.md). Run from code/: python cie_supplement12.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path("results/supp12")
VAR = {"prior_x0.25": dict(prior_scale=0.5), "prior_x4": dict(prior_scale=2.0),
       "no_state_var": dict(no_state_var=True), "static_states": dict(q_scale=0.0)}


def task(seed, v):
    import cie_supplement6 as S6
    S6.costs(); L = S6.dev_line()
    return dict(part="P12", seed=seed, variant=v, m=S6.stats(S6.run(L, 200, seed, context=True, decompose=True, **VAR[v]), L))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, indent=1, default=float, allow_nan=True)); return name, "%.0f s" % r["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    T = [("P12_%s_s%d" % (v, s), task, (s, v)) for v in VAR for s in range(101, 121)]
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                print(*f.result(), flush=True)
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
