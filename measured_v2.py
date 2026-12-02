"""Part O of code/SUPPLEMENT_PROTOCOL_4.md: measured replays with acceptance/hold rates and
block-bootstrap intervals. Run from the supplementary archive root:  python measured_v2.py"""
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TUBE = ((.045, .75), (.050, 1.0), (.055, 1.25))
PRESS = (4.0, 6.0, 8.0, 12.0, 16.0)
PILOT, PRESS_START, QUOTA = 80, 25, .10
ARMS = (("adaptive_ro", dict(policy="ro_only", filt=False)), ("filtered_ro", dict(policy="ro_only")),
        ("voir", dict(policy="voir")))


def tube():
    os.chdir(ROOT / "realdata"); sys.path.insert(0, os.getcwd())
    m = importlib.import_module("exp7_real")
    center = float(np.median(m.Y[:PILOT, 1])); rows = []
    for ovality, width in TUBE:
        m.LO = np.array([-np.inf, center - width]); m.HI = np.array([ovality, center + width])
        for arm, opt in ARMS:
            r = m.run(n0=PILOT, context=False, hard_quota=QUOTA, per_part=True, **opt)
            rows.append(dict(dataset="TubeBEND", spec="%.3f/%.2f" % (ovality, width), arm=arm, **r))
    return rows


def press(geometry):
    os.chdir(ROOT / "code" / "rddac"); sys.path.insert(0, os.getcwd())
    m = importlib.import_module("exp9_rddac")
    d = m.D0[m.D0.geometry == geometry].reset_index(drop=True)
    pilot = d.loc[(d.order == 0) & (d.rep < PILOT), m.Q]
    med = pilot.median(); scale = 1.4826 * (pilot - med).abs().median()
    prepared = m.prepare(d, PRESS_START, seed=0, prospective=True); rows = []
    for width in PRESS:
        lim = (med.to_numpy() - width * scale.to_numpy(), med.to_numpy() + width * scale.to_numpy())
        for arm, opt in ARMS:
            r = m.run(d, n0=PRESS_START, prepared=prepared, specifications=lim, pilot_order=0,
                      hard_quota=QUOTA, per_part=True, **opt)
            rows.append(dict(dataset="RDDAC %s" % geometry, spec="%.0f MAD" % width, arm=arm, **r))
    return rows


def block_bootstrap(a, b, blocks, B=2000, seed=0):
    """95% interval of mean(a - b) resampling whole blocks (paired)."""
    a, b, blocks = np.asarray(a), np.asarray(b), np.asarray(blocks)
    ids = np.unique(blocks); d = a - b
    sums = np.array([d[blocks == k].sum() for k in ids]); cnt = np.array([(blocks == k).sum() for k in ids])
    rng = np.random.default_rng(seed); est = []
    for _ in range(B):
        s = rng.integers(0, len(ids), len(ids))
        est.append(sums[s].sum() / cnt[s].sum())
    return float(d.mean()), [float(np.quantile(est, .025)), float(np.quantile(est, .975))], len(ids)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as p:
        jobs = [p.submit(tube), p.submit(press, "concave"), p.submit(press, "convex")]
        rows = [r for j in jobs for r in j.result()]
    out = []
    for key in sorted({(r["dataset"], r["spec"]) for r in rows}):
        by = {r["arm"]: r for r in rows if (r["dataset"], r["spec"]) == key}
        v, f = by["voir"], by["filtered_ro"]
        assert v["block"] == f["block"]
        delta, ci, nb = block_bootstrap(v["part_cost"], f["part_cost"], v["block"])
        out.append(dict(dataset=key[0], spec=key[1], bad=v["bad"], degenerate=v["bad"] > 50.0, n=v["n"], n_blocks=nb,
                        arms={a: {k: by[a][k] for k in ("acc", "hold", "FA", "FR", "esc", "cost", "miscov", "dec_yield")}
                              for a in by},
                        voir_minus_filtered=dict(delta=delta, ci=ci, pct=-100 * delta / f["cost"])))
    (ROOT / "code/results/supp4").mkdir(parents=True, exist_ok=True)
    (ROOT / "code/results/supp4/O_measured.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print(o["dataset"], o["spec"], "bad %.1f" % o["bad"], "degenerate" if o["degenerate"] else "",
              "acc/hold VoI %.1f/%.1f filt %.1f/%.1f" % (o["arms"]["voir"]["acc"], o["arms"]["voir"]["hold"],
                                                         o["arms"]["filtered_ro"]["acc"], o["arms"]["filtered_ro"]["hold"]),
              "d %+.4f [%+.4f, %+.4f] (%d blocks)" % (o["voir_minus_filtered"]["delta"], *o["voir_minus_filtered"]["ci"], o["n_blocks"]))
