"""Prospective-specification sensitivity on fixed measured trajectories.
Run from the supplementary archive root. Pilot parts are excluded from the
release outcomes and are the only measured inputs used to define limits.
"""
import importlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
TUBE = ((.045, .75), (.050, 1.0), (.055, 1.25))
PRESS = (4.0, 6.0, 8.0)
PILOT = 80
PRESS_START = 25
QUOTA = .10


def tube():
    os.chdir(ROOT / "realdata")
    sys.path.insert(0, os.getcwd())
    m = importlib.import_module("exp7_real")
    center = float(np.median(m.Y[:PILOT, 1]))
    rows=[]
    for ovality, width in TUBE:
        m.LO = np.array([-np.inf, center-width])
        m.HI = np.array([ovality, center+width])
        for arm, options in (("adaptive_ro",dict(policy="ro_only", filt=False)),
                             ("filtered_ro",dict(policy="ro_only")),
                             ("voir",dict(policy="voir"))):
            r = m.run(n0=PILOT, context=False, hard_quota=QUOTA, **options)
            assert r["esc"] <= 100 * QUOTA + 1e-12
            rows.append(dict(cap=QUOTA, dataset="TubeBEND",spec=f"{ovality:.3f}/{width:.2f}",arm=arm,
                             center=center, commissioning=PILOT, **r))
    return rows


def press(geometry, reference="initial"):
    os.chdir(ROOT / "code" / "rddac")
    sys.path.insert(0, os.getcwd())
    m=importlib.import_module("exp9_rddac")
    d=m.D0[m.D0.geometry==geometry].reset_index(drop=True)
    pilot_order = 0
    if reference == "nominal":
        nominal = d.loc[(d.blankholder_force == 300) & (d.oil_type == "medium"), "order"]
        assert nominal.nunique() == 1
        pilot_order = int(nominal.iloc[0])
    pilot = d.loc[(d.order==pilot_order) & (d.rep<PILOT), m.Q]
    assert len(pilot)==PILOT
    med=pilot.median()
    scale=1.4826*(pilot-med).abs().median()
    assert np.all(scale>0)
    prepared=m.prepare(d, PRESS_START, seed=0, prospective=True)
    rows=[]
    for width in PRESS:
        limits=(med.to_numpy()-width*scale.to_numpy(),med.to_numpy()+width*scale.to_numpy())
        for arm, options in (("adaptive_ro",dict(policy="ro_only", filt=False)),
                             ("filtered_ro",dict(policy="ro_only")),
                             ("voir",dict(policy="voir"))):
            r=m.run(d,n0=PRESS_START,prepared=prepared,specifications=limits,pilot_order=pilot_order,hard_quota=QUOTA,**options)
            assert r["esc"] <= 100 * QUOTA + 1e-12
            rows.append(dict(cap=QUOTA, dataset=f"RDDAC {geometry}",reference=reference,spec=f"{width:.0f} MAD",arm=arm,
                             commissioning=PRESS_START, center=med.to_list(),
                             robust_scale=scale.to_list(), **r))
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as p:
        if sys.argv[1:] == ["nominal"]:
            jobs=[p.submit(press,g,"nominal") for g in ("concave","convex")]
            target="cie_measured_nominal.json"
        else:
            jobs=[p.submit(tube),p.submit(press,"concave"),p.submit(press,"convex")]
            target="cie_measured_transfer.json"
        rows=[]
        for job in jobs:
            group=job.result(); rows.extend(group); print(group[0]["dataset"],"complete",flush=True)
    (ROOT/"code/results"/target).write_text(json.dumps(rows, indent=2, allow_nan=False))
