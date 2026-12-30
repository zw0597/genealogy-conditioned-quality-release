"""Summary of protocol 27: filter minus ctx_rw / rls_cw, paired over seeds; Holm over the 8 primary comparisons."""
import json, glob, os
import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J = lambda f: json.load(open(f))


def m_of(d):
    m = d["m"]; return dict(cost=m["cost"], FA=m["FA"], hold=m["hold"])


def paired(A, B):
    s = sorted(set(A) & set(B)); a = np.array([A[i]["cost"] for i in s]); b = np.array([B[i]["cost"] for i in s]); d = a - b
    t = stats.t.ppf(0.975, len(d) - 1); se = d.std(ddof=1) / np.sqrt(len(d))
    p = float(stats.ttest_rel(a, b).pvalue) if len(d) > 1 and d.std() > 0 else 1.0
    return dict(n=len(d), J_filter=a.mean(), J_other=b.mean(), diff=d.mean(), lo=d.mean() - t * se, hi=d.mean() + t * se,
                rel=100 * d.mean() / b.mean(), wins=int((d < 0).sum()), p=p,
                FA_filter=float(np.mean([A[i]["FA"] for i in s])), FA_other=float(np.mean([B[i]["FA"] for i in s])),
                hold_filter=float(np.mean([A[i]["hold"] for i in s])), hold_other=float(np.mean([B[i]["hold"] for i in s])))


def by_seed(files, key="seed"):
    return {J(f)[key]: m_of(J(f)) for f in files}


rows = {}
# spinning line
for plant, seeds in (("M0", range(101, 121)), ("Mall", range(121, 129)), ("M4", range(121, 129))):
    F = by_seed([f"{R}/supp6/U_{plant}_final_s{s}.json" for s in seeds])
    for kd in ("ctx_rw", "rls_cw"):
        fs = [f"{R}/supp27/SU_{plant}_{kd}_s{s}.json" for s in seeds]
        if all(os.path.isfile(f) for f in fs):
            rows[f"Spinning {plant}: filter vs {kd}"] = paired(F, by_seed(fs))
# CMP process VM
for k in (3, 4):
    F = by_seed(glob.glob(f"{R}/supp14/eval_filter_k{k}_rho0.2_s*.json"))
    for kd in ("ctx_rw", "rls_cw"):
        fs = glob.glob(f"{R}/supp27/C_eval_{kd}_k{k}_s*.json")
        if fs:
            rows[f"CMP process VM k{k}: filter vs {kd}"] = paired(F, by_seed(fs))
# CMP usage-aware VM
F = {r["seed"]: m_of(r) for r in J(f"{R}/supp15/a_eval.json") if r["method"] == "filter"}
for kd in ("ctx_rw", "rls_cw"):
    fs = glob.glob(f"{R}/supp27/U_eval_{kd}_k3_s*.json")
    if fs:
        rows[f"CMP usage-aware VM: filter vs {kd}"] = paired(F, by_seed(fs))
# tablets
for c in ("imp", "dis"):
    for h in ("S", "W"):
        for k in (3, 4):
            for rho in (0.2, 0.5):
                F = by_seed(glob.glob(f"{R}/supp18/eval_{c}_{h}_filter_k{k}_rho{rho:g}_s*.json"))
                for kd in ("ctx_rw", "rls_cw"):
                    fs = glob.glob(f"{R}/supp27/T_eval_{c}_{h}_{kd}_k{k}_rho{rho:g}_s*.json")
                    if fs:
                        rows[f"Tablets {c} {h} k{k} rho{rho:g}: filter vs {kd}"] = paired(F, by_seed(fs))

PRIMARY = [f"{a}: filter vs {kd}" for a in ("Spinning M0", "CMP process VM k3", "CMP usage-aware VM",
           "Tablets dis S k3 rho0.5", "Tablets imp S k3 rho0.5") for kd in ("ctx_rw", "rls_cw")]
prim = [k for k in PRIMARY if k in rows]
ps = np.array([rows[k]["p"] for k in prim]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for r, i in enumerate(order):
    run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
for k, a in zip(prim, adj):
    rows[k]["p_holm"] = float(a); rows[k]["primary"] = True
json.dump(rows, open(f"{R}/supp27_summary.json", "w"), indent=1, default=float)
for k, v in rows.items():
    print(f"{k:48s} n={v['n']:2d} J {v['J_filter']:.3f} vs {v['J_other']:.3f} ({v['rel']:+6.1f}%) [{v['lo']:+.3f},{v['hi']:+.3f}] wins {v['wins']:2d} "
          f"FA {v['FA_filter']:.1f}/{v['FA_other']:.1f} p={v['p']:.3g}" + (f" pHolm={v['p_holm']:.3g}" if 'p_holm' in v else ""))
