"""Protocol 26: cost-weight rescoring of the measured-record replays (post hoc, exact for fixed decisions)."""
import json, glob, itertools, os
import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GRID = list(itertools.product([15, 50, 150], [2, 5, 10], [0.5, 1.5, 3]))


def counts_from_m(m):
    n = m["n"]
    return n, m["FA"], m["FR"], m["hold"] / 100.0 * n


def load_files(pattern):
    out = {}
    for f in glob.glob(os.path.join(R, pattern)):
        d = json.load(open(f))
        out[d["seed"]] = counts_from_m(d["m"])
    return out


def load_15a(method):
    d = json.load(open(os.path.join(R, "supp15", "a_eval.json")))
    return {r["seed"]: counts_from_m(r["m"]) for r in d if r["method"] == method and r["k"] == 3.0 and r["rho"] == 0.2}


def cost(c, cfa, cfr, ch):
    n, fa, fr, h = c
    return (cfa * fa + cfr * fr + ch * h) / n


def compare(A, B):
    seeds = sorted(set(A) & set(B))
    rows = []
    for cfa, cfr, ch in GRID:
        a = np.array([cost(A[s], cfa, cfr, ch) for s in seeds]); b = np.array([cost(B[s], cfa, cfr, ch) for s in seeds])
        d = a - b; m = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
        rows.append(dict(cfa=cfa, cfr=cfr, ch=ch, rel=100 * m / b.mean(), lo=m - t * se, hi=m + t * se,
                         wins=int((d < 0).sum()), n=len(d), J_filter=a.mean(), J_other=b.mean()))
    rel = [r["rel"] for r in rows]
    return dict(n_seeds=len(seeds), rel_min=min(rel), rel_max=max(rel),
                filter_cheaper=sum(r["rel"] < 0 for r in rows),
                sig_filter=sum(r["hi"] < 0 for r in rows), sig_other=sum(r["lo"] > 0 for r in rows),
                default=[r for r in rows if (r["cfa"], r["cfr"], r["ch"]) == (50, 5, 1.5)][0], rows=rows)


out = {}
cmp = lambda meth: load_files(f"supp14/eval_{meth}_k3_rho0.2_s*.json")
for other in ["ewma", "rls_var", "none"]:
    out[f"CMP process VM: filter vs {other}"] = compare(cmp("filter"), cmp(other))
for other in ["rls_var", "none"]:
    out[f"CMP usage-aware VM: filter vs {other}"] = compare(load_15a("filter"), load_15a(other))
for ch in ["dis", "imp"]:
    tab = lambda meth: load_files(f"supp18/eval_{ch}_S_{meth}_k3_rho0.5_s*.json")
    for other in ["none", "ewma", "rls_var"]:
        out[f"Tablets {ch}: filter vs {other}"] = compare(tab("filter"), tab(other))
json.dump(out, open(os.path.join(R, "supp26_summary.json"), "w"), indent=1, default=float)
for k, v in out.items():
    dft = v["default"]
    print(f"{k:42s} n={v['n_seeds']:2d} default {dft['rel']:+6.1f}% | range {v['rel_min']:+6.1f}..{v['rel_max']:+6.1f}% | "
          f"filter cheaper {v['filter_cheaper']}/27, sig filter {v['sig_filter']}, sig other {v['sig_other']}")
