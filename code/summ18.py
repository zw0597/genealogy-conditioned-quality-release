"""Summary of protocol 18 runs (console)."""
import json, glob, sys
from collections import defaultdict
import numpy as np
from scipy.stats import t as tdist
R = defaultdict(dict)
for p in glob.glob("results/supp18/eval_*.json"):
    r = json.load(open(p)); R[(r["char"], r["chan"], r["k"], r["rho"], r["method"])][r["seed"]] = r["m"]
M = ["none", "global_kf", "ewma", "ridge", "ridge_var", "rls", "rls_var", "gbm_ent", "filter", "filter_api", "filter_exc"]
def pd_(a, b):
    s = sorted(set(a) & set(b)); d = np.array([a[x]["cost"] - b[x]["cost"] for x in s]); n = len(d)
    if n < 2: return "%+.3f" % d.mean() if n else "-"
    h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
    return "%+.3f [%+.3f,%+.3f] %d/%d (%+.0f%%)" % (d.mean(), d.mean() - h, d.mean() + h, (d < 0).sum(), n, 100 * d.mean() / np.mean([b[x]["cost"] for x in s]))
for c in ("imp", "dis"):
    for h in ("S", "W"):
        for k in (3.0, 4.0):
            for rho in (0.5, 0.2, 1.0):
                print("== %s %s k=%g rho=%g" % (c, h, k, rho))
                for m in M:
                    g = R.get((c, h, k, rho, m), {})
                    if not g: continue
                    v = list(g.values())
                    line = "  %-10s J %.3f FA %.2f FR %.2f hold %4.1f bad %4.1f mis %4.1f" % (m, np.mean([x["cost"] for x in v]), np.mean([x["FA"] for x in v]), np.mean([x["FR"] for x in v]), np.mean([x["hold"] for x in v]), np.mean([x["bad"] for x in v]), np.nanmean([x["miscov"] for x in v]))
                    if m not in ("filter",) and (c, h, k, rho, "filter") in R:
                        line += "  filter-%s: %s" % (m, pd_(R[(c, h, k, rho, "filter")], g))
                    print(line)
