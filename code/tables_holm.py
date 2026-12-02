"""Holm-adjusted paired tests of the pre-specified primary comparisons of paper A (supplementary table)."""
import json, glob, os
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
J = lambda p: json.load(open(p))
def U(pat, key="variant"):
    d = {}
    for p in glob.glob(str(HERE / pat)):
        r = J(p); d[r["seed"]] = r["m"]["cost"]
    return d
f0 = U("results/supp6/U_M0_final_s*.json")
X = [row for p in glob.glob(str(HERE / "results/supp6/X_*.json")) for row in J(p)["rows"] if row["quota"] == 0.005]
X11 = {row["seed"]: row["cost"] for p in glob.glob(str(HERE / "results/supp11/X11_*.json")) for row in J(p)["rows"]}
xa = lambda arm: {r["seed"]: r["cost"] for r in X if r["arm"] == arm}
W = lambda arm: {J(p)["seed"]: J(p)["m"]["cost"] for p in glob.glob(str(HERE / ("results/supp6/W_n40_capinf_%s_s*.json" % arm)))}
V = lambda g: {J(p)["seed"]: J(p)["m"]["cost"] for p in glob.glob(str(HERE / ("results/supp6/V_n200_fa50_%s_s*.json" % g)))}
C14 = {}
for p in glob.glob(str(HERE / "results/supp14/eval_*.json")):
    r = J(p)
    if r["k"] == 3.0 and r["rho"] == 0.2: C14.setdefault(r["method"], {})[r["seed"]] = r["m"]["cost"]
A15 = {}
for r in J(HERE / "results/supp15/a_eval.json"): A15.setdefault(r["method"], {})[r["seed"]] = r["m"]["cost"]
B16 = {r["seed"]: r["m"]["cost"] for r in J(HERE / "results/supp16/spin.json") if r["plant"] == "M0"}
S17 = {r["seed"]: r["m"]["cost"] for r in J(HERE / "results/supp17/spin.json") if r["plant"] == "M0"}
C17 = {r["seed"]: r["m"]["cost"] for r in J(HERE / "results/supp17/cmp.json") if r["vm"] == "process" and r["k"] == 3.0 and r["rho"] == 0.2}
P18 = {}
for p in glob.glob(str(HERE / "results/supp18/eval_*.json")):
    r = J(p)
    if r["k"] == 3.0 and r["rho"] == 0.5 and r["chan"] == "S": P18.setdefault((r["char"], r["method"]), {})[r["seed"]] = r["m"]["cost"]
comps = [("Filter vs calibration only, fresh seeds", f0, U("results/supp6/U_M0_static_aci_s*.json"), 6),
         ("Filter vs threaded EWMA, fresh seeds", f0, U("results/supp6/U_M0_ewma_s*.json"), 6),
         ("Filter vs ridge effects, fresh seeds", f0, U("results/supp6/U_M0_ridge_s*.json"), 6),
         ("Filter vs same-design RLS, fresh seeds", f0, U("results/supp8/U8_M0_rls_s*.json"), 8),
         ("Filter vs RLS with variance, fresh seeds", f0, U("results/supp11/U11_M0_rls_s*.json"), 11),
         ("Filter vs ML residual model (GBM), fresh seeds", f0, S17, 17),
         ("Filter vs calibration only, new lines", xa("final_ro"), xa("static_ro"), 6),
         ("Filter vs RLS with variance, new lines", xa("final_ro"), X11, 11),
         ("VoI-R+ vs RO-only, new lines", xa("final_voi"), xa("final_ro"), 6),
         ("VoI-R+ vs RO-only, immature surrogate", W("voi"), W("ro"), 6),
         ("Bayes-risk rule vs calibrated gate, default costs", V("bayes"), V("fixed"), 6),
         ("CMP: filter vs RLS with variance", C14["filter"], C14["rls_var"], 14),
         ("CMP: filter vs threaded EWMA", C14["filter"], C14["ewma"], 14),
         ("CMP: filter vs ML residual model (GBM)", C14["filter"], C17, 17),
         ("CMP usage-aware VM: filter vs RLS with variance", A15["filter"], A15["rls_var"], 15),
         ("Self-tuning bank vs hand-set filter, fresh seeds", B16, f0, 16)] + [
         ("Tablets, %s: filter vs %s" % (cn, bn), P18[(c, "filter")], P18[(c, b)], 18)
         for c, cn in (("imp", "impurities"), ("dis", "dissolution")) for b, bn in (("none", "calibration only"), ("rls_var", "RLS with variance"), ("gbm_ent", "ML residual model (GBM)"))]
rows = []; ps = []
for name, a, b, prot in comps:
    k = sorted(set(a) & set(b)); x = np.array([a[s] for s in k]); y = np.array([b[s] for s in k])
    d = x - y; p = float(ttest_rel(x, y).pvalue); ps.append(p); rows.append([name, prot, len(k), 100 * d.mean() / y.mean(), int((d < 0).sum()), p])
order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
for r, i in enumerate(order):
    run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
tex = []
for (name, prot, n, pct, wins, p), pa in zip(rows, adj):
    tex.append(r"%s & %d & %d & %+.1f & %d & %s & %s \\" % (name, prot, n, pct, wins, ("%.2g" % p).replace("e-0", r"\times10^{-") + ("}" if "e-0" in ("%.2g" % p) else "") if False else ("$%.1e$" % p if p < 1e-3 else "%.3f" % p), "$%.1e$" % pa if pa < 1e-3 else "%.3f" % pa))
(OUT / "tab_holm.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Primary comparisons named in the protocols, with Holm adjustment for multiplicity across all %d comparisons (the adjustment itself was added after the protocols were fixed). Paired two-sided $t$-tests over seeds or lines; difference in \%% of the second policy's cost (negative: first policy cheaper) and number of seeds or lines on which the first policy is cheaper.}\label{tab:holm}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrll@{}}
\toprule
Comparison & Protocol & $n$ & $\Delta$ (\%%) & Wins & $p$ & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (m, "\n".join(tex)))
json.dump([dict(name=r[0], protocol=r[1], n=r[2], pct=r[3], wins=r[4], p=r[5], p_holm=float(a)) for r, a in zip(rows, adj)], open(HERE / "results/holm_summary.json", "w"), indent=1)
for r, a in zip(rows, adj): print("%-52s %+6.1f%% %2d/%2d p=%.2g holm=%.2g" % (r[0], r[3], r[4], r[2], r[5], a))
