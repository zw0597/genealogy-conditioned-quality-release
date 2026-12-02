"""Supplementary table S23 (protocol 16, self-tuning filter bank). Run from code/; TAB_OUT default ../../../paperA."""
import json, glob, os
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
def pr(a, b):
    d = np.array(a) - np.array(b); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h, int((d < 0).sum()), len(d)
fmt = lambda p: ("%+.3f [%+.3f, %+.3f] (%d/%d)" % p).replace("+", "$+$").replace("-", "$-$")
S = json.loads((HERE / "results/supp16/spin.json").read_text()); C = json.loads((HERE / "results/supp16/cmp.json").read_text())
base, rv = {}, {}
for p in glob.glob(str(HERE / "results/supp6/U_*_final_s*.json")): r = json.load(open(p)); base[(r["plant"], r["seed"])] = r["m"]
for p in glob.glob(str(HERE / "results/supp11/U11_*_rls_s*.json")): r = json.load(open(p)); rv[(r["plant"], r["seed"])] = r["m"]
R14 = {}
for p in glob.glob(str(HERE / "results/supp14/eval_*.json")): r = json.load(open(p)); R14[(r["method"], r["k"], r["rho"], r["seed"])] = r["m"]
A = json.loads((HERE / "results/supp15/a_eval.json").read_text())
rows = []; summ = {}
for pl, lab in (("M0", "Spinning, released plant (seeds 101--120)"), ("Mall", "Spinning, interaction, drift, nonlinear wear"), ("M4", "Spinning, non-additive discrepancy")):
    b = {(x["plant"], x["seed"]): x["m"] for x in S if x["plant"] == pl}; k = sorted(b)
    p1 = pr([b[x]["cost"] for x in k], [base[x]["cost"] for x in k]); p2 = pr([b[x]["cost"] for x in k], [rv[x]["cost"] for x in k])
    summ[pl] = dict(J=float(np.mean([b[x]["cost"] for x in k])), FA=int(sum(b[x]["FA"] for x in k)), FA_filter=int(sum(base[x]["FA"] for x in k)), vs_filter=p1, vs_rls_var=p2)
    rows.append(r"%s & %.3f & %d / %d & %s & %s \\" % (lab, summ[pl]["J"], summ[pl]["FA"], summ[pl]["FA_filter"], fmt(p1), fmt(p2)))
for k_, lab in ((3.0, r"CMP, $\pm3$ MAD, process-signal VM"), (4.0, r"CMP, $\pm4$ MAD, process-signal VM")):
    b = {x["seed"]: x["m"] for x in C if x["vm"] == "process" and x["k"] == k_ and x["rho"] == 0.2}; s = sorted(b)
    p1 = pr([b[x]["cost"] for x in s], [R14[("filter", k_, 0.2, x)]["cost"] for x in s]); p2 = pr([b[x]["cost"] for x in s], [R14[("rls_var", k_, 0.2, x)]["cost"] for x in s])
    summ["cmp%g" % k_] = dict(J=float(np.mean([b[x]["cost"] for x in s])), vs_filter=p1, vs_rls_var=p2)
    rows.append(r"%s & %.3f & %.1f / %.1f & %s & %s \\" % (lab, summ["cmp%g" % k_]["J"], np.mean([b[x]["FA"] for x in s]), np.mean([R14[("filter", k_, 0.2, x)]["FA"] for x in s]), fmt(p1), fmt(p2)))
u = {x["seed"]: x["m"] for x in C if x["vm"] == "usage"}; s = sorted(u); g = lambda m: {r["seed"]: r["m"] for r in A if r["method"] == m}
f, r_ = g("filter"), g("rls_var"); p1 = pr([u[x]["cost"] for x in s], [f[x]["cost"] for x in s]); p2 = pr([u[x]["cost"] for x in s], [r_[x]["cost"] for x in s])
summ["cmp_usage"] = dict(J=float(np.mean([u[x]["cost"] for x in s])), vs_filter=p1, vs_rls_var=p2)
rows.append(r"CMP, $\pm3$ MAD, usage-aware VM & %.3f & %.1f / %.1f & %s & %s \\" % (summ["cmp_usage"]["J"], np.mean([u[x]["FA"] for x in s]), np.mean([f[x]["FA"] for x in s]), fmt(p1), fmt(p2)))
(OUT / "tab_bank.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Self-tuning filter bank (sixteenth protocol): decomposed filters with prior scales and entity discount factors from a fixed grid, combined by online Bayesian model averaging, so that no prior has to be set by hand. $J$: cost per part or wafer; FA: false accepts of the bank / hand-set filter (sums over seeds on the spinning line, means per replay on CMP); differences with 95\%% paired intervals (wins of the bank).}\label{tab:bank}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrll@{}}
\toprule
Setting & $J$ bank & FA & Bank $-$ hand-set filter & Bank $-$ RLS with variance \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(HERE / "results/cie_supplement16_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print("ok")
