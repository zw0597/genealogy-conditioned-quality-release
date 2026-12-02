"""Supplementary table (protocol 17): ML residual baseline (bagged GBM with entity features and predictive variance)."""
import json, glob, os
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
R = HERE / "results"

def paired(f, g):
    d = np.array(f) - np.array(g); n = len(d)
    h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
    return 100 * d.mean() / np.mean(g), 100 * (d.mean() - h) / np.mean(g), 100 * (d.mean() + h) / np.mean(g), int((d < 0).sum()), n

rows = []; summ = {}
S = json.loads((R / "supp17/spin.json").read_text()); base = {}
for p in glob.glob(str(R / "supp6/U_*_final_s*.json")):
    r = json.loads(Path(p).read_text()); base[(r["plant"], r["seed"])] = r["m"]
lab = {"M0": "Spinning, released plant", "Mall": "Spinning, misspecified plant", "M4": "Spinning, non-additive plant"}
for pl in ("M0", "Mall", "M4"):
    g = {(x["plant"], x["seed"]): x["m"] for x in S if x["plant"] == pl}; k = sorted(g)
    gj = [g[x]["cost"] for x in k]; fj = [base[x]["cost"] for x in k]
    d = paired(fj, gj); summ[pl] = d
    rows.append(r"%s & %d & %.3f & %.1f & %.3f & %.1f [%.1f, %.1f] & %d/%d \\" % (lab[pl], len(k), np.mean(gj), np.mean([g[x]["FA"] for x in k]), np.mean(fj), *d))
rows.append(r"\midrule")
C = json.loads((R / "supp17/cmp.json").read_text()); R14 = {}
for p in glob.glob(str(R / "supp14/eval_*.json")):
    r = json.loads(Path(p).read_text()); R14[(r["method"], r["k"], r["rho"], r["seed"])] = r["m"]
for k in (3.0, 4.0):
    g = {x["seed"]: x["m"] for x in C if x["vm"] == "process" and x["k"] == k and x["rho"] == 0.2}; s = sorted(g)
    gj = [g[x]["cost"] for x in s]; fj = [R14[("filter", k, 0.2, x)]["cost"] for x in s]
    d = paired(fj, gj); summ["cmp_k%g" % k] = d
    rows.append(r"CMP, process VM, $k=%g$, 20\%% measured & %d & %.3f & %.1f & %.3f & %+.1f [%+.1f, %+.1f] & %d/%d \\" % (k, len(s), np.mean(gj), np.mean([g[x]["FA"] for x in s]), np.mean(fj), *d))
for k in (3.0, 4.0):
    g = [x["m"] for x in C if x["vm"] == "process" and x["k"] == k and x["rho"] == 1.0][0]; f = R14[("filter", k, 1.0, 0)]
    rows.append(r"CMP, process VM, $k=%g$, all measured & 1 & %.3f & %d & %.3f & %+.1f & -- \\" % (k, g["cost"], g["FA"], f["cost"], 100 * (f["cost"] - g["cost"]) / g["cost"]))
A = json.loads((R / "supp15/a_eval.json").read_text())
u = {x["seed"]: x["m"] for x in C if x["vm"] == "usage"}; f = {r["seed"]: r["m"]["cost"] for r in A if r["method"] == "filter"}; s = sorted(u)
gj = [u[x]["cost"] for x in s]; fj = [f[x] for x in s]; d = paired(fj, gj); summ["cmp_usage"] = d
rows.append(r"CMP, usage-aware VM, $k=3$, 20\%% measured & %d & %.3f & %.1f & %.3f & %.1f [%.1f, %.1f] & %d/%d \\" % (len(s), np.mean(gj), np.mean([u[x]["FA"] for x in s]), np.mean(fj), *d))
(OUT / "tab_gbm.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Machine-learning residual baseline (protocol 17): bagged gradient-boosted trees on the recorded descriptor and one-hot entity identifiers, refitted periodically on recent residuals, with the between-member variance added to the release interval. Cost per part $J$ and false accepts (FA) of the GBM baseline and cost of the decomposed filter; difference of the filter in \%% of the GBM cost with 95\%% $t$-interval and number of seeds on which the filter is cheaper. Positive: GBM cheaper. Same streams, gauges and calibrator as the filter.}\label{tab:gbm}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrll@{}}
\toprule
Setting & Seeds & GBM $J$ & GBM FA & Filter $J$ & Filter vs GBM (\%%) & Filter wins \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(R / "supp17_summary.json").write_text(json.dumps(summ, indent=1))
print("\n".join(rows))
