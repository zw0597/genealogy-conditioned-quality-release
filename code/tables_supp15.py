"""Supplementary tables S21-S22 (protocols 14 decomposition, 15). Run from code/; TAB_OUT default ../../../paperA."""
import json, os
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
dec = json.loads((HERE / "results/supp14/decomposition.json").read_text())
A = json.loads((HERE / "results/supp15/a_eval.json").read_text()); B = json.loads((HERE / "results/supp15/b_eval.json").read_text())


def pr(a, b):
    d = np.array(a) - np.array(b); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h, int((d < 0).sum()), len(d)


fmt = lambda p: ("%+.3f [%+.3f, %+.3f] (%d/%d)" % p).replace("+", "$+$").replace("-", "$-$")
summ = {}
rows = [r"\multicolumn{3}{@{}l}{\emph{(a) Share of RO-residual variance by entity type (exploratory)}} \\"]
names = {"stage": "stage", "chamber": "chamber", "dresser": "dresser instance", "head": "head-kit instance", "pad": "polishing-table cycle"}
for n, lab in names.items():
    rows.append(r"CMP: %s & %.2f & %d \\" % (lab, dec["cmp"][n]["share"], dec["cmp"][n]["median_len"]))
for n in ("lot", "tool", "lub"):
    rows.append(r"Spinning: %s & %.2f--%.2f & %d \\" % ({"lot": "material lot", "tool": "roller tool", "lub": "lubricant batch"}[n],
                min(dec["spinning"][n]["share"]), max(dec["spinning"][n]["share"]), dec["spinning"][n]["median_len"]))
g = lambda rows_, m: {r["seed"]: r["m"] for r in rows_ if r["method"] == m}
f, rv, no = g(A, "filter"), g(A, "rls_var"), g(A, "none"); s = sorted(f)
pa, pb = pr([f[k]["cost"] for k in s], [no[k]["cost"] for k in s]), pr([f[k]["cost"] for k in s], [rv[k]["cost"] for k in s])
summ["usage_aware"] = dict(J={m: float(np.mean([x[k]["cost"] for k in s])) for m, x in (("none", no), ("rls_var", rv), ("filter", f))},
                           filter_minus_none=pa, filter_minus_rls_var=pb)
(OUT / "tab_cmp_decomp.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{CMP record. (a) Exploratory decomposition of the RO residuals (method of moments, evaluation and tuning segments) and median number of records per instance; the same for the plant--HF discrepancy of the spinning line ($h_{\min}$, $\varphi$, $U$). (b) Usage-aware virtual-metrology channel (usage counters, stage and chamber added as inputs; fifteenth protocol; $k=3$, 20\%% gauged, 20 seeds): cost per wafer and filter minus method with 95\%% paired interval (wins).}\label{tab:cmpdecomp}
\footnotesize
\begin{tabular}{@{}lrr@{}}
\toprule
Entity type & Variance share & Median length \\
\midrule
%s
\midrule
\multicolumn{3}{@{}l}{\emph{(b) Usage-aware VM channel: cost $J$; filter $-$ method [95\%% CI] (wins)}} \\
Calibration only: $J=%.3f$ & \multicolumn{2}{l}{%s} \\
RLS with predictive variance: $J=%.3f$ & \multicolumn{2}{l}{%s} \\
Genealogy-conditioned filter: $J=%.3f$ & & \\
\bottomrule
\end{tabular}
\end{table}
""" % ("\n".join(rows), summ["usage_aware"]["J"]["none"], fmt(pa), summ["usage_aware"]["J"]["rls_var"], fmt(pb), summ["usage_aware"]["J"]["filter"]))
rows = []
for n in (12, 50, 200, 800):
    gg = lambda m: {(r["eseed"], r["gseed"]): r["m"]["cost"] for r in B if r["method"] == m and r["n_e"] == n}
    F, RV, NO = gg("filter"), gg("rls_var"), gg("none"); k = sorted(F)
    p1, p2 = pr([F[x] for x in k], [NO[x] for x in k]), pr([F[x] for x in k], [RV[x] for x in k])
    summ["n_e_%d" % n] = dict(J=[float(np.mean([NO[x] for x in k])), float(np.mean([RV[x] for x in k])), float(np.mean([F[x] for x in k]))], vs_none=p1, vs_rls_var=p2)
    rows.append(r"%d & %.1f & %.3f & %.3f & %.3f & %s & %s \\" % (n, 0.2 * (n - 10), np.mean([NO[x] for x in k]), np.mean([RV[x] for x in k]),
                np.mean([F[x] for x in k]), fmt(p1), fmt(p2)))
(OUT / "tab_cmp_synth.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Semi-synthetic persistence test on the CMP record (fifteenth protocol): an entity whose instances last $n_e$ consecutive wafers adds an i.i.d.\ normal effect (s.d.\ equal to the pilot RO residual s.d.) to the measured MRR; 10 effect draws $\times$ 5 gauge seeds, 20\%% gauged with delay $D=10$; the entity is part of the context of the filter and of RLS. $\rho_m(n_e-D)$: expected measurements per instance before it ends. Costs per wafer; differences with 95\%% paired intervals (wins).}\label{tab:cmpsynth}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}rrrrrll@{}}
\toprule
$n_e$ & $\rho_m(n_e-D)$ & $J$ calibration only & $J$ RLS+var & $J$ filter & Filter $-$ calibration only & Filter $-$ RLS+var \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(HERE / "results/cie_supplement15_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print("ok")
