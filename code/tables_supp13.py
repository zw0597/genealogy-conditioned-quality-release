"""Supplementary table for SUPPLEMENT_PROTOCOL_13.md (paper A). Run from code/; output to $TAB_OUT (default ../../../paperA)."""
import json, glob, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from tables_supp6 import pr, fci
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
R = defaultdict(dict)
for p in glob.glob(str(HERE / "results/supp13/P13_*.json")):
    r = json.load(open(p)); R[(r["plant"], r["seed"])][r["arm"]] = r
rows = []; summ = {}
for pl, title in (("M0", "Released plant, seeds 101--120"), ("Mall", "Interaction, drift and nonlinear wear, seeds 121--128"), ("M4", "Non-additive discrepancy, seeds 121--128")):
    keys = sorted(k for k in R if k[0] == pl)
    ch = [max((a for a in R[k] if a != "rls_var"), key=lambda a: R[k][a]["lpd_early"]) for k in keys]
    sel = [R[k][c]["seg"]["cost"] for k, c in zip(keys, ch)]; dflt = [R[k]["1.0"]["seg"]["cost"] for k in keys]; rv = [R[k]["rls_var"]["seg"]["cost"] for k in keys]
    p1, p2 = pr(sel, rv), pr(sel, dflt)
    summ[pl] = dict(chosen=ch, J_sel=float(np.mean(sel)), J_default=float(np.mean(dflt)), J_rls_var=float(np.mean(rv)), vs_rls_var=p1, vs_default=p2)
    rows.append(r"%s & %s & %.3f & %.3f & %.3f & %s (%d/%d) & %s \\" % (title, ", ".join("%s: %d" % (c, ch.count(c)) for c in sorted(set(ch))),
                np.mean(sel), np.mean(dflt), np.mean(rv), fci(p1), p1["lower"], p1["n"], fci(p2)))
(OUT / "tab_eb.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Prior scale of the filter selected per stream from early data. All prior standard deviations are multiplied by $s\in\{0.5,0.71,1,1.41,2\}$; the scale with the highest RO predictive log density on the gauged parts 300--1000 is selected. Costs per part on parts 1001--12000 only, for the selected filter, the default filter ($s=1$) and recursive least squares with predictive variance (RLS+var); differences with 95\%% paired intervals (wins: streams on which the selected filter is cheaper).}\label{tab:eb}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrll@{}}
\toprule
Plant & Selected $s$ (streams) & $J$ selected & $J$ default & $J$ RLS+var & Selected $-$ RLS+var & Selected $-$ default \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(HERE / "results/cie_supplement13_summary.json").write_text(json.dumps(summ, indent=1, default=float))
print("ok")
