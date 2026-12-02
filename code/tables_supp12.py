"""Table for SUPPLEMENT_PROTOCOL_12.md (paper A). Run from code/; output to $TAB_OUT (default ../../../paperA)."""
import json, glob, os
from pathlib import Path
import numpy as np
from tables_supp6 import pr, fci

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
ld = lambda pat: {json.load(open(p))["seed"]: json.load(open(p))["m"] for p in glob.glob(str(HERE / pat))}
base = ld("results/supp6/U_M0_final_s*.json"); rlsv = ld("results/supp11/U11_M0_rls_s*.json")
rows = []; summ = {}
for v, lab in (("default", r"\textbf{Decomposed contextual filter (default)}"), ("prior_x0.25", r"prior variances $\times0.25$"),
               ("prior_x4", r"prior variances $\times4$"), ("static_states", "static states (no process noise)"),
               ("no_state_var", "no propagation of state uncertainty")):
    d = base if v == "default" else ld("results/supp12/P12_%s_s*.json" % v); s = sorted(d)
    pf = None if v == "default" else pr([d[k]["cost"] for k in s], [base[k]["cost"] for k in s])
    pv = pr([d[k]["cost"] for k in s], [rlsv[k]["cost"] for k in s])
    summ[v] = dict(J=float(np.mean([d[k]["cost"] for k in s])), vs_filter=pf, vs_rls_var=pv)
    rows.append(r"%s & %.3f & %.1f & %d & %s & %s & %d/%d \\" % (lab, np.mean([d[k]["cost"] for k in s]), np.mean([d[k]["hold"] for k in s]),
                sum(d[k]["FA"] for k in s), "--" if pf is None else fci(pf), fci(pv), pv["lower"], pv["n"]))
(OUT / "tab_mech.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Prior sensitivity and mechanism ablation of the filter (seeds 101--120, released plant, mature surrogate). Differences with 95\%% paired intervals to the default filter and to recursive least squares with the filter's regressors and predictive variance (RLS+var, $J=0.295$); wins: seeds on which the variant is cheaper than RLS+var.}\label{tab:mech}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrllc@{}}
\toprule
Variant & $J$ & Hold (\%%) & FA & $-$ default filter & $-$ RLS+var & Wins \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(HERE / "results/cie_supplement12_summary.json").write_text(json.dumps(summ, indent=1))
print("ok")
