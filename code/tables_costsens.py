"""Supplementary table: post-hoc rescoring of the fresh-seed filter comparison (seeds 101-120) over a cost grid."""
import json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
R = json.loads((HERE / "results/costsens_rescoring.json").read_text())
# c_FR changed no entry at the reported precision (no false rejections differ between policies' rounding): collapse it
key = lambda r: (r[0], r[2])
groups = {}
for r in R: groups.setdefault(key(r), []).append(tuple(r[3:]))
assert all(len(set(v)) == 1 for v in groups.values()), "c_FR matters; do not collapse"
rows = [r"%g & %g & %.0f (%d) & %.0f (%d) & %.0f (%d) & %.0f (%d) \\" % ((a, c) + v[0]) for (a, c), v in sorted(groups.items())]
(OUT / "tab_costsens.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Post-hoc rescoring (not pre-specified) of the fresh-seed comparison on the released plant (seeds 101--120, mature surrogate) under 27 cost combinations ($c_{FR}\in\{2,5,10\}$ changed no entry at the reported precision and is not shown): relative cost difference of the decomposed filter to each baseline in \%% (seeds on which the filter is cheaper, out of 20). The runs were made with the default costs; only the scoring changes ($c_{HF}=0.3$).}\label{tab:costsens}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrr@{}}
\toprule
$c_{FA}$ & $c_H$ & vs RLS+var & vs EWMA & vs ridge & vs calibration only \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))
print("ok")
