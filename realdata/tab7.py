import json, os, numpy as np
R = json.load(open("exp7_real.json"))
names = [("Static RO gate", "Static RO gate (split conformal)"), ("RO + ACI", "RO gate + ACI"),
         ("RO + ACI + residual filter", "RO gate + ACI + residual filter"),
         ("RO + ACI + contextual filter", "RO gate + ACI + contextual filter"),
         ("Random escalation", "Random escalation"), ("Hold-only VoI", "VoI, hold-only value"),
         ("Escalate all ambiguous", "Escalate all ambiguous (no capacity limit)"),
         ("Full framework (VoI-R)", r"\textbf{Full framework (VoI-R)}")]
rows = []
for k, lab in names:
    A = np.array([[r[m] for m in ("acc", "hold", "FA", "FR", "esc", "dec_yield", "miscov", "cost")] for r in R[k]])
    mu = A.mean(0)
    rows.append(r"%s & %.1f & %.1f & %d & %.1f & %.1f & %s & %.2f / %.2f & %.3f $\pm$ %.3f \\" % (
        lab, mu[0], mu[1], int(A[:, 2].sum()), mu[3], mu[4], ("%.0f" % mu[5]) if mu[4] > 0 else "--", mu[6], A[:, 6].max(), mu[7], A[:, 7].std()))
tex = r"""\begin{table}[!htbp]
\centering
\caption{Validation on real production data (TubeBEND rotary draw bending, 315 tubes). Means over six commissioning sizes $n_0\in\{70,\dots,120\}$ (each run releases the remaining $315-n_0$ tubes online). FA: false accepts summed over all runs; FR: false rejects per run; HF calls: share of tubes sent to the in-process-informed channel; miscoverage: mean / maximum over runs of the realised per-channel miscoverage (target 5\%%); $J$: expected cost per tube (mean $\pm$ s.d.).}\label{tab:exp7}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccccccc@{}}
\toprule
Policy & Accept (\%%) & Hold (\%%) & FA & FR & HF calls (\%%) & Decisive yield (\%%) & Miscov.\ (\%%) & $J$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "latex", "tab_exp7.tex") if os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "latex")) else "tab_exp7.tex", "w").write(tex)
print(tex)
