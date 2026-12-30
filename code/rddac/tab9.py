import json
S=json.load(open('exp9_summary.json'))['summary']
rows=[("Static RO gate (split conformal)","Static RO gate"),("RO gate + ACI","RO + ACI"),("RO gate + ACI + residual filter (global)","RO + ACI + residual filter"),
("RO gate + ACI + contextual filter (order effects)","RO + ACI + contextual filter"),("Random escalation","Random escalation"),("VoI, hold-only value","Hold-only VoI"),
("Escalate all ambiguous (no budget)","Escalate all ambiguous"),("\\textbf{Full framework (VoI-R)}","Full framework (VoI-R)")]
L=[]
for lab,k in rows:
    s=S[k]; y='--' if s['esc']==0 else '%d'%round(s['yld'])
    L.append(f"{lab} & {s['acc']:.1f} & {s['rej']:.1f} & {s['hold']:.1f} & {s['FA']} & {s['FR']} & {s['esc']:.1f} & {y} & {s['mis']:.2f} / {s['mismax']:.2f} & {s['Jcc']:.3f} & {s['Jcv']:.3f} & {s['J']:.3f} $\\pm$ {s['Jsd']:.3f} \\\\")
    if k=="RO + ACI + contextual filter": L.append("\\midrule")
T=r"""\begin{table}[!htbp]
\centering
\caption{Release of real deep-drawn and trimmed parts (RDDAC, 8972 parts with both heights recorded (of 8982 records), 18 production orders). Means over eight runs (two geometries, $n_0\in\{20,30,40,50\}$ first-article parts per order; 33\,368 online decisions in total). Reject: share of parts rejected by the gate; FA, FR: totals over all runs; HF calls: share of parts sent to the scan-informed channel; miscoverage: mean / maximum of the realised per-channel miscoverage (target 5\%); $J$: expected cost per part for concave and convex parts and overall (mean $\pm$ s.d.\ over runs).}\label{tab:exp9}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccccccc@{}}
\toprule
Policy & Accept (\%) & Reject (\%) & Hold (\%) & FA & FR & HF calls (\%) & Decisive yield (\%) & Miscov.\ (\%) & $J$ concave & $J$ convex & $J$ \\
\midrule
"""+"\n".join(L)+r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open('/home/claude/paper/tab_exp9.tex','w').write(T); print(T)
