"""Tables for SUPPLEMENT_PROTOCOL_6.md (paper A). Run from code/; output to $TAB_OUT (default ../../../paperA)."""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
S6 = HERE / "results/supp6"
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
summary = {}


def pr(a, b):
    d = np.array(a) - np.array(b); m = d.mean()
    h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return dict(delta=float(m), ci=[float(m - h), float(m + h)], lower=int((d < 0).sum()), n=len(d), pct=float(100 * m / np.mean(b)))


def fci(p, nd=3):
    return (("%+." + str(nd) + "f [%+." + str(nd) + "f, %+." + str(nd) + "f]") % (p["delta"], p["ci"][0], p["ci"][1])).replace("+", "$+$").replace("-", "$-$")


def load(prefix):
    return [json.loads(p.read_text()) for p in sorted(S6.glob(prefix + "*.json"))]


# ------------------------------------------------------------------ U: filter vs industrial baselines
U = defaultdict(dict)
for r in load("U_"):
    U[(r["plant"], r["variant"])][r["seed"]] = r["m"]
lab = {"static_aci": "Adaptive calibration only", "global_kf": "Global KF (tuned)", "ewma": "Threaded EWMA (tuned)",
       "ridge": "Ridge effects model (tuned)", "contextual_kf": "Contextual KF", "final": r"\textbf{Decomposed contextual filter}"}
rows = []
plants = (("M0", "Released testbed plant, seeds 101--120"), ("Mall", "Interaction, drift and nonlinear wear, seeds 121--128"),
          ("M4", "Non-additive discrepancy, seeds 121--128"))
for pl, title in plants:
    rows.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % title)
    seeds = sorted(U[(pl, "final")])
    for v in ("static_aci", "global_kf", "ewma", "ridge", "contextual_kf", "final"):
        if (pl, v) not in U:
            continue
        d = U[(pl, v)]
        p = None if v == "final" else pr([U[(pl, "final")][s]["cost"] for s in seeds], [d[s]["cost"] for s in seeds])
        summary.setdefault("U", {}).setdefault(pl, {})[v] = dict(cost=float(np.mean([d[s]["cost"] for s in seeds])), vs=p)
        rows.append(r"%s & %.3f & %.1f & %d & %.2f & %s & %s \\" % (
            lab[v], np.mean([d[s]["cost"] for s in seeds]), np.mean([d[s]["hold"] for s in seeds]), sum(d[s]["FA"] for s in seeds),
            np.mean([d[s]["miscov_ro"] for s in seeds]), "--" if p is None else "%d/%d" % (p["lower"], p["n"]),
            "--" if p is None else "%s (%+.0f\\%%)" % (fci(p), p["pct"])))
    rows.append(r"\addlinespace")
(OUT / "tab_baselines.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Discrepancy filter against industrial baselines on fresh seeds (sixth protocol; 200 HF training runs, VoI-R with value-weighted admission, $b=5\%%$, no refresh). The EWMA (global plus tool, lot, lathe and lubricant offsets) and the ridge effects model (intercept, wear slope and entity indicators, refitted every 200 residuals) were tuned by predictive likelihood on seeds 11--14, the global KF in the fifth protocol. FA summed over seeds; miscoverage of the RO calibrator (target 2.5\%%); wins: seeds on which the decomposed filter is cheaper; last column: its cost minus that of the baseline with 95\%% paired interval and relative change.}\label{tab:baselines}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrcl@{}}
\toprule
Correction & $J$ & Hold (\%%) & FA & Miscov.\ (\%%) & Wins & Filter $-$ baseline \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))

# ------------------------------------------------------------------ V: cost-aware gates
V = defaultdict(dict)
for r in load("V_"):
    V[(r["nt"], r["c_fa"], r["gate"])][r["seed"]] = r["m"]
rows = []
for nt, title in ((40, "Immature surrogate (40 runs)"), (200, "Mature surrogate (200 runs)")):
    rows.append(r"\multicolumn{8}{@{}l}{\emph{%s}} \\" % title)
    for fa in (15, 50, 150):
        base = V[(nt, fa, "fixed")]; seeds = sorted(base)
        cells = []
        for g in ("fixed", "cost_alpha", "bayes"):
            d = V[(nt, fa, g)]
            acc = np.mean([d[s]["acc"] for s in seeds]) / 100 * np.mean([d[s]["n"] for s in seeds])
            ppm = 1e6 * sum(d[s]["FA"] for s in seeds) / (acc * len(seeds))
            cells.append((np.mean([d[s]["cost"] for s in seeds]), ppm))
        pc = pr([V[(nt, fa, "cost_alpha")][s]["cost"] for s in seeds], [base[s]["cost"] for s in seeds])
        pb = pr([V[(nt, fa, "bayes")][s]["cost"] for s in seeds], [base[s]["cost"] for s in seeds])
        summary.setdefault("V", {})["n%d_fa%g" % (nt, fa)] = dict(cells=cells, cost_alpha=pc, bayes=pb)
        rows.append(r"%g & %.3f & %.0f & %.3f & %.0f & %.3f & %.0f & %s \\" % (
            fa, cells[0][0], cells[0][1], cells[1][0], cells[1][1], cells[2][0], cells[2][1], fci(pb)))
    rows.append(r"\addlinespace")
(OUT / "tab_gates.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Cost awareness of the gate (sixth protocol; seeds 131--138; decomposed filter and VoI-R+ throughout). Fixed $\alpha=0.05$; cost-derived level $\alpha/2=c_H/c_{FA}$; Bayes-risk rule (accept, reject or hold by minimum expected cost under the predictive distribution, without conformal calibration). The policy optimises and is scored with the stated $c_{FA}$ ($c_{FR}=5$, $c_H=1.5$, $c_{HF}=0.3$). $J$: cost per part; ppm: false accepts per million accepted parts; last column: Bayes-risk rule minus fixed level with 95\%% paired interval.}\label{tab:gates}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}rrrrrrrl@{}}
\toprule
 & \multicolumn{2}{c}{Fixed $\alpha$} & \multicolumn{2}{c}{Cost-derived $\alpha$} & \multicolumn{2}{c}{Bayes-risk rule} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
$c_{FA}$ & $J$ & ppm & $J$ & ppm & $J$ & ppm & Bayes $-$ fixed \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))

# ------------------------------------------------------------------ W: hold capacity and confirmatory escalation
W = defaultdict(dict)
for r in load("W_"):
    W[(r["nt"], r["cap"], r["arm"])][r["seed"]] = r["m"]
rows = []
for nt, title in ((40, "Immature surrogate"), (200, "Mature surrogate")):
    rows.append(r"\multicolumn{8}{@{}l}{\emph{%s}} \\" % title)
    for cap, cl in ((None, "unlimited"), (0.2, "20\\%"), (0.1, "10\\%")):
        ro, vo = W[(nt, cap, "ro")], W[(nt, cap, "voi")]; seeds = sorted(ro)
        p = pr([vo[s]["cost"] for s in seeds], [ro[s]["cost"] for s in seeds])
        summary.setdefault("W", {})["n%d_%s" % (nt, cap)] = p
        rows.append(r"%s & %.3f & %.1f & %.0f & %.3f & %.1f & %d/%d & %s \\" % (
            cl, np.mean([ro[s]["cost"] for s in seeds]), np.mean([ro[s]["hold"] for s in seeds]),
            np.mean([ro[s]["forced"] for s in seeds]), np.mean([vo[s]["cost"] for s in seeds]),
            np.mean([vo[s]["calls"] for s in seeds]), p["lower"], p["n"], fci(p, 4)))
    rows.append(r"\addlinespace")
(OUT / "tab_holdcap.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Escalation under limited hold capacity (sixth protocol; 20 new seeds 141--160). Holds beyond a rolling capacity of 20\%% or 10\%% of the last 1000 parts are decided on the RO point prediction (forced). RO only and VoI-R+ share the decomposed filter and the gate. Forced: forced decisions per run; calls: discretionary HF calls per run; wins: seeds on which VoI-R+ is cheaper; last column: VoI-R+ minus RO only with 95\%% paired interval.}\label{tab:holdcap}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrcl@{}}
\toprule
 & \multicolumn{3}{c}{RO only} & \multicolumn{2}{c}{VoI-R+} & & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Hold capacity & $J$ & Hold (\%%) & Forced & $J$ & Calls & Wins & VoI-R+ $-$ RO only \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))

# ------------------------------------------------------------------ X: confirmatory transport
X = [row for r in load("X_") for row in r["rows"]]
rows = []
for q in (0.005, 0.015):
    by = {(r["seed"], r["arm"]): r for r in X if r["quota"] == q}; seeds = sorted({r["seed"] for r in X})
    rows.append(r"\multicolumn{6}{@{}l}{\emph{Cap %.1f\%% of evaluated parts}} \\" % (100 * q))
    for a, al in (("static_ro", "Adaptive calibration only, RO only"), ("final_ro", "Decomposed filter, RO only"), ("final_voi", "Decomposed filter, VoI-R+")):
        v = [by[s, a] for s in seeds]
        if a == "static_ro":
            d, w = "--", "--"
        else:
            ref = "static_ro" if a == "final_ro" else "final_ro"
            p = pr([by[s, a]["cost"] for s in seeds], [by[s, ref]["cost"] for s in seeds]); d, w = fci(p), "%d/%d" % (p["lower"], p["n"])
            summary.setdefault("X", {})["%s_%g" % (a, q)] = p
        rows.append(r"%s & %.3f & %.1f & %.1f & %s & %s \\" % (al, np.mean([x["cost"] for x in v]), np.mean([x["hold"] for x in v]),
                                                            np.mean([x["calls"] for x in v]), w, d))
    rows.append(r"\addlinespace")
(OUT / "tab_transport_x.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Confirmatory replays on 12 new independently generated spinning lines (sixth protocol; lines 301--312, four per regime; cold-start surrogate, no refresh). Costs per evaluated part; holds in \%%; calls per line; wins and last column: the filter against adaptive calibration only (second row of each block) and VoI-R+ against RO-only release with the same filter (third row), with 95\%% paired intervals over lines.}\label{tab:transport}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrcl@{}}
\toprule
Policy & $J$ & Hold & Calls & Wins & Difference \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))
(HERE / "results/cie_supplement6_summary.json").write_text(json.dumps(summary, indent=1))
print("written to", OUT)
