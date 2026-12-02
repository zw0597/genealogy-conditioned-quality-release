"""Tables for SUPPLEMENT_PROTOCOL_8.md (paper A), merged with the protocol-6 tables.
Run from code/ after tables_supp6.py; output to $TAB_OUT (default ../../../paperA)."""
import json
from collections import defaultdict
from pathlib import Path
import os

import numpy as np

from tables_supp6 import pr, fci, OUT, HERE

S6, S8, S11 = HERE / "results/supp6", HERE / "results/supp8", HERE / "results/supp11"
summary = {}


def load(d, prefix):
    return [json.loads(p.read_text()) for p in sorted(d.glob(prefix + "*.json"))]


# ------------------------------------------------------------------ U + U8
U = defaultdict(dict)
for r in load(S6, "U_") + load(S8, "U8_") + load(S11, "U11_"):
    U[(r["plant"], r["variant"])][r["seed"]] = r["m"]
par = {r["variant"]: r["par"] for r in load(S8, "U8_M0")}
lab = {"static_aci": "Adaptive calibration only", "global_kf": "Global KF (tuned)", "ewma": "Threaded EWMA (tuned)",
       "ridge": "Ridge effects model (tuned)", "ridge_slope": "Same-design ridge (tuned)", "rls": "Same-design RLS with forgetting (tuned)",
       "ridge_slope_var": r"\quad with predictive variance", "rls_var": r"\quad with predictive variance",
       "contextual_kf": "Contextual KF", "final": r"\textbf{Decomposed contextual filter}"}
rows = []
for pl, title in (("M0", "Released testbed plant, seeds 101--120"), ("Mall", "Interaction, drift and nonlinear wear, seeds 121--128"),
                  ("M4", "Non-additive discrepancy, seeds 121--128")):
    rows.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % title)
    seeds = sorted(U[(pl, "final")])
    for v in ("static_aci", "global_kf", "ewma", "ridge", "ridge_slope", "ridge_slope_var", "rls", "rls_var", "contextual_kf", "final"):
        if (pl, v) not in U:
            continue
        d = U[(pl, v)]; assert sorted(d) == seeds, (pl, v)
        p = None if v == "final" else pr([U[(pl, "final")][s]["cost"] for s in seeds], [d[s]["cost"] for s in seeds])
        summary.setdefault("U", {}).setdefault(pl, {})[v] = dict(cost=float(np.mean([d[s]["cost"] for s in seeds])), vs=p,
                                                                FA=int(sum(d[s]["FA"] for s in seeds)))
        rows.append(r"%s & %.3f & %.1f & %d & %.2f & %s & %s \\" % (
            lab[v], np.mean([d[s]["cost"] for s in seeds]), np.mean([d[s]["hold"] for s in seeds]), sum(d[s]["FA"] for s in seeds),
            np.mean([d[s]["miscov_ro"] for s in seeds]), "--" if p is None else "%d/%d" % (p["lower"], p["n"]),
            "--" if p is None else "%s (%+.0f\\%%)" % (fci(p), p["pct"])))
    rows.append(r"\addlinespace")
(OUT / "tab_baselines.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Discrepancy filter against industrial and same-design baselines on fresh seeds (200 HF training runs, VoI-R+, $b=5\%%$, no refresh). Threaded EWMA: global plus tool, lot, lathe and lubricant offsets; ridge effects model: intercept, common wear slope and entity indicators; same-design ridge and RLS: exactly the regressors of the filter, including one wear slope per tool, refitted every 200 residuals (ridge) or updated recursively with exponential forgetting (RLS); with predictive variance: the variance of their correction is added to the RO interval like the state variance of the filter. All baselines were tuned by predictive likelihood on seeds 11--14 (selected: same-design ridge penalty %g, RLS forgetting %g with prior variance %g), the process noise of the global KF likewise. FA summed over seeds; miscoverage of the RO calibrator (target 2.5\%%); wins: seeds on which the decomposed filter is cheaper; last column: its cost minus that of the baseline with 95\%% paired interval and relative change.}\label{tab:baselines}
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
""" % (par["ridge_slope"], par["rls"][0], par["rls"][1], "\n".join(rows[:-1])))

# ------------------------------------------------------------------ X + X8
X = [row for r in load(S6, "X_") + load(S8, "X8_") for row in r["rows"]]
X11 = {row["seed"]: row for r in load(S11, "X11_") for row in r["rows"]}
rows = []
by = {(r["seed"], r["arm"]): r for r in X if r["quota"] == 0.005}; seeds = sorted({r["seed"] for r in X})
for sd_, row in X11.items():
    by[(sd_, "rls_var_ro")] = row
for sd_ in seeds:
    for q in (0.005, 0.015):
        by[(sd_, "final_voi_%g" % q)] = [r for r in X if r["quota"] == q and r["seed"] == sd_ and r["arm"] == "final_voi"][0]
rows.append(r"\multicolumn{6}{@{}l}{\emph{RO-only release (identical under both caps)}} \\")
for a, al, ref in (("static_ro", "Adaptive calibration only", None), ("ridge_slope_ro", "Same-design ridge", None),
                   ("rls_ro", "Same-design RLS", None), ("rls_var_ro", r"\quad with predictive variance", None),
                   ("final_ro", r"\textbf{Decomposed filter}", "static_ro"),
                   ("final_voi_0.005", r"\addlinespace\multicolumn{6}{@{}l}{\emph{Decomposed filter with VoI-R+}} \\ cap 0.5\% of evaluated parts", "final_ro"),
                   ("final_voi_0.015", "cap 1.5\\% of evaluated parts", "final_ro")):
    v = [by[s_, a] for s_ in seeds]
    if a in ("ridge_slope_ro", "rls_ro", "rls_var_ro"):
        p = pr([by[s_, "final_ro"]["cost"] for s_ in seeds], [by[s_, a]["cost"] for s_ in seeds]); d, w = fci(p), "%d/%d" % (p["lower"], p["n"])
        summary.setdefault("X", {})["final_ro_vs_%s" % a] = p
    elif ref is None:
        d, w = "--", "--"
    else:
        p = pr([by[s_, a]["cost"] for s_ in seeds], [by[s_, ref]["cost"] for s_ in seeds]); d, w = fci(p), "%d/%d" % (p["lower"], p["n"])
        summary.setdefault("X", {})[a] = p
    rows.append(r"%s & %.3f & %.1f & %.1f & %s & %s \\" % (al, np.mean([x["cost"] for x in v]), np.mean([x["hold"] for x in v]),
                                                        np.mean([x.get("calls", 0) for x in v]), w, d))
rows.append(r"\addlinespace")
(OUT / "tab_transport_x.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Confirmatory replays on 12 new independently generated spinning lines (lines 301--312, four per regime; cold-start surrogate, no refresh). Costs per evaluated part; holds in \%%; calls per line. Wins and last column, with 95\%% paired intervals over lines: for the same-design baselines, the decomposed filter minus the baseline; for the filter, the filter minus adaptive calibration only; for VoI-R+, VoI-R+ minus RO-only release with the same filter.}\label{tab:transport}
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

# ------------------------------------------------------------------ post hoc: gates under mis-stated c_FA
V = defaultdict(dict)
for r in load(S6, "V_"):
    V[(r["nt"], r["c_fa"], r["gate"])][r["seed"]] = r["m"]


def cost(m, c):
    return (c * m["FA"] + 5 * m["FR"] + 1.5 * m["hold"] * m["n"] / 100 + 0.3 * (m["calls"] + m["audits"])) / m["n"]


rows = []
for nt, title in ((40, "Immature surrogate (40 runs)"), (200, "Mature surrogate (200 runs)")):
    rows.append(r"\multicolumn{10}{@{}l}{\emph{%s}} \\" % title)
    for d in (15, 50, 150):
        cells = []
        for g in ("fixed", "cost_alpha", "bayes"):
            for t in (15, 50, 150):
                x = float(np.mean([cost(V[(nt, d, g)][s], t) for s in V[(nt, d, g)]]))
                cells.append(x); summary.setdefault("costmis", {})["n%d_d%d_%s_t%d" % (nt, d, g, t)] = x
        rows.append(("%d & " % d) + " & ".join(("\\textit{%.3f}" if (k % 3) == (0, 1, 2)[(15, 50, 150).index(d)] else "%.3f") % c
                                                for k, c in enumerate(cells)) + r" \\")
    rows.append(r"\addlinespace")
(OUT / "tab_costmis.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Post-hoc rescoring (not pre-specified) of the cost-aware gate comparison of the main paper (sixth protocol) under a mis-stated false-accept cost. Each run was optimised with the design $c_{FA}$ (rows) and is rescored with the true $c_{FA}$ (columns) from its recorded counts of false accepts, false rejects, holds and HF evaluations; no new runs. Means over seeds 131--138; italics: correctly stated cost.}\label{tab:costmis}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Fixed $\alpha$} & \multicolumn{3}{c}{Cost-derived $\alpha$} & \multicolumn{3}{c}{Bayes-risk rule} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Design $c_{FA}$ & 15 & 50 & 150 & 15 & 50 & 150 & 15 & 50 & 150 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows[:-1]))
(HERE / "results/cie_supplement8_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "costmis"}, indent=0)[:3000])


# ------------------------------------------------------------------ protocol 11: cost-escape frontier at c_FA = 50
VV = defaultdict(dict)
for r in load(S6, "V_") + load(S11, "V11_"):
    VV[(r["nt"], r["c_fa"], r["gate"])][r["seed"]] = r["m"]
rows = []
for nt, title in ((40, "Immature surrogate (40 runs)"), (200, "Mature surrogate (200 runs)")):
    rows.append(r"\multicolumn{5}{@{}l}{\emph{%s}} \\" % title)
    for fa, g, lab_ in ((50, "fixed", r"Calibrated gate, fixed $\alpha$"), (50, "cost_alpha", r"Calibrated gate, cost-derived $\alpha$"),
                        (15, "bayes", "Bayes-risk rule, design $c_{FA}=15$"), (50, "bayes", "Bayes-risk rule, design $c_{FA}=50$"),
                        (150, "bayes", "Bayes-risk rule, design $c_{FA}=150$"), (500, "bayes", "Bayes-risk rule, design $c_{FA}=500$"),
                        (1500, "bayes", "Bayes-risk rule, design $c_{FA}=1500$")):
        d = VV[(nt, fa, g)]; sd = sorted(d)
        acc = np.mean([d[k]["acc"] for k in sd]) / 100 * np.mean([d[k]["n"] for k in sd])
        ppm = 1e6 * sum(d[k]["FA"] for k in sd) / (acc * len(sd))
        J = float(np.mean([cost(d[k], 50) for k in sd]))
        from scipy.stats import chi2
        nfa = int(sum(d[k]["FA"] for k in sd)); expo = acc * len(sd)
        lo = 0.0 if nfa == 0 else chi2.ppf(0.025, 2 * nfa) / 2; hi = chi2.ppf(0.975, 2 * nfa + 2) / 2
        summary.setdefault("frontier", {})["n%d_%s_%d" % (nt, g, fa)] = dict(J=J, ppm=ppm, FA=nfa, ppm_ci=[1e6 * lo / expo, 1e6 * hi / expo])
        rows.append(r"%s & %.3f & %d & %.0f [%.0f, %.0f] & %.1f \\" % (lab_, J, nfa, ppm, 1e6 * lo / expo, 1e6 * hi / expo, np.mean([d[k]["hold"] for k in sd])))
    rows.append(r"\addlinespace")
(OUT / "tab_frontier.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Cost--escape frontier (seeds 131--138). Bayes-risk rules optimised with an inflated design $c_{FA}$ trade cost for fewer escapes; all policies are scored with the default costs ($c_{FA}=50$). $J$: cost per part; FA: false accepts over eight seeds; ppm: false accepts per million accepted parts with exact Poisson 95\%% interval.}\label{tab:frontier}
\footnotesize
\begin{tabular}{@{}lrrlr@{}}
\toprule
Policy & $J$ & FA & ppm & Hold (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows[:-1]))
(HERE / "results/cie_supplement8_summary.json").write_text(json.dumps(summary, indent=1))
