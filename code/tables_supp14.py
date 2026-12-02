"""Summary and table for SUPPLEMENT_PROTOCOL_14.md (CMP real-data study). Run from code/; TAB_OUT default ../../../paperA."""
import json, os
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent; S = HERE / "results/supp14"
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
M = [("none", "Adaptive calibration only"), ("global_kf", "Global Kalman offset"), ("ewma", "Threaded EWMA"),
     ("ridge", "Same-design ridge"), ("ridge_var", r"\quad with predictive variance"), ("rls", "Same-design RLS"),
     ("rls_var", r"\quad with predictive variance"), ("filter", r"\textbf{Genealogy-conditioned filter}")]
R = {}
for p in S.glob("eval_*.json"):
    r = json.loads(p.read_text()); R[(r["method"], r["k"], r["rho"], r["seed"])] = r["m"]


def paired(a, b):
    d = np.array(a) - np.array(b); m = d.mean(); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(delta=float(m), ci=[float(m - h), float(m + h)], wins=int((d < 0).sum()), n=len(d), pct=float(100 * m / np.mean(b)))


def boot(ci_a, ci_b, B=2000, L=100, seed=0):
    d = np.array(ci_a) - np.array(ci_b); n = len(d); rng = np.random.default_rng(seed); nb = int(np.ceil(n / L)); out = []
    for _ in range(B):
        st = rng.integers(0, n - L + 1, nb); idx = np.concatenate([np.arange(s, s + L) for s in st])[:n]; out.append(d[idx].mean())
    return dict(delta=float(d.mean()), ci=[float(np.quantile(out, .025)), float(np.quantile(out, .975))])


summ = {"tuned": json.loads((S / "tuned.json").read_text())}; rows = []
for k in (3.0, 4.0):
    seeds = range(1, 21)
    f02 = [R[("filter", k, 0.2, s)]["cost"] for s in seeds]; f1 = R[("filter", k, 1.0, 0)]
    nb = np.mean([R[("filter", k, 0.2, s)]["bad"] for s in seeds])
    rows.append(r"\multicolumn{8}{@{}l}{\emph{Specification $\pm%g$ scaled MAD (%.1f\%% of evaluated wafers nonconforming)}} \\" % (k, nb))
    for m, lab in M:
        c02 = [R[(m, k, 0.2, s)]["cost"] for s in seeds]; r1 = R[(m, k, 1.0, 0)]
        p = None if m == "filter" else paired(f02, c02)
        bt = None if m == "filter" else boot(f1["cost_i"], r1["cost_i"])
        summ.setdefault(str(k), {})[m] = dict(cost02=float(np.mean(c02)), FA02=float(np.mean([R[(m, k, 0.2, s)]["FA"] for s in seeds])),
                                              hold02=float(np.mean([R[(m, k, 0.2, s)]["hold"] for s in seeds])),
                                              mis02=float(np.mean([R[(m, k, 0.2, s)]["miscov"] for s in seeds])),
                                              cost1=r1["cost"], FA1=r1["FA"], hold1=r1["hold"], vs02=p, vs1=bt)
        fmt = lambda x: ("%+.3f [%+.3f, %+.3f]" % (x["delta"], x["ci"][0], x["ci"][1])).replace("+", "$+$").replace("-", "$-$")
        rows.append(r"%s & %.3f & %.1f & %.1f & %.1f & %s & %.3f & %s \\" % (
            lab, np.mean(c02), np.mean([R[(m, k, 0.2, s)]["hold"] for s in seeds]), np.mean([R[(m, k, 0.2, s)]["FA"] for s in seeds]),
            np.mean([R[(m, k, 0.2, s)]["miscov"] for s in seeds]),
            "--" if p is None else "%s (%d/20)" % (fmt(p), p["wins"]), r1["cost"], "--" if bt is None else fmt(bt)))
    rows.append(r"\addlinespace")
(OUT / "tab_cmp.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Release of measured CMP wafers (public PHM 2016 data; evaluation segment of %d wafers after a 400-wafer pilot and a 500-wafer tuning segment; all methods tuned alike on the tuning segment). Left: 20\%% of the wafers gauged with a delay of 10 wafers, means over 20 sampling seeds; $J$: cost per wafer, holds in \%%, FA: false accepts per replay, miscoverage of the calibrated interval in \%% (target 5\%%); filter minus method with 95\%% paired interval (wins of the filter). Right: every wafer gauged; $J$ and filter minus method with a moving-block bootstrap interval (blocks of 100 wafers).}\label{tab:cmp}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrlrl@{}}
\toprule
 & \multicolumn{5}{c}{20\%% gauged} & \multicolumn{2}{c}{all gauged} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
Correction & $J$ & Hold & FA & Miscov. & Filter $-$ method (wins) & $J$ & Filter $-$ method \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (R[("filter", 3.0, 1.0, 0)]["n"], "\n".join(rows[:-1])))
(HERE / "results/cie_supplement14_summary.json").write_text(json.dumps(summ, indent=1))
for k in ("3.0", "4.0"):
    print("k", k)
    for m, _ in M:
        x = summ[k][m]; print("  %-10s J02 %.3f hold %.1f FA %.1f mis %.1f | J1 %.3f | vs02 %s | vs1 %s" % (m, x["cost02"], x["hold02"], x["FA02"], x["mis02"], x["cost1"],
              None if x["vs02"] is None else (round(x["vs02"]["delta"], 3), [round(v, 3) for v in x["vs02"]["ci"]], x["vs02"]["wins"], round(x["vs02"]["pct"])),
              None if x["vs1"] is None else (round(x["vs1"]["delta"], 3), [round(v, 3) for v in x["vs1"]["ci"]])))
