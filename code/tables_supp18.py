"""Protocol 18 tables: measured pharmaceutical batches (main-text table tab_pharma, supplementary grid tab_pharma_grid)."""
import json, glob, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperA"))
sys.path.insert(0, str(HERE / "pharma"))
R = defaultdict(dict)
for p in glob.glob(str(HERE / "results/supp18/eval_*.json")):
    r = json.load(open(p)); R[(r["char"], r["chan"], r["k"], r["rho"], r["method"])][r["seed"]] = r["m"]
NAMES = [("none", "Adaptive calibration only"), ("global_kf", "Global Kalman offset"), ("ewma", "Threaded EWMA"),
         ("ridge", "Same-design ridge"), ("ridge_var", r"\quad with predictive variance"), ("rls", "Same-design RLS"),
         ("rls_var", r"\quad with predictive variance"), ("gbm_ent", "Gradient-boosted residual model"),
         ("filter", r"\textbf{Genealogy-conditioned filter}"), ("filter_api", r"\quad API-lot context only"),
         ("filter_exc", r"\quad excipient-lot context only")]
f = lambda x: ("$-$" if x < 0 else "$+$") + "%.3f" % abs(x)
def diff(a, b, key="cost"):
    s = sorted(set(a) & set(b)); d = np.array([a[i][key] - b[i][key] for i in s]); n = len(d)
    m = np.mean([b[i][key] for i in s])
    if n < 2:
        return d.mean(), None, None, None, n, m
    h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
    return d.mean(), d.mean() - h, d.mean() + h, int((d < 0).sum()), n, m
summ = {}
rows = []
for c, cn in (("imp", "Total impurities (upper limit)"), ("dis", "Minimum dissolution (lower limit)")):
    F = R[(c, "S", 3.0, 0.5, "filter")]; bad = np.mean([x["bad"] for x in F.values()])
    rows.append(r"\multicolumn{6}{@{}l}{\emph{%s; %.1f\%% of evaluated batches nonconforming}} \\" % (cn, bad))
    for m, nm in NAMES:
        g = R[(c, "S", 3.0, 0.5, m)]; v = list(g.values())
        J = np.mean([x["cost"] for x in v]); H = np.mean([x["hold"] for x in v]); FA = np.mean([x["FA"] for x in v]); mis = np.nanmean([x["miscov"] for x in v])
        if m == "filter":
            dd = "--"
        else:
            d, lo, hi, w, n, _ = diff(F, g); dd = "%s [%s, %s] (%d/%d)" % (f(d), f(lo), f(hi), w, n)
            summ["%s_%s" % (c, m)] = [d, lo, hi, w, n]
        rows.append(r"%s & %.3f & %.1f & %.2f & %.1f & %s \\" % (nm, J, H, FA, mis, dd))
    rows.append(r"\addlinespace")
rows = rows[:-1]
(OUT / "tab_pharma.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Release of measured tablet batches (public record of 1005 production batches with raw-material lot genealogy; protocol 18). Evaluation segment of 405 batches after a 300-batch pilot and a 300-batch tuning segment; strong virtual-metrology channel (incoming raw-material tests, in-process checks and compression features); one-sided limits at 3 scaled MAD from the pilot median per strength; 50\%% of the batches tested with a delay of 5 batches; means over 20 sampling seeds. $J$: cost per batch, holds in \%%, FA: false accepts per replay, miscoverage in \%%; filter minus method with 95\%% paired interval (wins of the filter). The two ablations use the full filter's hyper-parameters.}\label{tab:pharma}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrl@{}}
\toprule
Correction & $J$ & Hold & FA & Miscov. & Filter $-$ method (wins) \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
# supplementary grid: relative differences in every cell
def rel(a, b):
    d, lo, hi, w, n, m = diff(a, b)
    if lo is None:
        return "%+.0f" % (100 * d / m)
    sig = "$^{*}$" if (hi < 0 or lo > 0) else ""
    return "%+.0f%s (%d)" % (100 * d / m, sig, w)
g_rows = []
for c, cn in (("imp", "Impurities"), ("dis", "Dissolution")):
    for h, hn in (("S", "strong"), ("W", "weak")):
        for k in (3.0, 4.0):
            for rho in (0.2, 0.5, 1.0):
                G = lambda m: R[(c, h, k, rho, m)]; F = G("filter")
                g_rows.append(r"%s & %s & %g & %g & %.3f & %s & %s & %s & %s & %s \\" % (cn, hn, k, rho, np.mean([x["cost"] for x in F.values()]),
                              rel(F, G("none")), rel(F, G("ewma")), rel(F, G("rls_var")), rel(F, G("gbm_ent")), rel(G("filter_exc"), G("filter_api"))))
import pharma_release as P
D = P.load(); per = []
for e, en in (("api_batch", "API lot"), ("smcc_batch", "SMCC lot"), ("lactose_batch", "lactose lot"), ("starch_batch", "starch lot"), ("code", "product code")):
    n = float(np.median(np.bincount(D[e]))); per.append("%s %d lots, median %g batches, $\\rho_m(n_e-D)=%.1f$ at $\\rho_m=0.5$" % (en, D[e].max() + 1, n, 0.5 * max(n - P.DELAY, 0)))
(OUT / "tab_pharma_grid.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Measured tablet batches (protocol 18), all cells: cost of the filter per batch and relative cost differences in \%% (filter minus method, in \%% of the method's cost; seeds on which the first policy is cheaper; $^{*}$: 95\%% paired interval excludes zero; testing all batches ($\rho_m=1$) is a single replay). Last column: excipient-lot-only minus API-lot-only filter (negative: long-lived excipient context cheaper). Persistence: %s.}\label{tab:pharmagrid}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrlllll@{}}
\toprule
Characteristic & VM channel & $k$ & $\rho_m$ & Filter $J$ & vs calibration only & vs EWMA & vs RLS+var & vs GBM & Excipient vs API context \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % ("; ".join(per), "\n".join(g_rows)))
(HERE / "results/supp18_summary.json").write_text(json.dumps(summ, indent=1, default=float))
print("ok")
