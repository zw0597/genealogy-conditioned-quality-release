"""Protocol 25 table (tab_delay.tex) from results/cie_supplement25_summary.json. TAB_OUT sets the output directory."""
import json, os
from pathlib import Path
import numpy as np

S = json.loads(Path("results/cie_supplement25_summary.json").read_text())
OUT = Path(os.environ.get("TAB_OUT", "tables_tex"))
NAME = {"none": "none", "slow": "slow (0.999, 0.5)", "fast": "fast (0.99, 0.5)", "fast_strong": "fast, strong (0.99, 1.0)"}


def f(x, d=4):
    return ("$-$" if x < 0 else "$+$") + ("%." + str(d) + "f") % abs(x)


def ci(c, d=4):
    return "%s [%s, %s]" % (f(c["mean"], d), f(c["lo"], d), f(c["hi"], d))


L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Confirmatory. Delayed feedback, audit frequency and non-Gaussian disturbances on the released spinning plant (protocol 25, fresh seeds 161--168, mature surrogate). "
     r"(a) Common AR(1) drift (coefficient, marginal s.d.\ in units of the tool-level discrepancy) and gauge delay $D$: cost per part $J$ of the published update (\cref{eq:kf}), "
     r"difference of the delay-aware update with 95\% paired interval and wins, false accepts (sums over seeds), RO miscoverage (target 2.5\%) and the cost increase relative to $D=10$. "
     r"(b) Audit share $\rho_a$: audits per run, $J$, difference to the default $\rho_a=0.5\%$, and mean absolute error of the HF--RO bias estimate in units of the tool-level discrepancy (mean over characteristics). "
     r"(c) Heavy-tailed part-level variation (Student-$t$, 3 d.o.f.) and six abrupt common shifts: filter against RLS with predictive variance (RLS+var) and calibration only.}\label{tab:delay}",
     r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabular}{@{}llrlrrr@{}}", r"\toprule",
     r"\multicolumn{7}{@{}l}{\emph{(a) Drift and delay}}\\",
     r"Drift & $D$ & $J$ & Delay-aware $-$ published (wins) & FA & Miscov.\ (\%) & $J-J_{D=10}$ \\", r"\midrule"]
prev = None
for r in S["D"]:
    lab = NAME[r["drift"]] if r["drift"] != prev else ""
    if prev is not None and r["drift"] != prev:
        L.append(r"\addlinespace")
    prev = r["drift"]
    L.append("%s & %d & %.3f & %s (%d/8) & %d / %d & %.2f & %s \\\\" % (
        lab, r["delay"], r["J_approx"], ci(r["lag_minus_approx"]), r["wins_lag"], r["FA_approx"], r["FA_lag"],
        r["miscov_approx"], "--" if r["delay"] == 10 else f(r["vs_D10"]["mean"], 3)))
L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{(b) Audit frequency (no added drift, $D=40$)}}\\",
      r"$\rho_a$ (\%) & Audits & $J$ & Difference to $\rho_a=0.5\%$ & FA & & Bias error \\", r"\midrule"]
for r in S["A"]:
    L.append("%.1f & %.0f & %.3f & %s & %d & & %.2f \\\\" % (100 * r["audit"], r["n_audit"], r["J"],
             "--" if r["audit"] == 0.005 else ci(r["vs_default"]), r["FA"], float(np.mean(r["eps_mae_rel"]))))
L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{(c) Non-Gaussian disturbances ($D=40$); $J$ and FA: filter / RLS+var / calibration only}}\\",
      r"Disturbance & & $J$ & Filter $-$ RLS+var (wins) & FA & Miscov.\ (\%) & Filter $-$ calibration \\", r"\midrule"]
for r in S["H"]:
    L.append("%s & & %.3f / %.3f / %.3f & %s (%d/8) & %d / %d / %d & %.2f & %s \\\\" % (
        {"heavy": "heavy tails", "steps": "abrupt shifts"}[r["kind"]], r["J_final"], r["J_rls_var"], r["J_static_aci"],
        ci(r["final_minus_rls_var"], 3), r["wins_vs_rls_var"], r["FA_final"], r["FA_rls_var"], r["FA_static_aci"],
        r["miscov_final"], ci(r["final_minus_static_aci"], 3)))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tab_delay.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
