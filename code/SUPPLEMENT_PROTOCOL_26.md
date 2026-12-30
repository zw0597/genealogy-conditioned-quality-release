# Supplementary protocol 26 (fixed 2026-12-30, before any rescoring below)

Purpose: test whether the conclusions on the measured records depend on the assumed cost weights
(c_FA = 50, c_FR = 5, c_H = 1.5). The spinning-line runs were rescored in the same way earlier
(costsens_rescoring.json); the measured records had not been rescored.

Basis: the stored per-run outputs of protocols 14 (CMP, process-signal VM), 15a (CMP, usage-aware VM)
and 18 (tablet batches). The calibrated gate decides from the predictive distribution and the
conformal threshold only, so its accept/reject/hold decisions do not depend on the cost weights, and
rescoring the stored counts (false accepts, false rejects, holds per evaluated unit) is exact for the
configurations as run. The correction hyper-parameters stay as tuned in the original protocols (post hoc;
a re-tuning under each cost combination is not done).

Cost grid (27 combinations, as for the spinning line): c_FA in {15, 50, 150}, c_FR in {2, 5, 10},
c_H in {0.5, 1.5, 3}.

Comparisons (filter minus method, paired over the 20 sampling seeds):
* CMP, process VM, k = 3, rho_m = 0.2 (protocol 14): vs threaded EWMA, vs RLS with predictive variance,
  vs calibration only.
* CMP, usage-aware VM, k = 3, rho_m = 0.2 (protocol 15a): vs RLS with predictive variance, vs calibration only.
* Tablets, strong channel, k = 3, rho_m = 0.5, dissolution and impurities (protocol 18 primary cells):
  vs calibration only, vs threaded EWMA, vs RLS with predictive variance.

Reported per comparison: over the 27 combinations, the range of the relative difference (in % of the
method's mean cost), the number of combinations with the filter cheaper on average, and the number in
which the 95% paired t-interval excludes zero in either direction. Status: post hoc sensitivity analysis.
All results are reported. Driver: `cie_supplement26.py`; output `results/supp26_summary.json`.
