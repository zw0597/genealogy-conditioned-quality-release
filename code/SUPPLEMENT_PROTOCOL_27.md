# Supplementary protocol 27 (fixed 2026-12-30, before any run below)

Purpose: compare the genealogy-conditioned filter with two context estimators that a reviewer is likely to
name as the closest alternatives, on every process with entity identifiers:

* `ctx_rw` - recursive Bayesian estimation of context states in the spirit of Tan et al. (2020, Asian J.
  Control 22, 1177-1187): a Kalman filter on the same regressors in which every state (global and entity)
  follows a random walk with one common variance per step, with one common prior variance (no type-specific
  priors, no static entity effects). Parameters: prior scale p0 and step variance q (relative to the RO
  variance s0^2 on CMP/tablets; relative to the running innovation variance on the spinning line).
* `rls_cw` - recursive least squares with block-wise (vector) forgetting: factor phi_g for the global block
  (intercept and wear slopes on CMP and the spinning line; intercept and strength offsets on the tablets)
  and phi_e for all entity blocks, gain K = P z / (1 + z'P z), P <- L^{-1/2} (P - K z'P) L^{-1/2},
  L = diag(phi), diagonal capped at p0 as for the published RLS; predictive variance added to the interval
  as for RLS with variance.

Grids (fixed now): ctx_rw q in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} x p0 in {0.5, 1, 2} on CMP/tablets (prior s.d. p0 s0,
step variance q s0^2, measurement variance the RO variance as for the filter) or p0 in {1, 10, 100} on the spinning
line (prior variance p0 s2, step variance q s2, measurement variance s2, with s2 the running innovation variance
smoothed with factor 0.995 as for the published RLS); rls_cw phi_g in {0.99, 0.995, 0.998, 0.999} x phi_e in {0.999, 0.9995, 1.0}
x p0 in {0.1, 1, 10} (CMP/tablets) or {1, 10, 100} (spinning line, as protocol 8).

Tuning exactly as for the existing baselines: CMP and tablets by the mean predictive log density on the
tuning segment with every unit measured (protocols 14, 15a, 18, per characteristic and channel); spinning
line by the mean predictive log density over development seeds 11-14 (protocol 8), with the predictive
variance of the new estimators included in the interval during tuning as during evaluation.

Evaluation (all settings, seeds and segments of the original protocols; nothing of the published filter
changes; its stored runs are the comparison):
* Spinning line: released plant seeds 101-120 (primary); misspecified plants Mall and M4, seeds 121-128.
  Comparison runs: U_M0_final / U_Mall_final / U_M4_final of protocol 6.
* CMP process VM (protocol 14): k in {3, 4}, rho_m = 0.2, seeds 1-20 (primary: k = 3).
* CMP usage-aware VM (protocol 15a): k = 3, rho_m = 0.2, seeds 1-20.
* Tablets (protocol 18): both characteristics, channels S and W, k in {3, 4}, rho_m in {0.2, 0.5}, seeds 1-20
  (primary: strong channel, k = 3, rho_m = 0.5, both characteristics).

Primary comparisons: filter minus ctx_rw and filter minus rls_cw in cost per unit, paired over seeds, 95%
t-interval, on the spinning line (M0), CMP process VM (k = 3), CMP usage-aware VM and the two tablet primary
cells (10 comparisons: five settings x two estimators; Holm adjustment over these 10 reported alongside;
the first version of this file said '8', a counting error corrected before any result was summarised). All results are reported,
whichever direction they take. Driver `cie_supplement27.py`, module `ctx_baselines.py`, outputs
`results/supp27/`, summary `results/supp27_summary.json`.
