# Eighth pre-specified protocol (paper A): baselines with the filter's own design

Fixed on 2026-11-25 before any run below (a smoke test on development parts 0-800 only checked
that the two estimators run). Motivation (fourth independent review of paper A): the run-to-run
EWMA and ridge baselines of protocol 6 had a common wear slope and tool offsets, whereas the
plant draws a wear gain per tool and the filter has one wear-slope state per tool, so the
protocol-6 comparison partly measured model structure. All results are reported. Driver
`cie_supplement8.py`, outputs `results/supp8/`. Settings as in protocol 6 (budget 5%,
default costs, no refresh, VoI-R with value-weighted admission).

## Baselines (baselines_corr.py)
- Same-design ridge: intercept, global wear slope, per-tool wear slopes, lathe, lot and
  lubricant indicators (exactly the regressors of the filter), ridge penalty on all but the
  intercept and global slope, refitted every 200 residuals on the last 3000.
- Forgetting RLS: recursive least squares with exponential forgetting on the same regressors
  (adaptive run-to-run regression), prior covariance p0, diagonal capped at p0.
Both provide a point correction only (no correction variance), as the protocol-6 baselines.

## T8. Tuning on development seeds 11-14 (mature surrogate), by mean log predictive density
Ridge penalty in {0.1, 0.3, 1, 3, 10, 30}; RLS phi in {0.99, 0.995, 0.998, 0.999, 1.0} x
p0 in {1, 10, 100}.

## U8. Fresh seeds, paired with the protocol-6 runs of the decomposed filter
Seeds 101-120 (released plant) and 121-128 with plants Mall and M4 (protocol 6).
Primary: filter minus each new baseline, 95% paired t interval, wins.

## X8. New lines 301-312 (protocol 6 X), RO-only release
Arms: same-design ridge and forgetting RLS, RO-only, caps 0.5% and 1.5%; paired with the
protocol-6 RO-only arm of the decomposed filter on the same lines.

## Post-hoc analysis (not pre-specified; reported as exploratory)
Robustness of the gates of protocol 6 V to a mis-stated false-accept cost: every run of V,
designed with c_FA in {15, 50, 150}, is rescored with each true c_FA in {15, 50, 150} from its
recorded counts of false accepts, false rejects, holds and HF evaluations (no new runs).
