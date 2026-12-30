# Supplementary protocol 25 (fixed 2026-12-30, before any run)

Purpose: examine (i) the delayed-measurement approximation of the filter update
(Eq. 5 of the manuscript), (ii) the audit frequency needed to separate plant–HF mismatch from HF–RO bias,
and (iii) robustness of the Gaussian filter to heavy-tailed residuals and abrupt shifts.

All runs use the released spinning line (`data/line_base.pkl`), the mature surrogate (200 HF snapshots),
the event-based simulator with the settings of protocol 6 (`gq_supplement6.BASE`), default costs
(c_FA = 50, c_FR = 5, c_H = 1.5, c_HF = 0.3) and **fresh seeds 161–168** (never used before).
Driver: `gq_supplement25.py`; summary: `gq_supplement25_summary.py`; outputs `results/supp25/`.

## Part D — measurement delay × common drift (delayed-update approximation)

* Plants: released plant plus a common AR(1) drift added to every characteristic (standardised to unit
  marginal s.d. and scaled by s_tool = [0.0045 mm, 0.00046, 0.111 g mm], the s.d. of the tool-level
  discrepancy, as in protocol 4):
  `none` (no added drift), `slow` (phi = 0.999, 0.5 s_tool; = scenario M2 of protocol 4),
  `fast` (phi = 0.99, 0.5 s_tool), `fast_strong` (phi = 0.99, 1.0 s_tool).
* Delay D ∈ {10, 40, 100, 200} parts (40 is the default).
* Arms:
  - `approx`: the published filter, which assimilates a delayed result into the current state
    (the standard update, Eq. 5 of the manuscript; the random-walk prediction step is applied once per assimilated observation);
  - `lag`: delay-aware update. With n_lag the number of prediction steps between the release of the
    measured part and the assimilation of its result and Q_lag = n_lag·Q, the update uses
    S = χᵀ(P⁻ − Q_lag)χ + R, K = (P⁻ − Q_lag)χ / S, P ← P⁻ − K χᵀ(P⁻ − Q_lag),
    which is exact for a random walk without intervening observations (the result refers to the state at
    production time). If P⁻ − Q_lag has a non-positive diagonal entry on a drifting component, or
    S ≤ R, the update falls back to variance inflation S = χᵀP⁻χ + R + χᵀQ_lagχ, K = P⁻χ/S.
* Metrics: cost per part J, false accepts, hold rate, RO miscoverage (as in earlier protocols).
* Primary comparison: `lag` − `approx` in J, paired over seeds, per (drift, D) cell, 95% t-interval.
  Secondary: degradation of `approx` with D relative to D = 10 within each drift level.
* Decision rule fixed in advance: the approximation is called adequate in a cell if the 95% interval of
  `lag` − `approx` contains 0 or favours `approx`; otherwise the delay-aware update is reported as
  needed for that cell.

## Part A — audit frequency (identifiability in finite samples)

* Released plant (no added drift), D = 40, filter with decomposition.
* Audit share rho_a ∈ {0, 0.001, 0.005, 0.02} (0.005 is the default).
* Metrics: J, false accepts, hold rate, and the mean absolute error of the HF–RO bias estimate
  against the rolling (600 parts) mean of f_H − f_R over the evaluated parts.

## Part H — heavy tails and abrupt shifts (Gaussian-assumption robustness)

* Perturbations added to the released plant (seed-specific generator [seed, 2525]):
  `heavy`: Student-t (3 d.o.f.) part-level noise scaled to s.d. 0.5 s_tool per characteristic;
  `steps`: six abrupt common shifts at uniformly random parts, each a new piecewise-constant offset
  N(0, (1.5 s_tool)²) per characteristic that persists until the next shift (maintenance or
  recalibration events not recorded in the genealogy).
* Arms: `final` (published filter), `rls_var` (same-design RLS with forgetting and predictive variance,
  tuned as in protocol 8), `static_aci` (adaptive calibration only).
* Primary comparison: `final` − `rls_var` and `final` − `static_aci` in J, paired over seeds.

All results are reported, whichever direction they take. No parameter of the published filter is changed.
