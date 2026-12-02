# Fourteenth pre-specified protocol (paper A): real-data test of the genealogy-conditioned filter
# on the public PHM 2016 CMP data

Fixed on 2026-11-25 before any method was run on these data; only the data structure was
inspected (entity counts, usage-counter resets, regime means). Motivation (editor-style
reviews): the filter had not been tested on measured data with entity identifiers and wear
counters. All results are reported. Code `cmp/cmp_release.py`, driver `cie_supplement14.py`,
outputs `results/supp14/`.

## Data
PHM Society 2016 Data Challenge, chemical-mechanical planarization (public mirror
github.com/akangel0307/PHM-Data-Challenge): training and test wafers with released answers
(2437 wafer-stage records over 65 days; the validation time series are absent from the
mirror). Per-wafer table built by `cmp/build_table.py` (process means and maxima, usage
counters at the start of polishing). Characteristic: AVG_REMOVAL_RATE (MRR). Records with
MRR >= 300 (4 recorded outliers) are excluded. Order: start timestamp.

## Release problem
- Regime: chambers 1-3 and 4-6 (different MRR levels), treated like recipes.
- Specification per regime: centre = median MRR of the pilot wafers of the regime, half-width
  = k x 1.4826 x MAD of those wafers, k in {3, 4}.
- Pilot (commissioning): first 400 wafers, all measured. Tuning segment: wafers 400-899.
  Evaluation segment: wafers 900-end.
- RO (virtual-metrology) channel: gradient-boosted regressors (300 trees, depth 3) on the
  process signals (pressure, slurry-flow and rotation means and maxima) and the regime
  indicator, trained on the pilot wafers; predictive s.d. per regime from 5-fold out-of-fold
  residuals. Stage, chamber, consumable instances and usage counters are context, not RO inputs.
- Gauging: each later wafer is measured with probability rho_m in {0.2, 1}, result available
  10 wafers later. Gate: interval mu +/- q s, adaptive conformal calibration (target 5%,
  window 800, step 0.005) on delayed scores; accept/reject/hold; costs c_FA = 50, c_FR = 5,
  c_H = 1.5.

## Context (genealogy) and corrections
Entities: stage (2), chamber (6), dresser instance, head-kit instance (membrane/backing-film/
sheet changes) and polishing-table cycle (usage resets), per stage. Wear covariates: dresser,
membrane and polishing-table usage (scaled to [0, 1]).
Methods: (1) adaptive calibration only; (2) global Kalman offset; (3) threaded EWMA (global
plus offsets of every entity); (4) same-design ridge random effects (refit every 50 residuals
on the last 1000) without and (5) with predictive variance; (6) RLS with forgetting on the same
regressors without and (7) with predictive variance; (8) the genealogy-conditioned filter
(random-walk global offset and wear slopes, static entity effects, per-dresser wear slope,
state uncertainty propagated into the interval).
Tuning (all methods alike): hyper-parameters selected by mean log predictive density of the
measured wafers of the tuning segment (rho_m = 1): EWMA (lam_g, lam_e) in {(0.005,0.02),
(0.01,0.05),(0.02,0.1),(0.05,0.2),(0.1,0.4)}; ridge penalty in {0.1,0.3,1,3,10,30}; RLS
phi in {0.98,0.99,0.995,0.999,1} x p0 in {0.1,1,10}; global KF process-noise scale in
{0.5,1,2,5,10}; filter prior scale in {0.5,0.71,1,1.41,2} x process-noise scale in {0.5,1,2}.

## Evaluation and reporting
Evaluation segment only. rho_m = 0.2: 20 gauge-sampling seeds (1-20), paired differences with
95% t-intervals and wins; rho_m = 1: one deterministic replay, with a moving-block bootstrap
over the evaluation segment (blocks of 100 wafers, 2000 resamples) for the paired cost
difference. Primary: filter minus RLS with variance and filter minus threaded EWMA at k = 3,
rho_m = 0.2. Also reported: cost, holds, false accepts, false rejects, empirical miscoverage.
