# Eighteenth pre-specified protocol (paper A): measured pharmaceutical batches with long-lived raw-material lots

Fixed on 2026-11-26 before any release method, VM channel or correction was run on these data.
What had been looked at before fixing: column names, row order, strength counts per segment, numbers
of distinct raw-material lots and batches per lot, and an exploratory one-way variance share of several
quality results by lot type on the whole record (API lots: dissolution 0.46, total impurities 0.79,
against a permutation null of 0.23; excipient lots 0.08-0.19 against 0.02). This inspection motivated
the choice of data set and is disclosed. Motivation: the CMP record had short-lived dominant entities;
this record has long-lived excipient lots and short-lived API lots in one stream. Code `pharma/pharma_release.py`,
driver `cie_supplement18.py`, outputs `results/supp18/`.

## Data
Zagar & Mihelic (2022), Sci. Data 9:99, figshare collection 10.6084/m9.figshare.c.5645578 (CC BY 4.0):
1005 production batches of a film-coated, directly compressed cholesterol-lowering tablet (Nov 2018 -
Apr 2021), 4 strengths, 25 product codes. Files Laboratory.csv (genealogy: API code and lot, SMCC, lactose
and starch lots; incoming raw-material tests; in-process tablet-core checks; final quality results)
and Process.csv (features of the compression time series). Order: row order (chronological by start month).

## Release problem (real-time release testing analogue)
- Characteristics (both primary, analysed separately): total impurities (upper limit) and minimum
  dissolution (lower limit). One-sided specification per strength: pilot median +/- k x 1.4826 x MAD of
  the pilot batches of that strength (+ for impurities, - for dissolution), k in {3, 4}. The real limits are
  not published and every batch met them; the limits are therefore pilot-defined, as for TubeBEND/RDDAC.
- Pilot: first 300 batches, all tested. Tuning segment: batches 300-599. Evaluation: batches 600-1004.
- RO (virtual-metrology) channel: gradient-boosted regressors (300 trees, depth 3, lr 0.05, subsample 0.8)
  trained on the pilot batches; predictive s.d. per strength from 5-fold out-of-fold residuals (pooled if a
  strength has fewer than 10 pilot batches). Two channels, both pre-specified:
  (S) strong: incoming raw-material test results (api_*, smcc_*, lactose_*, starch_*), tablet-core
  in-process checks (tbl_*), Process.csv features (excluding the quality columns), strength and batch size;
  (W) weak: the same without the incoming raw-material test results. Primary: (S).
  Missing values are filled with the pilot median. Film-coated results (fct_*), yields and the other final
  quality results are not inputs.
- Testing (feedback): each later batch is end-product tested with probability rho_m in {0.2, 0.5, 1};
  results arrive D = 5 batches later. Gate: interval mu +/- q s, adaptive conformal calibration (target 5%,
  window 300, step 0.005); accept / reject / hold; costs c_FA = 50, c_FR = 5, c_H = 1.5 (one-sided: reject if
  the whole interval lies beyond the limit, accept if it lies inside).

## Context (genealogy) and corrections
Fixed effects: strength (4). Entities: API code (5), product code (25), API lot (238), SMCC lot (18),
lactose lot (22), starch lot (17). No wear covariates.
Methods (as protocol 14, same tuning grids, selection by mean log predictive density on the tuning segment
with rho_m = 1): (1) adaptive calibration only; (2) global Kalman offset; (3) threaded EWMA (global plus offsets
of every entity); (4,5) same-design ridge without/with predictive variance; (6,7) RLS with forgetting
without/with predictive variance; (8) the genealogy-conditioned filter (random-walk global offset, static
entity effects, state uncertainty in the interval); (9) the gradient-boosted residual model of protocol 17
(features: RO inputs plus integer entity indices; refit every 50 tested batches on the last 1000; not tuned).
Persistence ablation of the filter (secondary): (10) filter with API-lot context only (plus strength, API
code, product code); (11) filter with excipient-lot context only (plus strength, API code, product code); both with the
hyper-parameters selected for the full filter. Tuning is done separately for each characteristic and channel.

## Evaluation and reporting
Evaluation segment only. rho_m in {0.2, 0.5}: 20 sampling seeds (1-20), paired differences with 95% t-intervals
and wins; rho_m = 1: one replay with a moving-block bootstrap (blocks of 50 batches, 2000 resamples).
Primary comparisons (k = 3, rho_m = 0.5, channel S, each characteristic): filter vs calibration only, filter vs
RLS with variance, filter vs gradient-boosted model. Secondary: all other cells; the ablation (10) vs (11);
the persistence indicator rho_m (n_e - D) per lot type (median lot length in batches). Reported: cost,
holds, false accepts, false rejects, nonconforming share, empirical miscoverage. All results are reported.
