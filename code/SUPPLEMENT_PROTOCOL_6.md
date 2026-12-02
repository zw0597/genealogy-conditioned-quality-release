# Sixth pre-specified protocol (paper A, release gate): industrial baselines, cost-aware
# gates, hold capacity, non-additive plants and confirmatory replays

Fixed on 2026-11-25 before any evaluation run below; smoke tests used development seed 11
only. Motivation (third independent review): the filter gain was measured against a
baseline without bias correction and on a plant with the filter's additive entity structure;
industrial run-to-run and mixed-effects baselines were missing; the gate ignores the costs;
holds have no capacity limit; headline numbers should be confirmed on fresh seeds and lines.
All results are reported. Driver `cie_supplement6.py`, outputs `results/supp6/`.

Common: event-based simulator, budget 5%, default costs (c_FA 50, c_FR 5, c_H 1.5, c_HF 0.3)
unless varied, no surrogate refresh (the refresh is treated as a negative result).
"Final" = decomposed contextual filter, adaptive gate, VoI-R with value-weighted admission.

## T6. Tuning of the new baselines (development seeds 11-14, mature surrogate)
Threaded EWMA (global + tool/lot/lathe/lubricant offsets, LMS-EWMA steps):
(lam_g, lam_e) in {(0.005,0.02), (0.01,0.05), (0.02,0.1), (0.05,0.2), (0.1,0.4)}.
Ridge effects model (intercept, wear slope, entity indicators; refitted every 200 residuals):
penalty in {1, 3, 10, 30, 100, 300}. Selection by the mean log predictive density of the RO
channel on gauged RO-decided parts.

## U. Filter comparison on fresh seeds
Seeds 101-120 (released plant), mature surrogate: adaptive calibration only; global KF
(q = 10, protocol 5); tuned threaded EWMA; tuned ridge effects; contextual KF; final.
Seeds 121-128 with the plant perturbations Mall and M4 (non-additive: product of wear,
true lubricant friction and feed, plus an ambient-temperature threshold; misspec.py):
adaptive calibration only, tuned EWMA, tuned ridge, final.
Primary: final vs each baseline (paired over seeds).

## V. Cost-aware gates (seeds 131-138; immature and mature surrogate)
c_FA in {15, 50, 150}; the policy optimises and is scored with the same costs. Gates:
fixed alpha = 0.05; cost-derived alpha (alpha/2 = c_H/c_FA, clipped to [0.005, 0.15]);
Bayes-risk three-way rule on the predictive distribution (accept/reject/hold by minimum
expected cost, no conformal calibration). Same filter and VoI-R+ in all.
Primary: cost-derived alpha and Bayes rule vs fixed alpha in each cell; false-accept counts.

## W. Limited hold capacity and confirmatory escalation test (seeds 141-160)
Holds beyond a rolling capacity of h x 1000 parts are decided on the RO point prediction.
h in {unlimited, 0.20, 0.10}; immature and mature surrogate; arms RO-only and VoI-R+;
the RO-only runs with unlimited capacity also log the hindsight oracle.
Primary: VoI-R+ minus RO-only for each h and surrogate state.

## X. Confirmatory transport (new lines 301-312, four per regime of cie_transfer.py)
Caps 0.5% and 1.5%; arms: adaptive calibration only (RO-only); final RO-only; final VoI-R+.
Primary: final RO-only vs adaptive calibration only (filter gain), VoI-R+ vs final RO-only.
