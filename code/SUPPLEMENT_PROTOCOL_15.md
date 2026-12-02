# Fifteenth pre-specified protocol (paper A): CMP follow-up

Fixed on 2026-11-25 before any run below. Motivation (editor-style review after protocol 14):
(i) the CMP virtual-metrology channel omitted the usage counters and context, which strong
PHM 2016 solutions use, so a usage-aware VM might close the remaining gap; (ii) the persistence
explanation of the CMP result was exploratory and should be tested. Settings, tuning segment,
tuned hyper-parameters and evaluation as in protocol 14 (k = 3, 20% gauged, seeds 1-20).

(a) Usage-aware VM: the RO channel additionally uses the six usage counters, stage and chamber
as inputs (trained on the pilot as before). Methods: calibration only, RLS with predictive
variance, the filter (hyper-parameters re-tuned on wafers 400-899 as in protocol 14).
(b) Semi-synthetic persistence test: to the measured MRR an effect of a synthetic entity is
added; the entity changes every n_e consecutive wafers, n_e in {12, 50, 200, 800}; its effect
is drawn i.i.d. N(0, s^2) per instance with s equal to the s.d. of the RO residuals of the pilot
wafers (variance share about one half); 10 effect draws per n_e (effect seeds 1-10) x 5 gauge
seeds. The synthetic entity is added to the context of the filter and of RLS (same design).
Specification as protocol 14 (k = 3) computed on the modified pilot. Primary: filter minus RLS
with predictive variance as a function of rho_m (n_e - D).
Code `cmp/cmp_followup.py`, outputs `results/supp15/`.
