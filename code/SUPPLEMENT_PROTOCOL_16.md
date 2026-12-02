# Sixteenth pre-specified protocol (paper A): adaptive-discount genealogy filter (method upgrade)

Fixed on 2026-11-25 after development and before any evaluation run below.
Upgrade: a bank of decomposed genealogy filters that differ in the prior scale of all states and in a
component discount factor of the entity blocks (covariance of the entity blocks inflated by 1/delta before
each update, diagonal capped at the prior variance), combined per characteristic by online Bayesian model
averaging with forgetting 0.99 on the predictive log density of every assimilated observation; mixture mean
and variance enter the release interval (option kf_bank of twin_ops.run_gate; cmp_release method "adgf").
Development (not used for evaluation): spinning seeds 11-14 with three grids (G1 scales 0.5/1/2, deltas
1/0.999/0.995: J 0.206; G2 0.71/1/1.41, 1/0.9995/0.998: 0.210; G3 0.5/0.71/1, 1/0.999: 0.201; default filter
0.211) -> G3 frozen for the spinning line. CMP tuning segment (wafers 400-899) with three grids; selection
by mean predictive log density as in protocol 14 -> grid C (scales 0.5/1/2, deltas 1/0.99/0.95) for both
VM channels. Note: the CMP evaluation segment had been used to evaluate other methods (protocols 14, 15).

Evaluation (all results reported):
(a) Spinning line, seeds 101-120 (released plant) and 121-128 (Mall, M4), mature surrogate, settings of
protocols 6/8/11; paired with the protocol-6 default filter and the protocol-11 RLS with predictive variance.
(b) CMP, evaluation segment, k = 3 and 4, 20% gauged (seeds 1-20) and all gauged, process-signal VM;
k = 3, 20% gauged, usage-aware VM; paired with the protocol-14/15 filter, RLS with predictive variance and
calibration only.
Driver `cie_supplement16.py`, outputs `results/supp16/`.
