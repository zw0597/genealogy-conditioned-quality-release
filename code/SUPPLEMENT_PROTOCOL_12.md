# Twelfth pre-specified protocol (paper A): filter prior sensitivity and mechanism ablation

Fixed on 2026-11-25 before any run below. Motivation (editor-style review of the condensed
paper A): show that the filter's prior variances do not confer an advantage over the tuned
baselines, and locate the filter's gain over recursive least squares with predictive variance.
Seeds 101-120 (released plant), mature surrogate, settings of protocols 6, 8 and 11, paired with
the protocol-6 runs of the default filter. Driver `cie_supplement12.py`, outputs `results/supp12/`.

(a) Prior sensitivity: all prior standard deviations of the filter multiplied by 0.5 or 2
(variances x0.25 and x4); process noise unchanged.
(b) Mechanism ablation: (i) filter without propagation of its state uncertainty into the
release interval (point correction only, option no_state_var); (ii) filter with static states
(process noise zero, q_scale = 0), i.e. a Bayesian random-effects model updated recursively.
Reported: cost, false accepts, holds; differences to the default filter with 95% paired
intervals.
