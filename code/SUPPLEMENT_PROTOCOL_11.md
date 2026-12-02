# Eleventh pre-specified protocol (paper A): baselines with predictive variance; cost-escape frontier

Fixed on 2026-11-25 before any run below (smoke test on development parts 0-700 only).
Motivation (second review of paper A): (i) the filter's advantage over the forgetting RLS was
attributed to the propagation of correction uncertainty, but the protocol-8 baselines supplied
point corrections only; (ii) the calibrated gate and the Bayes-risk rule should be compared on
a cost-versus-escape-rate frontier, not at one cost. Driver `cie_supplement11.py`, outputs
`results/supp11/`. Settings as in protocols 6 and 8.

(a) Same-design ridge and forgetting RLS (tuned parameters of protocol 8) whose predictive
variance (x'A^-1x or x'Px times the residual / innovation variance) is added to the RO
interval like the filter's state variance (option corr_var). Seeds 101-120 (released plant),
121-128 (Mall, M4); new lines 301-312 (RLS only, RO-only release). Primary: filter minus each
baseline with variance; baseline with minus without variance.
(b) Bayes-risk rule optimised with c_FA in {500, 1500} (seeds 131-138, immature and mature
surrogate), scored at the default c_FA = 50 from its counts; together with the protocol-6 runs
(design 15, 50, 150) this traces the rule's cost-escape frontier, against the fixed and
cost-derived calibrated gates. Primary: cost of the Bayes rule at the design whose escape rate
(ppm) is closest to, but not above, that of the fixed calibrated gate.
