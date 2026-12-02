# Seventeenth pre-specified protocol (paper A): machine-learning residual baseline

Fixed on 2026-11-26 before any evaluation run below (one smoke-test run on development seed 11,
J = 0.594, only checked that the code runs; no hyper-parameter was tuned). Motivation (editor-style
reviews): a modern machine-learning residual corrector with entity features and uncertainty was missing.

Baseline: bagged gradient-boosted regressors of the plant-RO residuals (5 bootstrap members, 200 trees,
depth 3, learning rate 0.05, subsample 0.8) on the recorded process inputs including wear and the one-hot
genealogy context (spinning: tool, lot, lathe, lubricant batch; CMP: stage, chamber and the integer
indices of dresser, head-kit and polishing-table instances plus the usage counters); refitted every 200
(spinning) or 50 (CMP) measured residuals on the last 3000 / 1000; the correction is the member mean and its
variance, the between-member variance, is added to the release interval like the filter's state variance.

Evaluation: (a) spinning line, seeds 101-120 (released plant) and 121-128 (Mall, M4), mature surrogate,
settings of protocols 6/8/11, paired with the default filter (protocol 6) and RLS with predictive variance
(protocol 11); (b) CMP evaluation segment, process-signal VM: k = 3 and 4, 20% gauged (seeds 1-20) and all
gauged; usage-aware VM: k = 3, 20% gauged; paired with protocols 14-15.
Driver `cie_supplement17.py`, outputs `results/supp17/`.
