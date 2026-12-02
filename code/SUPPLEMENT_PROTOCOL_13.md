# Thirteenth pre-specified protocol (paper A): prior scale selected from early data of each stream

Fixed on 2026-11-25 before any run below. Motivation (editor-style review): the filter's prior
variances were fixed during development and a fourfold over-dispersion lost to the strongest
baseline (protocol 12); a referee may read the default as oracle-tuned. Here the prior scale is
chosen per stream from data that are available online by part 1000.

Candidates: all prior standard deviations multiplied by s in {0.5, 0.71, 1, 1.41, 2} (variances
x0.25 ... x4). Selection: the candidate with the highest mean log predictive density of the RO
channel on the gauged RO-decided parts 300-1000 of the same stream. Evaluation: cost, false
accepts and holds on parts 1001-12000 only, for the selected filter, the default filter
(s = 1) and recursive least squares with predictive variance (protocol 11), so that no arm uses
information from its evaluation segment for selection. Seeds 101-120 (released plant) and 121-128
(plants Mall and M4); mature surrogate; settings of protocols 6, 8 and 11.
Primary: selected filter minus RLS with variance, 95% paired intervals; selected minus default.
Driver `cie_supplement13.py`, outputs `results/supp13/`.
