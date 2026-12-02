# CIE event-based spinning experiments

From the extracted supplementary archive, enter the code directory and run:

    python -m unittest -v test_observable_queue
    python cie_paired.py
    python cie_queue_stress.py
    python cie_aggregate.py

These scripts use the included spinning line and the 40-run and 200-run
POD–GP checkpoints. They write per-seed outputs, paired replays, queue
sensitivity results, and the summary in code/results/. The reported
environment used Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn
1.9.1. Set the BLAS and OpenMP thread limits to one per worker if needed.
The default paired replay uses four workers and takes time because it
refits Gaussian processes repeatedly. The previous reference-simulator
outputs are retained for the explicitly labelled diagnostic experiments.

The controller's waiting estimate uses only idle/busy state, elapsed
service and queue length. It uses a lognormal residual-service model and
a mean-service FCFS projection. Actual finish times are confined to the
simulator. Solver completions drive audit updates and add eligible
observations to the refresh buffer. Every post-commissioning training
entry is checked for availability by its refresh time.

A seed shares reference-gauge and audit opportunities and per-part
service draws across all arms. The random and learned comparators are
given the observed discretionary call count of the VoI-R replay, and
candidate rate grids are selected only by whether they fill the cap.
The learned baseline uses a gradient-boosted regressor trained on the
commissioning portion only. With fresh evaluation data the cap and rate
would need to be set without knowing its future call trajectory. Audit
calls share the solver and enter the cost but are separate from the
discretionary budget. Gauge feedback is sampled, not forced on escalations.
The refresh ablation removes discretionary results from GP training and
keeps audited results and HF release decisions.

The rolling calibrator uses clipped quantile evaluation and delayed
feedback. Coverage reported for this implementation is empirical. The
finite-sample theorem concerns a separate split-calibrated reference
policy.

## Independent-line and early-pilot validation

From code/ run python cie_transfer.py and python cie_transfer_refit.py.
The first uses 12 regenerated lines in three operating regimes, the original
40-run RO checkpoint, and GP correction kernels fit on the first 300
observations of the original development trajectory. It updates correction
coefficients with each refresh. The second re-estimates the correction kernels
using the original method on the first prespecified seed per regime.
Both apply the cumulative cap floor(b * evaluated arrivals) to all
discretionary release calls. No policy's cap depends on realised use by another
policy. Actual audit and escalation calls and their costs are reported. Results
include the full per-line table and comparisons using each line as one unit.

From the supplementary archive root run python cie_measured_transfer.py.
It runs TubeBEND and the two RDDAC geometries under pilot-only limit construction.
TubeBEND uses the first 80 tubes for commissioning and limits; RDDAC uses the
first 80 parts of each geometry's first order for limits, and excludes that order
from evaluation. Press feature scaling and model training use only available
first-article records. The chronological validation uses a 10% hard cap. The
generated cie_measured_transfer.json contains costs, hold and false-decision
metrics for all nine settings and all three policies. These replays use measured
signals and constructed tolerances.

Run python cie_measured_transfer.py nominal from the archive root to reproduce
the nominal-reference check. The first 80 parts of the 300-kN medium-lubrication
order set its limits, and release evaluation uses only the later orders.

## Pre-specified supplementary experiments

From code/ run `python cie_supplement.py` (Parts A-D of `SUPPLEMENT_PROTOCOL.md`,
236 replays; resumable), then `python cie_supplement_summary.py` and
`python tables_supp.py`. Per-task outputs are in `results/supp/`, the summary in
`results/cie_supplement_summary.json`. These replays supersede the archived
8-seed event outputs (`results/cie_event_*.json`) for the paired, backfeeding and
ablation tables; cold-start replays with GP refresh are deterministic on one
platform but not bit-reproducible across platforms. Fig. 5 (`figures.py fig6`) reads
the seed-11 traces in `results/supp/D_keep_*.pkl`. Outputs of the earlier reference
simulator, which can see HF results at submission, are kept separately in
`results/legacy_reference_simulator/`.

## Second and third pre-specified protocols

`code/SUPPLEMENT_PROTOCOL_2.md` and `code/SUPPLEMENT_PROTOCOL_3.md` were fixed before
their runs. From code/ run `python cie_supplement2.py` (parts E-L; resumable), then
`python cie_supplement2_summary.py`, `python tables_supp.py`, `python tables_supp2.py`
and `python figures.py fig6 fig12`. Outputs: `results/supp2/`, summary
`results/cie_supplement2_summary.json`. New options in `twin_ops.run_gate`
(defaults unchanged): `oracle_log`, `refresh_gate` (safeguarded refresh) and
`adm="value"` (completion-probability-weighted admission). The tracing checks of
Part H are in `tracing_bb.py`. The refresh diagnostics in `results/diag/`
(`diag_refresh.py`, `diag_mechanism.py`, seeds 51-54) were not used in any comparison.

## Fourth pre-specified protocol

`code/SUPPLEMENT_PROTOCOL_4.md`: from code/ run `python cie_supplement4.py` (parts T, M, N),
from the archive root `python measured_v2.py` (part O), then from code/
`python cie_supplement4_summary.py` and `python tables_supp4.py`. Misspecified plants are
defined in `misspec.py`; the variant recipe was screened with `explore_variant.py`.

## Fifth pre-specified protocol

`code/SUPPLEMENT_PROTOCOL_5.md`: from code/ run `python cie_supplement5.py Rt S Q3 Q2 Q`, then
`python cie_supplement5.py Re` (uses the tuning results), then `python cie_supplement5_summary.py`
(writes `tab_refreshvar.tex`). New options in `twin_ops.run_gate` (defaults unchanged):
`refresh_var` ("min", "post", "add"), `q_scale`, `strat_margin`.

## Protocols 6-11 and the two manuscripts
The archive serves two manuscripts that share the simulation testbed. Release paper: protocols
1-6, 8 and 11. Genealogy and tracing paper: protocols 2 (part H), 4 (part T), 7, 9 and 10.
Each protocol file (code/SUPPLEMENT_PROTOCOL_n.md) names its driver and output folder:

    python cie_supplement6.py ; python tables_supp6.py      # baselines, gates, hold capacity, new lines
    python cie_supplement7.py ; python tables_supp7.py      # linkage stress, tracing stress (known onset)
    python cie_supplement8.py ; python tables_supp8.py      # same-design ridge / RLS, cost-escape tables
    python gen_lines9.py                                    # three further base lines (about 12 min each;
                                                            # data/line_s71-73.pkl are not in the archive)
    python cie_supplement9.py ; python linkage9.py ; python linkage9.py followup
    (cd ddacs; python trace9.py <_E4_ddacs_extract.npz>)   # onset-free tracing, realistic goods issue
    python tables_supp9.py
    python cie_supplement10.py ; python tables_supp10.py    # data-driven twin, end-to-end linkage + tracing
    python cie_supplement11.py ; python tables_supp8.py     # baselines with predictive variance, frontier

Use one BLAS/OpenMP thread per worker. Amendments made after a protocol was fixed are
recorded at the end of its file.
    python cie_supplement12.py ; python tables_supp12.py    # filter prior sensitivity, mechanism ablation
    python cie_supplement13.py ; python tables_supp13.py    # prior scale selected from early data
    python cmp/build_table.py <PHM 2016 CMP data folder>    # per-wafer table (cmp/cmp_wafers.csv is included)
    python cie_supplement14.py ; python tables_supp14.py    # measured CMP wafers with entity identifiers
    python cmp/cmp_decomp.py                                # exploratory residual decomposition (CMP vs spinning)
    python cie_supplement15.py ; python tables_supp15.py    # usage-aware VM, semi-synthetic persistence test
    python cie_supplement16.py ; python tables_supp16.py    # self-tuning filter bank (twin_ops kf_bank; cmp method adgf)
