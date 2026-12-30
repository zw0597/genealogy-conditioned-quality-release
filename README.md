# Genealogy-conditioned soft-sensor mismatch estimation for quality release

Code, pre-specified study protocols and per-run outputs for the manuscript

> *From product genealogy to release decisions: lot- and tool-aware soft-sensor correction under delayed inspection*
> (manuscript under review).

| Part of the paper | Code | Outputs |
|---|---|---|
| Spinning-line testbed (HF model, line simulator, reduced-order POD–GP channel) | `code/hf_model.py`, `code/line_sim.py`, `code/rom.py`, `code/gen_hf_data.py` | `code/data/` |
| Genealogy-conditioned mismatch filter, release gate with adaptive conformal calibration, value-of-information escalation | `code/twin_ops.py`, `code/observable_queue.py`, `code/gq_paired.py` | `code/results/` |
| Baselines (adaptive calibration, threaded EWMA, ridge random effects, RLS with forgetting, gradient boosting) | `code/baselines_corr.py` | `code/results/supp*` |
| New lines, misspecified plants | `code/gq_transfer.py`, `code/gq_transfer_refit.py`, `code/misspec.py` | `code/results/gq_transfer_*` |
| Third-party FE press line (DDACS) | `code/ddacs/` | `code/ddacs/exp8_summary.json` |
| Measured CMP wafers (PHM 2016) | `code/cmp/` | `code/results/supp14`–`supp17` |
| Measured pharmaceutical tablet batches | `code/pharma/` | `code/results/supp18` |
| Delay × drift, audit frequency, heavy tails and abrupt shifts (protocol 25) | `code/gq_supplement25.py`, `code/gq_supplement25_summary.py`, `code/tables_supp25.py`; delay-aware update via `lag_update=True` in `twin_ops.run_gate` | `code/results/supp25`, `code/results/gq_supplement25_summary.json` |
| Cost rescoring of the measured replays (protocol 26) | `code/gq_supplement26.py` | `code/results/supp26_summary.json` |
| Common-drift Kalman and block-forgetting RLS context estimators (protocol 27) | `code/ctx_baselines.py`, `code/gq_supplement27.py`, `code/gq_supplement27_summary.py` | `code/results/supp27`, `code/results/supp27_summary.json` |
| Measured TubeBEND and RDDAC records (supplement) | `realdata/`, `code/rddac/`, `gq_measured_transfer.py` | `code/results/gq_measured_*` |
| Figures of the manuscript (`python figures_main.py F3`…`F9`; checks every plotted number against `code/tables_tex/`) | `code/figures_main.py`, `code/fig_logging.py` | `code/figs_main/` |
| Further figures of the manuscript (`python figures_more.py F10`…`F14`; testbed, escalation headroom, DDACS, TubeBEND, RDDAC; each checked against the original generator) | `code/figures_more.py` | `code/figs_main/` |
| Summaries, Holm adjustment, tables and figures | `code/gq_supplement*_summary.py`, `code/tables*.py`, `code/figures.py` | |

Every confirmatory study was fixed in a dated protocol file before its runs (`code/SUPPLEMENT_PROTOCOL_*.md`). The protocol files are kept as they were written: their motivations refer to internal reviews during development, protocols 7, 9, 10 and 19–24 belong to a separate study, and some files use earlier names (released plant = reference plant; final framework = genealogy-conditioned filter with safeguarded refresh; residual filter = global KF).
All results, including unfavourable ones, are reported. `REPRODUCTION.md` describes the event-based replays.

## Environment

Python 3.12 with numpy, scipy, scikit-learn, pandas and matplotlib (`pip install -r requirements.txt`).
Scripts are run from `code/` unless stated otherwise. Set `OMP_NUM_THREADS=1` for multiprocessing drivers.

## Data

* **Simulation testbed**: `code/data/line_base.pkl` (released line), HF training data and POD–GP checkpoints are included.
* **Tablet record** (`code/pharma/data/`): Žagar, J. & Mihelič, J. (2022), *Sci. Data* 9:99,
  https://doi.org/10.6084/m9.figshare.c.5645578, CC BY 4.0; included unchanged.
* **CMP record**: PHM Society 2016 Data Challenge. The raw data are not redistributed. Download the challenge data
  (e.g. the public mirror https://github.com/akangel0307/PHM-Data-Challenge), set `PHM16_DIR` to the folder
  `data/2016 PHM Data Challenge` and run `python cmp/build_table.py` to create `cmp/cmp_wafers.csv`.
* **DDACS** finite-element runs: https://doi.org/10.18419/DARUS-4801 (derived per-run features in `code/ddacs/`).
* **RDDAC** press measurements: https://doi.org/10.18419/DARUS-5589, CC BY 4.0 (derived per-part features in `code/rddac/`).
* **TubeBEND**: https://github.com/zeyneddinoz/tubebend, CC BY 4.0 (derived per-tube summary in `realdata/`).

A companion study on genealogy identity resolution and root-cause tracing uses the same testbed; its code is at
https://github.com/zw0597/part-genealogy-integration.
