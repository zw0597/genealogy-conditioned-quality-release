Exp. 9 - release of real deep-drawn and trimmed parts (RDDAC, https://doi.org/10.18419/DARUS-5589)
rddac_small.csv: per-part features (force, punch temperature, blank thickness, oil film, OP10/OP20 scan percentiles)
  extracted from the RDDAC HDF5 files with ../ddacs/../rddac_features.py logic (one row per part).
OMP_NUM_THREADS=1 python3 exp9_rddac.py rddac_small.csv concave 20,30,40,50 "<policy names separated by |>" exp9_cc.json
(and the same for convex); acc9.py -> channel accuracy; tab9.py -> tab_exp9.tex; fig11.py -> fig11_rddac.pdf
