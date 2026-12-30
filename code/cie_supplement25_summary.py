"""Summary of protocol 25 (results/supp25 -> results/cie_supplement25_summary.json). Run from code/."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats as st

R = [json.loads(p.read_text()) for p in Path("results/supp25").glob("*.json")]


def ci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean(); h = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    p = float(st.ttest_1samp(d, 0.0).pvalue) if np.any(d != 0) else 1.0
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), p=p, n=n)


out = dict(D=[], A=[], H=[])
by = defaultdict(dict)
for r in R:
    if r["part"] == "D":
        by[(r["drift"], r["delay"], r["arm"])][r["seed"]] = r
for drift in ("none", "slow", "fast", "fast_strong"):
    ref = by[(drift, 10, "approx")]
    for d in (10, 40, 100, 200):
        a, l = by[(drift, d, "approx")], by[(drift, d, "lag")]
        s = sorted(a)
        J = lambda X: [X[k]["m"]["cost"] for k in s]
        row = dict(drift=drift, delay=d, J_approx=float(np.mean(J(a))), J_lag=float(np.mean(J(l))),
                   FA_approx=int(sum(a[k]["m"]["FA"] for k in s)), FA_lag=int(sum(l[k]["m"]["FA"] for k in s)),
                   hold_approx=float(np.mean([a[k]["m"]["hold"] for k in s])),
                   miscov_approx=float(np.mean([a[k]["m"]["miscov"] for k in s])),
                   miscov_lag=float(np.mean([l[k]["m"]["miscov"] for k in s])),
                   lag_minus_approx=ci(np.array(J(l)) - np.array(J(a))),
                   wins_lag=int(sum(l[k]["m"]["cost"] < a[k]["m"]["cost"] for k in s)),
                   vs_D10=ci(np.array(J(a)) - np.array([ref[k]["m"]["cost"] for k in s])),
                   fallback=int(sum(l[k]["fallback"] for k in s)))
        out["D"].append(row)

byA = defaultdict(dict)
for r in R:
    if r["part"] == "A":
        byA[r["audit"]][r["seed"]] = r
base = byA[0.005]
for a in sorted(byA):
    s = sorted(byA[a])
    out["A"].append(dict(audit=a, J=float(np.mean([byA[a][k]["m"]["cost"] for k in s])),
                         FA=int(sum(byA[a][k]["m"]["FA"] for k in s)),
                         hold=float(np.mean([byA[a][k]["m"]["hold"] for k in s])),
                         n_audit=float(np.mean([byA[a][k]["n_audit"] for k in s])),
                         eps_mae_rel=np.mean([byA[a][k]["eps_mae_rel"] for k in s], 0).tolist(),
                         vs_default=ci([byA[a][k]["m"]["cost"] - base[k]["m"]["cost"] for k in s])))

byH = defaultdict(dict)
for r in R:
    if r["part"] == "H":
        byH[(r["kind"], r["arm"])][r["seed"]] = r
for kind in ("heavy", "steps"):
    f = byH[(kind, "final")]; s = sorted(f)
    row = dict(kind=kind)
    for arm in ("final", "rls_var", "static_aci"):
        X = byH[(kind, arm)]
        row["J_" + arm] = float(np.mean([X[k]["m"]["cost"] for k in s]))
        row["FA_" + arm] = int(sum(X[k]["m"]["FA"] for k in s))
        row["hold_" + arm] = float(np.mean([X[k]["m"]["hold"] for k in s]))
        row["miscov_" + arm] = float(np.mean([X[k]["m"]["miscov"] for k in s]))
    for arm in ("rls_var", "static_aci"):
        X = byH[(kind, arm)]
        d = [f[k]["m"]["cost"] - X[k]["m"]["cost"] for k in s]
        row["final_minus_" + arm] = ci(d); row["wins_vs_" + arm] = int(sum(np.array(d) < 0))
        row["rel_vs_" + arm] = float(100 * np.mean(d) / np.mean([X[k]["m"]["cost"] for k in s]))
    out["H"].append(row)

Path("results/cie_supplement25_summary.json").write_text(json.dumps(out, indent=1))
for r in out["D"]:
    c = r["lag_minus_approx"]; v = r["vs_D10"]
    print("%-11s D=%3d  J approx %.4f lag %.4f  diff %+.4f [%+.4f,%+.4f] wins %d  FA %d/%d  miscov %.2f/%.2f  vsD10 %+.4f [%+.4f,%+.4f] fb %d"
          % (r["drift"], r["delay"], r["J_approx"], r["J_lag"], c["mean"], c["lo"], c["hi"], r["wins_lag"], r["FA_approx"], r["FA_lag"],
             r["miscov_approx"], r["miscov_lag"], v["mean"], v["lo"], v["hi"], r["fallback"]))
for r in out["A"]:
    c = r["vs_default"]
    print("audit %.3f J %.4f FA %d hold %.1f n_aud %.0f epsMAE/s_tool %s  vs default %+.4f [%+.4f,%+.4f]"
          % (r["audit"], r["J"], r["FA"], r["hold"], r["n_audit"], np.round(r["eps_mae_rel"], 3), c["mean"], c["lo"], c["hi"]))
for r in out["H"]:
    print(r["kind"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k.startswith(("J_", "FA_", "hold_", "miscov_", "wins", "rel"))})
    for arm in ("rls_var", "static_aci"):
        c = r["final_minus_" + arm]; print("   final-%s %+.4f [%+.4f,%+.4f] p=%.3g" % (arm, c["mean"], c["lo"], c["hi"], c["p"]))
