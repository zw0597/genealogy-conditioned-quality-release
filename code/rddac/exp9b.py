"""Exp. 9 robustness studies on the RDDAC press record, with the DDACS finite-element runs of the same parts.
 (a) physics HF channel: the second channel is the DDACS FE model of the part (affinely calibrated)
 (b) physics-informed context regressors on real data: the lubrication pattern is not an input of the channels;
     the filter learns one effect per lubrication pattern, either with indicator regressors or as a friction offset
     acting through the FE friction sensitivity at the part's blank-holder force and blank thickness.
"""
import numpy as np, pandas as pd, json, sys, os, itertools
sys.argv = [sys.argv[0], "rddac_small.csv"] + sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp9_rddac.py")).read().split('if __name__ == "__main__":')[0]
src = src.replace("F = Filter(9, scale, context)", "F = make_filter(d, scale, context)")
src = src.replace("z, ze = F.z(order[i]), F.ze()", "z, ze = F.z(i), F.ze()")
src = src.replace("Xr, Xh = feats(d, PRE, ref), feats(d, POST, ref)", "Xr, Xh = feats_ro(d, ref), feats_hf(d, ref)")
exec(src)
ARGS = sys.argv[2:]

# ------------------------------------------------------------------ FE look-up (DDACS runs of the RDDAC grid)
S = pd.read_csv("ddacs_feat.csv")
S["H10s"] = S.h10_p99 - S.h10_p1; S["H20s"] = S.h20_p99 - S.h20_p1
S["bhf"] = (S.blankholder_force / 1000).round().astype(int)
THK = np.round(np.arange(0.95, 1.001, 0.01), 2); MUS = np.round(np.arange(0.05, 0.151, 0.01), 2)
TAB = {(g, q): dd.pivot_table(index=["bhf", "friction_coefficient"], columns="sheet_metal_thickness", values=q)
       for g, dd in S.groupby("geometry") for q in ("H10s", "H20s")}


def fe(g, q, bhf, mu, t_um):
    T = TAB[(g, q)]; t = np.clip(np.asarray(t_um) / 1000.0, THK[0], THK[-1])
    rows = T.loc[list(zip(np.asarray(bhf).astype(int), np.round(np.asarray(mu), 2)))].values
    return np.array([np.interp(tt, THK, r) for tt, r in zip(t, rows)])


CFG = dict(ro_oil=True, hf="scan", ctx="order", phys=False, prior_mu=4.0)


def oil_ind(d):
    return np.c_[[(d.oil_type.values == o).astype(float) for o in OILS]].T


def base(d):
    b = (d.blankholder_force.values - 300) / 200.0
    X = np.c_[b, b ** 2]
    return np.c_[X, oil_ind(d)] if CFG["ro_oil"] else X


def std(d, ref, cols):
    X = d[cols].values.astype(float); m, s = ref[cols].values.mean(0), ref[cols].values.std(0) + 1e-9
    return (X - m) / s


def feats_ro(d, ref):
    return np.c_[base(d), std(d, ref, PRE)]


MU_OIL = {}


def fe_cols(d, ref):
    g = d.geometry.values[0]
    if not MU_OIL.get(g):   # effective friction per lubrication pattern, grid search on the first-article parts
        best = None
        rm = ref.groupby(["blankholder_force", "oil_type"])[Q + ["sheet_mean"]].mean().reset_index()
        sdq = ref[Q].std().values
        for combo in itertools.product(MUS, repeat=3):
            mu = dict(zip(OILS, combo)); err = 0.0
            m = np.array([mu[o] for o in rm.oil_type])
            for j, q in enumerate(("H10s", "H20s")):
                s_ = fe(g, q, rm.blankholder_force, m, rm.sheet_mean); A = np.c_[np.ones(len(rm)), s_]
                c, *_ = np.linalg.lstsq(A, rm[Q[j]].values, rcond=None); err += np.sum(((rm[Q[j]].values - A @ c) / sdq[j]) ** 2)
            if best is None or err < best[0]: best = (err, mu)
        MU_OIL[g] = best[1]
    m = np.array([MU_OIL[g][o] for o in d.oil_type.values])
    return np.c_[fe(g, "H10s", d.blankholder_force, m, d.sheet_mean), fe(g, "H20s", d.blankholder_force, m, d.sheet_mean)]


def feats_hf(d, ref):
    if CFG["hf"] == "scan":
        return np.c_[base(d), std(d, ref, POST)]
    F = fe_cols(d, ref); Fr = fe_cols(ref, ref)
    return np.c_[base(d), std(d, ref, PRE), (F - Fr.mean(0)) / (Fr.std(0) + 1e-9)]


def sens(d, ref):
    """FE friction sensitivity per 0.01 of friction at mu = 0.10, scaled to scanner units on the first-article parts."""
    g = d.geometry.values[0]; J = np.zeros((len(d), 2))
    for j, q in enumerate(("H10s", "H20s")):
        s0 = fe(g, q, ref.blankholder_force, np.full(len(ref), 0.10), ref.sheet_mean)
        b = np.polyfit(s0, ref[Q[j]].values, 1)[0]
        dS = (fe(g, q, d.blankholder_force, np.full(len(d), 0.12), d.sheet_mean) -
              fe(g, q, d.blankholder_force, np.full(len(d), 0.08), d.sheet_mean)) / 4.0
        J[:, j] = b * dS
    return J


class JointFilter:
    """theta = [g_1, g_2, entity effects, eps_1, eps_2]; indicator effects per characteristic, or one shared
    friction offset per entity acting through the FE sensitivity (physics-informed)."""
    def __init__(self, ent, ne, J, scale, context, phys):
        self.ent, self.J, self.ctx, self.phys = ent, J, context, phys
        self.k = ne if phys else 2 * ne; self.ne = ne; n = 4 + self.k; self.n = n
        self.mu = np.zeros(n)
        pe = np.full(self.k, CFG["prior_mu"]) if phys else np.tile(0.5 * scale ** 2, ne)
        self.P = np.diag(np.r_[scale ** 2, pe, scale ** 2])
        self.Q = np.diag(np.r_[0.002 * scale ** 2, np.zeros(self.k), 0.001 * scale ** 2])

    def z(self, i):
        H = np.zeros((2, self.n)); H[0, 0] = H[1, 1] = 1
        if self.ctx:
            e = self.ent[i]
            if self.phys: H[:, 2 + e] = self.J[i]
            else: H[0, 2 + 2 * e] = 1; H[1, 2 + 2 * e + 1] = 1
        return H

    def ze(self):
        H = np.zeros((2, self.n)); H[0, -2] = H[1, -1] = 1; return H

    def pred(self, H):
        return H @ self.mu, np.einsum("ki,ij,kj->k", H, self.P, H)

    def upd(self, H, r, Rv):
        Pm = self.P + self.Q
        Sm = H @ Pm @ H.T + np.diag(Rv); K = Pm @ H.T @ np.linalg.inv(Sm)
        self.mu = self.mu + K @ (r - H @ self.mu); self.P = Pm - K @ H @ Pm


def make_filter(d, scale, context):
    if CFG["ctx"] == "order":
        ent = d.order.values; ne = 9
    else:
        ent = pd.Categorical(d.oil_type, categories=OILS).codes; ne = 3
    J = sens(d, d[d.rep.values < CFG["n0"]]) if CFG["phys"] else None
    return JointFilter(ent, ne, J, np.asarray(scale), context, CFG["phys"])


if __name__ == "__main__":
    study = ARGS[0]; n0s = [int(a) for a in ARGS[1].split(",")]; out = ARGS[2]
    res = {}
    if study == "fehf":
        CFG.update(hf="fe")
        V = {"Static RO gate": dict(policy="ro_only", filt=False, aci=False, static=True),
             "RO + ACI": dict(policy="ro_only", filt=False),
             "RO + ACI + contextual filter": dict(policy="ro_only"),
             "Escalate all ambiguous": dict(policy="all", budget=1.0),
             "Hold-only VoI": dict(policy="voi"),
             "Full framework (VoI-R)": dict(policy="voir")}
        variants = [("FE", {})]
    else:   # physics-informed context on real data, lubrication not an input of the channels
        CFG.update(ro_oil=False, ctx="oil")
        V = {"RO + ACI": dict(policy="ro_only", filt=False),
             "+ global filter": dict(policy="ro_only", context=False),
             "+ lubrication context, indicator": dict(policy="ro_only"),
             "+ lubrication context, physics-informed": dict(policy="ro_only", phys=True),
             "VoI-R, physics-informed": dict(policy="voir", phys=True)}
        variants = [("", {})]
    for g in ("concave", "convex"):
        d = D0[D0.geometry == g].reset_index(drop=True)
        for n0 in n0s:
            for nm, cfg in V.items():
                c = dict(cfg); CFG["phys"] = c.pop("phys", False)
                CFG["n0"] = n0
                m = run(d, n0=n0, **c)
                res.setdefault(nm, []).append(dict(geom=g, n0=n0, **m))
                print(g, n0, nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    res["mu_oil"] = {k: {o: float(v) for o, v in m.items()} for k, m in MU_OIL.items()}
    json.dump(res, open(out, "w"), indent=1)
