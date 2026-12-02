"""Exp. 9: release of real deep-drawn and trimmed parts (RDDAC, 8982 parts of DP600 steel, 18 recipes).

Per geometry the nine recipes (blank-holder force x lubrication pattern) are run as production orders of
about 500 parts in record order; the punch warms during each order.  Characteristics (laser scans):
  y1 = height range of the drawn part after OP10   (scanner units)
  y2 = height range of the trimmed part after OP20 (scanner units)
Specification: centred on the nominal recipe (300 kN, medium), half-width 6 robust standard deviations.
Channels
  RO : GP on pre-process information (recipe, measured blank thickness, punch temperature of the previous stroke)
  HF : GP that additionally uses the OP10 laser scan and the press force of the part (intermediate inspection),
       available after drawing and charged c_HF per call
The first n0 parts of each order are first-article parts (gauged, used for training); the rest are released online.
"""
import numpy as np, pandas as pd, json, sys, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from scipy.stats import norm
warnings.filterwarnings("ignore")

D0 = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".csv") else "rddac_small.csv")
D0["H10"] = D0.op10_p99 - D0.op10_p1; D0["H20"] = D0.op20_p99 - D0.op20_p1
D0 = D0.dropna(subset=["H10", "H20"]).sort_values("index").reset_index(drop=True)
_k = D0.geometry + "|" + D0.blankholder_force.astype(str) + "|" + D0.oil_type
_first = D0.groupby(_k)["index"].transform("min")
D0["order"] = D0.assign(f=_first).groupby("geometry").f.rank(method="dense").astype(int) - 1
D0["temp_prev"] = D0.groupby(["geometry", "blankholder_force", "oil_type"]).mean_punch_temp.shift(1)
D0["temp_prev"] = D0.temp_prev.fillna(D0.mean_punch_temp)
D0["rep"] = D0.groupby(["geometry", "blankholder_force", "oil_type"]).cumcount()
Q = ["H10", "H20"]
OILS = ["coarse", "medium", "fine"]
PRE = ["sheet_mean", "temp_prev"]
POST = PRE + ["op10_p1", "op10_p5", "op10_p50", "op10_p95", "op10_p99", "force_peak", "mean_punch_temp"]
MEAS = np.array([1.0, 1.0])            # scan repeatability (scanner units), assumed
C_FA, C_FR, C_H, C_HF = 50.0, 5.0, 1.5, 0.3
KTOL = 6.0


def spec(d):
    ref = d[(d.blankholder_force == 300) & (d.oil_type == "medium")]
    cen = ref[Q].median().values; sd = 1.4826 * (ref[Q] - ref[Q].median()).abs().median().values
    return cen - KTOL * sd, cen + KTOL * sd


def feats(d, cols, ref):
    X = d[cols].values.astype(float); m, s = ref[cols].values.mean(0), ref[cols].values.std(0) + 1e-9
    rec = np.c_[(d.blankholder_force.values - 300) / 200.0, ((d.blankholder_force.values - 300) / 200.0) ** 2,
                np.c_[[(d.oil_type.values == o).astype(float) for o in OILS]].T]
    return np.c_[rec, (X - m) / s]


class GPc:
    """Independent GPs per characteristic; fit() optimises, refit() keeps the kernel (cross-fitting)."""
    def fit(self, X, Y, kernels=None):
        self.m, self.s = Y.mean(0), Y.std(0) + 1e-9; self.g = []
        for k in range(Y.shape[1]):
            if kernels is None:
                ker = C(1.0) * Matern(np.ones(X.shape[1]) * 2.0, (1e-2, 1e3), nu=2.5) + WhiteKernel(0.3, (1e-4, 2.0))
                g = GaussianProcessRegressor(ker, n_restarts_optimizer=0, random_state=0)
            else:
                g = GaussianProcessRegressor(kernels[k], optimizer=None)
            self.g.append(g.fit(X, (Y[:, k] - self.m[k]) / self.s[k]))
        return self

    def kernels(self):
        return [g.kernel_ for g in self.g]

    def predict(self, X):
        o = [g.predict(X, return_std=True) for g in self.g]
        return np.column_stack([m for m, s in o]) * self.s + self.m, np.column_stack([s for m, s in o]) * self.s


class Filter:
    """Decomposed residual filter per characteristic: theta = [g, order effects, eps]."""
    def __init__(self, no, scale, context=True):
        self.no, self.ctx = no, context; n = 2 + no
        self.mu = np.zeros((2, n)); self.P = np.zeros((2, n, n)); self.scale = scale
        for k in range(2):
            self.P[k] = np.diag(np.r_[1.0, np.full(no, 0.5), 1.0]) * scale[k] ** 2
        self.Q = np.diag(np.r_[0.002, np.zeros(no), 0.001])

    def z(self, o):
        z = np.zeros(self.mu.shape[1]); z[0] = 1
        if self.ctx: z[1 + o] = 1
        return z

    def ze(self):
        z = np.zeros(self.mu.shape[1]); z[-1] = 1; return z

    def pred(self, z):
        return self.mu @ z, np.einsum("i,kij,j->k", z, self.P, z)

    def upd(self, z, r, Rv):
        for k in range(2):
            Pm = self.P[k] + self.Q * self.scale[k] ** 2
            K = Pm @ z / (z @ Pm @ z + Rv[k])
            self.mu[k] += K * (r[k] - z @ self.mu[k]); self.P[k] = Pm - np.outer(K, z @ Pm)


class ACI:
    def __init__(self, a, init, gamma=0.005, window=300, adaptive=True):
        self.a = self.at = a; self.s = list(init); self.g = gamma; self.w = window; self.ad = adaptive

    def q(self):
        s = np.asarray(self.s[-self.w:]); lev = np.clip(1 - self.at, 0, 1)
        return np.inf if lev >= 1 else float(np.quantile(s, min(1.0, np.ceil((len(s) + 1) * lev) / len(s))))

    def update(self, sc, q):
        e = float(sc > q)
        if self.ad: self.at += self.g * (self.a - e)
        self.s.append(sc); return e


def prepare(d, n0, seed, prospective=False):
    rng = np.random.default_rng(seed)
    if prospective:
        d = d.copy()
        # The preceding stroke is known before making the current prediction.
        d["temp_prev"] = d["mean_punch_temp"].shift(1, fill_value=20.)
    Y = d[Q].values; N = len(d); order = d.order.values; first = (d.rep.values < n0)
    # causal training: at the start of order o, the channels are refitted on all first-article parts so far
    MR, SR, MH, SH = (np.zeros((N, 2)) for _ in range(4))
    oof = {}
    ref = d[first]
    kernel_ro = kernel_hf = None
    for o in np.unique(order):
        tr = np.where(first & (order <= o))[0]; cur = np.where(order == o)[0]
        current_ref = d.iloc[tr] if prospective else ref
        Xr, Xh = feats(d, PRE, current_ref), feats(d, POST, current_ref)
        ro = GPc().fit(Xr[tr], Y[tr], kernel_ro); hf = GPc().fit(Xh[tr], Y[tr], kernel_hf)
        if prospective and kernel_ro is None:
            kernel_ro, kernel_hf = ro.kernels(), hf.kernels()
        MR[cur], SR[cur] = ro.predict(Xr[cur]); MH[cur], SH[cur] = hf.predict(Xh[cur])
        # cross-fitted predictions for the first-article parts of this order (calibration scores)
        fa = np.where(first & (order == o))[0]
        folds = np.array_split(rng.permutation(fa), 5)
        for f in folds:
            trf = np.setdiff1d(tr, f)
            a_ = GPc().fit(Xr[trf], Y[trf], ro.kernels()); b_ = GPc().fit(Xh[trf], Y[trf], hf.kernels())
            m1, s1 = a_.predict(Xr[f]); m2, s2 = b_.predict(Xh[f])
            for j, i in enumerate(f): oof[i] = (m1[j], s1[j], m2[j], s2[j])
    sr0 = np.sqrt(SR ** 2 + MEAS ** 2); sh0 = np.sqrt(SH ** 2 + MEAS ** 2)
    scale = np.std([Y[i] - oof[i][0] for i in oof if not prospective or order[i] == 0], 0)
    return MR, SR, MH, SH, oof, sr0, sh0, scale, rng.bit_generator.state



def run(d, n0=30, alpha=0.10, policy="voir", filt=True, aci=True, context=True, budget=0.20, delay=3, seed=0,
        static=False, gamma=0.005, prepared=None, specifications=None, pilot_order=None, hard_quota=None, per_part=False):
    rng = np.random.default_rng(seed)
    LO, HI = spec(d) if specifications is None else specifications
    conform = lambda y: np.all((y >= LO) & (y <= HI), axis=-1)
    Y = d[Q].values; N = len(d); order = d.order.values; first = (d.rep.values < n0)
    prepared = prepare(d, n0, seed) if prepared is None else prepared
    MR, SR, MH, SH, oof, sr0, sh0, scale, rng_state = prepared
    rng.bit_generator.state = rng_state
    F = Filter(9, scale, context)
    A_ro = A_hf = None
    lam, pend = 0.0, []; nA = eA = nR = eR = 0.0
    out = dict(dec=[], err=[], good=[], esc=[], o=[])
    calls = 0
    for i in range(N):
        while pend and pend[0][0] <= i:
            _, j, z, ze, ch, mj, sj, qj, mrj, srj, qrj, dj = pend.pop(0)
            if filt:
                if ch == 1:
                    F.upd(z, Y[j] - MH[j], SH[j] ** 2 + MEAS ** 2); F.upd(ze, MH[j] - MR[j], SR[j] ** 2 + SH[j] ** 2)
                else:
                    F.upd(z + ze, Y[j] - MR[j], SR[j] ** 2 + MEAS ** 2)
            if dj is None: continue
            sc = np.max(np.abs(Y[j] - mj) / sj)
            out["err"].append((A_hf if ch == 1 else A_ro).update(sc, qj))
            if ch == 1 and policy == "voir":
                A_ro.update(np.max(np.abs(Y[j] - mrj) / srj), qrj)
                if dj == "A": nA += 1; eA += float(not conform(Y[j]))
                if dj == "R": nR += 1; eR += float(conform(Y[j]))
        z, ze = F.z(order[i]), F.ze()
        if first[i]:
            # first-article part: gauged, its cross-fitted scores join the calibrators, HF evaluated (O1 + O3)
            m1, s1, m2, s2 = oof[i]
            md, vd = F.pred(z) if filt else (np.zeros(2), np.zeros(2)); me, ve = F.pred(z + ze) if filt else (np.zeros(2), np.zeros(2))
            s_r = np.sqrt(s1 ** 2 + MEAS ** 2 + ve); s_h = np.sqrt(s2 ** 2 + MEAS ** 2 + vd)
            sc_r = np.max(np.abs(Y[i] - m1 - me) / s_r); sc_h = np.max(np.abs(Y[i] - m2 - md) / s_h)
            if A_ro is None:
                A_ro = ACI(alpha / 2, [sc_r], gamma, adaptive=aci and not static); A_hf = ACI(alpha / 2, [sc_h], gamma, adaptive=aci and not static)
                if static: A_ro.w = A_hf.w = 10 ** 9
            else:
                A_ro.s.append(sc_r); A_hf.s.append(sc_h)
            qh0 = A_hf.q() if len(A_hf.s) > 20 else np.inf
            dh = "?" if not np.isfinite(qh0) else ("A" if np.all((m2 + md - qh0 * s_h >= LO) & (m2 + md + qh0 * s_h <= HI))
                                                   else ("R" if np.any((m2 + md + qh0 * s_h < LO) | (m2 + md - qh0 * s_h > HI)) else "?"))
            if dh == "A": nA += 1; eA += float(not conform(Y[i]))
            if dh == "R": nR += 1; eR += float(conform(Y[i]))
            pend.append((i + delay, i, z, ze, 1, None, None, None, None, None, None, None))
            continue
        if pilot_order is not None and order[i] <= pilot_order:
            continue
        if filt: md, vd = F.pred(z); me, ve = F.pred(z + ze)
        else: md = vd = me = ve = np.zeros(2)
        mr = MR[i] + me; sr = np.sqrt(sr0[i] ** 2 + ve)
        mh = MH[i] + md; sh = np.sqrt(sh0[i] ** 2 + vd)
        qr, qh = A_ro.q(), A_hf.q()

        def gate(m, s, q):
            lo, hi = m - q * s, m + q * s
            if np.all((lo >= LO) & (hi <= HI)): return "A"
            if np.any((hi < LO) | (lo > HI)): return "R"
            return "?"

        def p_split(m, s, half):
            accept = norm.cdf((HI - half - m) / s) - norm.cdf((LO + half - m) / s)
            pa = np.prod(np.clip(accept, 0, 1) if specifications is not None else accept)
            pn = np.prod(norm.cdf((HI + half - m) / s) - norm.cdf((LO - half - m) / s))
            return float(np.clip(pa, 0, 1)), float(np.clip(1 - pn, 0, 1))

        d_ = gate(mr, sr, qr); ch, mu, sd, q, esc = 0, mr, sr, qr, False
        if d_ == "?" and policy != "ro_only":
            if policy == "voi":
                pa, pr = p_split(mr, np.sqrt(SR[i] ** 2 + ve), qh * sh); v = C_H * (pa + pr)
            elif policy == "voir":
                pa, pr = p_split(mr, np.sqrt(SR[i] ** 2 + ve), qh * sh)
                rA = (eA + 1) / (nA + 2 / alpha); rR = (eR + 1) / (nR + 2 / alpha)
                v = pa * (C_H - C_FA * rA) + pr * (C_H - C_FR * rR)
            elif policy == "random": v = C_H * rng.random()
            else: v = np.inf
            quota_available = hard_quota is None or calls < int(hard_quota * (len(out["dec"])+1) + 1e-12)
            if quota_available and v > lam + (C_HF if policy in ("voi", "voir") else 0.0):
                calls += 1
                esc = True; ch, mu, sd, q = 1, mh, sh, qh; d_ = gate(mh, sh, qh)
            if d_ == "?": d_ = "H"
            lam = max(0.0, lam + 0.05 * C_H * (float(esc) - budget))
        elif d_ == "?": d_ = "H"
        out["dec"].append(d_); out["good"].append(bool(conform(Y[i]))); out["esc"].append(esc); out["o"].append(order[i])
        pend.append((i + delay, i, z, ze, ch, mu, sd, q, mr, sr, qr, d_))
    dec = np.array(out["dec"]); g = np.array(out["good"]); esc = np.array(out["esc"]); n = len(dec)
    FA = int(np.sum((dec == "A") & ~g)); FR = int(np.sum((dec == "R") & g)); H = int(np.sum(dec == "H"))
    res = dict(n=n, bad=float(100 * (~g).mean()), acc=float(100 * (dec == "A").mean()), rej=float(100 * (dec == "R").mean()),
                hold=float(100 * H / n), FA=FA, FR=FR, esc=float(100 * esc.mean()), miscov=float(100 * np.mean(out["err"])),
                cost=float((C_FA * FA + C_FR * FR + C_H * H + C_HF * esc.sum()) / n),
                dec_yield=float(100 * np.isin(dec[esc], ["A", "R"]).mean()) if esc.any() else 0.0)
    if per_part:
        res["part_cost"] = (C_FA * ((dec == "A") & ~g) + C_FR * ((dec == "R") & g) + C_H * (dec == "H") + C_HF * esc).astype(float).tolist()
        res["block"] = [int(o) for o in out["o"]]
        res["dec"] = dec.tolist(); res["good"] = g.tolist()
    return res



V = dict([("Static RO gate", dict(policy="ro_only", filt=False, aci=False, static=True)),
          ("RO + ACI", dict(policy="ro_only", filt=False)),
          ("RO + ACI + residual filter", dict(policy="ro_only", context=False)),
          ("RO + ACI + contextual filter", dict(policy="ro_only")),
          ("Escalate all ambiguous", dict(policy="all", budget=1.0)),
          ("Random escalation", dict(policy="random")),
          ("Hold-only VoI", dict(policy="voi")),
          ("Full framework (VoI-R)", dict(policy="voir"))])

if __name__ == "__main__":
    geoms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["concave", "convex"]
    n0s = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [20, 30, 40, 50]
    names = sys.argv[4].split("|") if len(sys.argv) > 4 else list(V)
    res = {}
    for g in geoms:
        d = D0[D0.geometry == g].reset_index(drop=True)
        for n0 in n0s:
            for nm in names:
                m = run(d, n0=n0, **V[nm])
                res.setdefault(nm, []).append(dict(geom=g, n0=n0, **m))
                print(g, n0, nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    json.dump(res, open(sys.argv[5] if len(sys.argv) > 5 else "exp9.json", "w"), indent=1)
