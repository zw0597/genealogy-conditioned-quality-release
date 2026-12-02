"""Exp. 7: validation on real production data (TubeBEND rotary draw bending, Univ. Siegen).

318 tubes bent in chronological order on an industrial rotary draw bending machine under a
design of experiments over seven machine settings.  Quality characteristics per tube:
  y1 = maximum ovality (out-of-roundness) along the bent arc  [-]   USL = 0.050
  y2 = bend angle after springback (end of measured arc)      [deg]  44.85 +/- 1.0
The arc ovality profile (45 points) is the field quantity of the RO channel.

Channels (no FE model of the machine is public, so the second channel is data-based):
  RO   : POD-GP of the ovality field + GP of the angle, inputs = 7 machine settings (pre-process)
  HF   : in-process-informed GP: settings + 24 load/torque features recorded during bending;
         available only after the cycle (service time), more informative.
Twin layer reused from the paper: decomposed residual filter with context
(global drift, tube batch of 20 consecutive tube numbers, setup family), per-channel ACI on the
max-score, VoI arbitration with dual price and budget, gauged results returned with delay D.
"""
import numpy as np, pandas as pd, json, sys, warnings
from functools import lru_cache
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from scipy.stats import norm
warnings.filterwarnings("ignore")

R = pd.read_csv("tubebend_summary.csv")
P = np.load("tubebend_profiles.npy")[:, :45]          # ovality profile along the arc
ok = R["comment"].isna().values & ~R.filter(like="L").isna().any(axis=1).values
R, P = R[ok].reset_index(drop=True), P[ok]
SET = ['Pressure-die lateral position', 'Pressure-die distance', 'Pressure-die boost', 'Mandrel position',
       'Mandrel retraction timing', 'Collet boost', 'Clamp-die lateral position']
LOADS = ["L%d" % j for j in range(10)]          # 6 sensor loads + 4 machine torque maxima
Xs = R[SET].values.astype(float)
Xl = np.hstack([Xs, R[LOADS].values.astype(float)])
Y = np.column_stack([R["oor_max"].values, R["arc_end"].values])
N = len(Y)
LO = np.array([-np.inf, 44.85 - 1.0]); HI = np.array([0.050, 44.85 + 1.0])
MEAS = np.array([0.0005, 0.01])                        # gauge repeatability (assumed)
C_FA, C_FR, C_H, C_HF = 50.0, 5.0, 1.5, 0.3
batch = (R["tube"].values.astype(int) - 1) // 20
fam = pd.factorize(R[['Pressure-die distance', 'Pressure-die boost']].astype(str).agg("|".join, axis=1))[0]


def conform(y):
    return np.all((y >= LO) & (y <= HI), axis=-1)


def nrm(X, ref):
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    return (X - mu) / sd


def gp(X, y):
    k = C(1.0) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) + WhiteKernel(0.05, (1e-5, 1.0))
    sc = y.std() + 1e-12; m = y.mean()
    g = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=1, random_state=0).fit(X, (y - m) / sc)
    return lambda Z: tuple(np.asarray(v) * s + o for v, s, o in zip(g.predict(Z, return_std=True), (sc, sc), (m, 0)))


class ROChannel:
    """POD-GP of the ovality field, QoI by Monte Carlo through max(.); GP for the angle."""
    def __init__(self, X, Pf, ang, energy=0.999, nmc=200, seed=0):
        self.Xref = X; Z = nrm(X, X)
        self.mean = Pf.mean(0); U, s, Vt = np.linalg.svd(Pf - self.mean, full_matrices=False)
        r = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), energy) + 1); self.V = Vt[:r]
        A = (Pf - self.mean) @ self.V.T
        self.g = [gp(Z, A[:, j]) for j in range(r)]; self.ga = gp(Z, ang)
        self.rng = np.random.default_rng(seed); self.nmc = nmc; self.r = r

    def predict(self, X):
        Z = nrm(X, self.Xref)
        ms = [g(Z) for g in self.g]; M = np.column_stack([m for m, s in ms]); S = np.column_stack([s for m, s in ms])
        eps = self.rng.standard_normal((self.nmc, len(X), self.r))
        F = self.mean + (M[None] + S[None] * eps) @ self.V          # (nmc, n, 45)
        q = F.max(-1)
        ma, sa = self.ga(Z)
        return np.column_stack([q.mean(0), ma]), np.column_stack([q.std(0), sa])


class SensorChannel:
    """In-process-informed channel: GP on settings + recorded load/torque features."""
    def __init__(self, X, y):
        self.Xref = X; Z = nrm(X, X); self.g = [gp(Z, y[:, k]) for k in range(y.shape[1])]

    def predict(self, X):
        Z = nrm(X, self.Xref); o = [g(Z) for g in self.g]
        return np.column_stack([m for m, s in o]), np.column_stack([s for m, s in o])


class Filter:
    """Decomposed residual filter per characteristic: theta = [g, batch effects, family effects, eps]."""
    def __init__(self, nb, nf, scale, decompose=True, context=True):
        self.nb, self.nf, self.dec, self.ctx = nb, nf, decompose, context
        n = 1 + nb + nf + 1
        self.mu = np.zeros((2, n)); self.P = np.zeros((2, n, n))
        for k in range(2):
            self.P[k] = np.diag(np.r_[1.0, np.full(nb, 0.5), np.full(nf, 0.5), 1.0]) * scale[k] ** 2
        self.Q = np.diag(np.r_[0.002, np.zeros(nb + nf), 0.001])
        self.scale = scale

    def z(self, b, f):
        z = np.zeros(self.mu.shape[1]); z[0] = 1
        if self.ctx: z[1 + b] = 1; z[1 + self.nb + f] = 1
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
    def __init__(self, a, init, gamma=0.005, window=150, adaptive=True):
        self.a = self.at = a; self.s = list(init); self.g = gamma; self.w = window; self.ad = adaptive

    def q(self):
        s = np.asarray(self.s[-self.w:]); lev = np.clip(1 - self.at, 0, 1)
        return np.inf if lev >= 1 else float(np.quantile(s, min(1.0, np.ceil((len(s) + 1) * lev) / len(s))))

    def update(self, sc, q):
        e = float(sc > q)
        if self.ad: self.at += self.g * (self.a - e)
        self.s.append(sc); return e


def gate(m, s, q):
    lo, hi = m - q * s, m + q * s
    if np.all((lo >= LO) & (hi <= HI)): return "A"
    if np.any((hi < LO) | (lo > HI)): return "R"
    return "?"


def p_dec_split(m, s, half):
    pa, pn = 1.0, 1.0
    for k in range(2):
        if np.isfinite(LO[k]):
            pa *= norm.cdf((m[k] - half[k] - LO[k]) / s[k]); pn *= norm.cdf((m[k] + half[k] - LO[k]) / s[k])
        if np.isfinite(HI[k]):
            pa *= norm.cdf((HI[k] - half[k] - m[k]) / s[k]); pn *= norm.cdf((HI[k] + half[k] - m[k]) / s[k])
    return float(np.clip(pa, 0, 1)), float(np.clip(1 - pn, 0, 1))


def p_dec(m, s, half):
    pa, pn = 1.0, 1.0
    for k in range(2):
        if np.isfinite(LO[k]):
            pa *= norm.cdf((m[k] - half[k] - LO[k]) / s[k]); pn *= norm.cdf((m[k] + half[k] - LO[k]) / s[k])
        if np.isfinite(HI[k]):
            pa *= norm.cdf((HI[k] - half[k] - m[k]) / s[k]); pn *= norm.cdf((HI[k] + half[k] - m[k]) / s[k])
    return float(np.clip(pa + 1 - pn, 0, 1))


@lru_cache(maxsize=4)
def prepare(n0, seed):
    rng = np.random.default_rng(seed)
    tr = np.arange(n0)
    ro = ROChannel(Xs[tr], P[tr], Y[tr, 1], seed=seed)
    hf = SensorChannel(Xl[tr], Y[tr])
    mr_all, sr_all = ro.predict(Xs); mh_all, sh_all = hf.predict(Xl)
    # out-of-fold commissioning scores (5-fold cross-fitting) initialise the calibrators
    oof_m1, oof_s1, oof_m2, oof_s2 = (np.zeros((n0, 2)) for _ in range(4))
    folds = np.array_split(rng.permutation(n0), 5)
    for f in folds:
        trf = np.setdiff1d(np.arange(n0), f)
        a_ = ROChannel(Xs[trf], P[trf], Y[trf, 1], seed=seed); b_ = SensorChannel(Xl[trf], Y[trf])
        oof_m1[f], oof_s1[f] = a_.predict(Xs[f]); oof_m2[f], oof_s2[f] = b_.predict(Xl[f])
    return (mr_all, sr_all, mh_all, sh_all), (oof_m1, oof_s1, oof_m2, oof_s2), rng.bit_generator.state


def run(n0=80, alpha=0.10, policy="voi", filt=True, aci=True, decompose=True, context=True, budget=0.20,
        delay=3, seed=0, static=False, gamma=0.005, lam0=0.0, hard_quota=None, per_part=False):
    rng = np.random.default_rng(seed)
    predictions, commissioning, rng_state = prepare(n0, seed)
    rng.bit_generator.state = rng_state
    mr_all, sr_all, mh_all, sh_all = predictions
    oof_m1, oof_s1, oof_m2, oof_s2 = commissioning
    m1, s1, m2, s2 = oof_m1, oof_s1, oof_m2, oof_s2
    Ycal = Y[:n0]
    scale = (Ycal - m1).std(0)
    F = Filter(batch.max() + 1, fam.max() + 1, scale, decompose, context)
    s1 = np.sqrt(s1 ** 2 + MEAS ** 2); s2 = np.sqrt(s2 ** 2 + MEAS ** 2)
    sc_ro = np.max(np.abs(Ycal - m1) / s1, 1); sc_hf = np.max(np.abs(Ycal - m2) / s2, 1)
    A_ro = ACI(alpha / 2, sc_ro, gamma=gamma, adaptive=aci and not static); A_hf = ACI(alpha / 2, sc_hf, gamma=gamma, adaptive=aci and not static)
    if static: A_ro.w = A_hf.w = 10 ** 9
    tau2 = np.zeros(2)
    if filt:   # commissioning residuals initialise the filter
        for i in range(n0):
            z, ze = F.z(batch[i], fam[i]), F.ze()
            F.upd(z, Y[i] - mh_all[i], sh_all[i] ** 2 + MEAS ** 2)
            F.upd(ze, mh_all[i] - mr_all[i], sr_all[i] ** 2 + sh_all[i] ** 2)
    lam, pend = lam0, []
    nA = eA = nR = eR = 0.0
    out = dict(dec=[], chan=[], err=[], good=[], esc=[], miss=[])
    calls = 0
    for i in range(n0, N):
        while pend and pend[0][0] <= i:
            _, j, z, ze, ch, mj, sj, qj = pend.pop(0)
            if filt:
                if ch == 1 or not decompose:
                    F.upd(z, Y[j] - mh_all[j], sh_all[j] ** 2 + MEAS ** 2)
                    if decompose: F.upd(ze, mh_all[j] - mr_all[j], sr_all[j] ** 2 + sh_all[j] ** 2)
                else:
                    F.upd(z + ze, Y[j] - mr_all[j], sr_all[j] ** 2 + MEAS ** 2)
            sc = np.max(np.abs(Y[j] - mj) / sj)
            out["err"].append((A_hf if ch == 1 else A_ro).update(sc, qj))
            if ch == 1 and policy == "voir":
                srj = np.sqrt(sr_all[j] ** 2 + MEAS ** 2)
                A_ro.update(np.max(np.abs(Y[j] - mr_all[j]) / srj), A_ro.q())       # shadow RO score
                dj = out["dec"][j - n0]
                if dj == "A": nA += 1; eA += float(not conform(Y[j]))
                if dj == "R": nR += 1; eR += float(conform(Y[j]))
        z, ze = F.z(batch[i], fam[i]), F.ze()
        if filt:
            md, vd = F.pred(z); me, ve = F.pred(z + ze)
        else:
            md = vd = me = ve = np.zeros(2)
        mr = mr_all[i] + me; sr = np.sqrt(sr_all[i] ** 2 + ve + MEAS ** 2)
        mh = mh_all[i] + md; sh = np.sqrt(sh_all[i] ** 2 + vd + MEAS ** 2)
        qr, qh = A_ro.q(), A_hf.q()
        d = gate(mr, sr, qr); ch, mu, sd, q, esc = 0, mr, sr, qr, False
        if d == "?" and policy != "ro_only":
            if policy == "voi":
                v = C_H * p_dec(mr, np.sqrt(sr_all[i] ** 2 + ve), qh * sh)
            elif policy == "voir":
                pA, pR = p_dec_split(mr, np.sqrt(sr_all[i] ** 2 + ve), qh * sh)
                rA = (eA + 1) / (nA + 2 / alpha); rR = (eR + 1) / (nR + 2 / alpha)
                v = pA * (C_H - C_FA * rA) + pR * (C_H - C_FR * rR)
            elif policy == "random":
                v = C_H * rng.random()
            else:
                v = np.inf
            quota_available = hard_quota is None or calls < int(hard_quota * (i-n0+1) + 1e-12)
            if quota_available and v > lam + (C_HF if policy in ("voi", "voir") else 0.0):
                calls += 1
                esc = True; ch, mu, sd, q = 1, mh, sh, qh; d = gate(mh, sh, qh)
            if d == "?": d = "H"
            lam = max(0.0, lam + 0.05 * C_H * (float(esc) - budget))
        elif d == "?":
            d = "H"
        out["dec"].append(d); out["chan"].append(ch); out["good"].append(bool(conform(Y[i]))); out["esc"].append(esc)
        pend.append((i + delay, i, z, ze, ch, mu, sd, q))
    dec = np.array(out["dec"]); g = np.array(out["good"]); esc = np.array(out["esc"])
    FA = int(np.sum((dec == "A") & ~g)); FR = int(np.sum((dec == "R") & g)); H = int(np.sum(dec == "H"))
    n = len(dec)
    res = dict(n=n, bad=float(100 * (~g).mean()), acc=float(100 * (dec == "A").mean()), hold=float(100 * H / n),
                FA=FA, FR=FR, esc=float(100 * esc.mean()), miscov=float(100 * np.mean(out["err"])),
                cost=float((C_FA * FA + C_FR * FR + C_H * H + C_HF * esc.sum()) / n),
                dec_yield=float(100 * np.isin(dec[esc], ["A", "R"]).mean()) if esc.any() else 0.0)
    if per_part:
        res["part_cost"] = (C_FA * ((dec == "A") & ~g) + C_FR * ((dec == "R") & g) + C_H * (dec == "H") + C_HF * esc).astype(float).tolist()
        res["block"] = [k // 20 for k in range(n)]
        res["dec"] = dec.tolist(); res["good"] = g.tolist()
    return res



def accuracy(n0=80):
    """Hold-out accuracy of the two channels on the post-commissioning tubes."""
    tr = np.arange(n0); te = np.arange(n0, N)
    ro = ROChannel(Xs[tr], P[tr], Y[tr, 1]); hf = SensorChannel(Xl[tr], Y[tr])
    m1, s1 = ro.predict(Xs[te]); m2, s2 = hf.predict(Xl[te])
    out = {}
    for nm, m, s in [("RO", m1, s1), ("Sensor", m2, s2)]:
        e = Y[te] - m
        out[nm] = dict(mae=np.abs(e).mean(0).tolist(), cov90=(np.abs(e) <= 1.645 * np.sqrt(s ** 2 + MEAS ** 2)).mean(0).tolist())
    return out, ro.r


if __name__ == "__main__":
    res = {}
    acc, r = accuracy(80); res["accuracy"] = acc; res["pod_rank"] = r
    print("accuracy", acc, "POD rank", r, "N", N, "bad%", 100 * (~conform(Y)).mean(), flush=True)
    V = [("Static RO gate", dict(policy="ro_only", filt=False, aci=False, static=True)),
         ("RO + ACI", dict(policy="ro_only", filt=False)),
         ("RO + ACI + residual filter", dict(policy="ro_only", filt=True, context=False)),
         ("RO + ACI + contextual filter", dict(policy="ro_only", filt=True, context=True)),
         ("Escalate all ambiguous", dict(policy="all", filt=True, context=False, budget=1.0)),
         ("Random escalation", dict(policy="random", filt=True, context=False)),
         ("Hold-only VoI", dict(policy="voi", filt=True, context=False)),
         ("Full framework (VoI-R)", dict(policy="voir", filt=True, context=False))]
    grid = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [70, 80, 90, 100, 110, 120]
    for n0 in grid:
        for name, cfg in V:
            m = run(n0=n0, **cfg)
            res.setdefault(name, []).append(dict(n0=n0, **m))
            print(n0, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    json.dump(res, open(sys.argv[2] if len(sys.argv) > 2 else "exp7_real.json", "w"), indent=1)
