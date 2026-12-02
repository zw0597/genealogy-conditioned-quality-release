"""Adaptive-discount genealogy filter (AD-GF), protocol 16.

A genealogy-conditioned random-effects filter in which every block of the state (global offset and wear
slopes; each entity type) has its own discount factor (component discounting of dynamic linear models,
West & Harrison 1997): before each update the covariance of block b is inflated by 1/delta_b, so that
entity effects may drift and are forgotten at a block-specific rate; the diagonal of the covariance is
capped at the prior variance, so that unobserved entities do not wind up. A bank of such filters with
different discounts and prior scales is combined by online Bayesian model averaging with forgetting
weights on the predictive log density of each measured residual; the mixture mean and variance are passed
to the release gate. The observation-noise variance is estimated online from the innovations.
"""
import numpy as np

# pre-specified bank (protocol 16)
DELTA_GLOBAL = (0.999, 0.99)
DELTA_ENTITY = (1.0, 0.998, 0.99)
PRIOR_SCALE = (0.5, 1.0, 2.0)
LAMBDA_W = 0.99          # forgetting of the model weights
NU_S2 = 0.005            # step of the online noise-variance estimate


class DiscountFilter:
    """One member: single output, design x(i) in R^p, blocks [(slice, prior_sd_rel, delta)]."""

    def __init__(self, p, blocks, s0, prior_scale):
        self.m = np.zeros(p); pv = np.zeros(p); self.sc = np.ones(p)
        for sl, c, d in blocks:
            pv[sl] = (c * prior_scale * s0) ** 2; self.sc[sl] = 1.0 / np.sqrt(d)
        self.P = np.diag(pv); self.cap = pv.copy(); self.s2 = s0 ** 2; self.s2_floor = 0.05 * s0 ** 2

    def _prior_step(self):
        P = self.P * self.sc[:, None] * self.sc[None, :]
        s = np.minimum(1.0, np.sqrt(self.cap / np.maximum(np.diag(P), 1e-300)))
        return P * s[:, None] * s[None, :]

    def _cache(self):
        if getattr(self, "Pd", None) is None:
            self.Pd = self._prior_step()
        return self.Pd

    def pred(self, x):
        Pd = self._cache(); nz = np.flatnonzero(x); xn = x[nz]
        return float(xn @ self.m[nz]), float(xn @ Pd[np.ix_(nz, nz)] @ xn)

    def update(self, x, r):
        Pd = self._cache(); nz = np.flatnonzero(x); xn = x[nz]
        mu = float(xn @ self.m[nz]); Px = Pd[:, nz] @ xn; v = float(xn @ Px[nz])
        e = r - mu; S = v + self.s2
        lp = -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        k = Px / S
        self.m = self.m + k * e; self.P = Pd - np.outer(k, Px); self.P = 0.5 * (self.P + self.P.T); self.Pd = None
        self.s2 = max((1 - NU_S2) * self.s2 + NU_S2 * max(e * e - v, 0.0), self.s2_floor)
        return lp


class Bank:
    """Online Bayesian model averaging over discount factors and prior scales (single output)."""

    def __init__(self, p, block_def, s0, grid=None):
        """block_def: list of (slice, prior_sd_rel, kind) with kind in {'global', 'entity'}."""
        G = grid or (DELTA_GLOBAL, DELTA_ENTITY, PRIOR_SCALE)
        self.members = []
        for dg in G[0]:
            for de in G[1]:
                for ps in G[2]:
                    blocks = [(sl, c, dg if kind == "global" else de) for sl, c, kind in block_def]
                    self.members.append(DiscountFilter(p, blocks, s0, ps))
        self.logw = np.zeros(len(self.members))

    def weights(self):
        w = np.exp(self.logw - self.logw.max()); return w / w.sum()

    def pred(self, x):
        w = self.weights(); ms, vs = [], []
        for f in self.members:
            mu, v = f.pred(x); ms.append(mu); vs.append(v)
        ms, vs = np.array(ms), np.array(vs); m = float(w @ ms)
        return m, float(w @ (vs + ms ** 2) - m ** 2)

    def update(self, x, r):
        lps = np.array([f.update(x, r) for f in self.members])
        self.logw = LAMBDA_W * self.logw + lps


# ----------------------------------------------------------------------------- spinning-line wrapper (corr interface)
class ADGFSpinning:
    """Correction for twin_ops.run_gate (corr='adgf'): same regressors as the filter, one bank per characteristic."""

    def __init__(self, L, warm=50, grid=None):
        self.grid = grid
        from baselines_corr import _design
        self.x, self.p = _design(L)
        nt = len(np.unique(L["tool"])); nj = len(np.unique(L["lathe"])); nl = len(np.unique(L["lot"]))
        o = 2; self.block_def = [(slice(0, 2), 1.0, "global"), (slice(o, o + nt), 0.5, "entity")]; o += nt
        self.block_def += [(slice(o, o + nj), 0.5, "entity")]; o += nj
        self.block_def += [(slice(o, o + nl), 0.7, "entity")]; o += nl
        self.block_def += [(slice(o, self.p), 0.4, "entity")]
        self.warm = warm; self.buf = []; self.banks = None

    def _init(self):
        R = np.array([r for _, r in self.buf]); s0 = R.std(0) + 1e-12
        self.banks = [Bank(self.p, self.block_def, float(s0[k]), self.grid) for k in range(R.shape[1])]
        for i, r in self.buf:
            self._upd(i, r)

    def _upd(self, i, r):
        x = self.x(i)
        for k, b in enumerate(self.banks):
            b.update(x, float(r[k]))

    def pred(self, i):
        if self.banks is None:
            return np.zeros(3)
        x = self.x(i); return np.array([b.pred(x)[0] for b in self.banks])

    def pred_var(self, i):
        if self.banks is None:
            return np.zeros(3)
        x = self.x(i); return np.array([b.pred(x)[1] for b in self.banks])

    def update(self, i, r):
        r = np.asarray(r, float)
        if self.banks is None:
            self.buf.append((i, r))
            if len(self.buf) >= self.warm:
                self._init()
            return
        self._upd(i, r)
