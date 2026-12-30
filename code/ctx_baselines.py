"""Protocol 27 (SUPPLEMENT_PROTOCOL_27.md): two further context estimators.

ctx_rw  - Kalman filter on the filter's regressors in which every state (global and entity) follows a random walk
          with one common step variance and one common prior (recursive Bayesian context-state estimation in the
          spirit of Tan et al., 2020).
rls_cw  - recursive least squares with block-wise (vector) forgetting: phi_g on the global block, phi_e on the entity
          blocks; predictive variance added to the interval.
Scalar versions plug into cmp_release / pharma_release (pred -> (mean, var), update(i, r, R)); three-characteristic
versions plug into baselines_corr for the spinning line (pred, pred_var, update(i, r)).
"""
import numpy as np

N_GLOBAL_CP = 4     # CMP: intercept + 3 wear slopes; tablets: intercept + 3 strength offsets
N_GLOBAL_SPIN = 2   # spinning line: intercept + global wear slope


class CtxRW:
    def __init__(self, des, s0, p0=1.0, q=1e-3):
        self.des = des; self.m = np.zeros(des.p); self.P = np.eye(des.p) * (p0 * s0) ** 2; self.qv = q * s0 ** 2

    def pred(self, i):
        z = self.des.z(i); return z @ self.m, float(z @ self.P @ z)

    def update(self, i, r, R):
        z = self.des.z(i); P = self.P + np.eye(len(self.m)) * self.qv; Pz = P @ z; k = Pz / (z @ Pz + R)
        self.m = self.m + k * (r - z @ self.m); self.P = P - np.outer(k, Pz)


class RLSBlock:
    def __init__(self, des, s0, phi_g=0.995, phi_e=1.0, p0=1.0, var=True, n_global=N_GLOBAL_CP):
        self.des = des; self.p0, self.var = p0, var; p = des.p
        self.phi = np.full(p, phi_e); self.phi[:n_global] = phi_g; self.phi_g = phi_g
        self.beta = np.zeros(p); self.P = np.eye(p) * p0; self.s2 = s0 ** 2

    def pred(self, i):
        z = self.des.z(i); return z @ self.beta, (float(z @ self.P @ z) * self.s2 if self.var else 0.0)

    def update(self, i, r, R):
        z = self.des.z(i); Pz = self.P @ z; S = 1.0 + z @ Pz; e = r - z @ self.beta
        self.s2 = self.phi_g * self.s2 + (1 - self.phi_g) * e ** 2 / S
        k = Pz / S; self.beta = self.beta + k * e
        f = 1.0 / np.sqrt(self.phi); P = (self.P - np.outer(k, Pz)) * f[:, None] * f[None, :]
        s = np.minimum(1.0, np.sqrt(self.p0 / np.maximum(np.diag(P), 1e-300)))
        P = P * s[:, None] * s[None, :]; self.P = 0.5 * (P + P.T)


# ----------------------------------------------------------------------------- spinning line (3 characteristics)
class SpinCtxRW:
    def __init__(self, L, p0=10.0, q=1e-3):
        import baselines_corr as B
        self.x, self.p = B._design(L); self.p0, self.q = p0, q
        self.beta = np.zeros((self.p, 3)); self.P = np.eye(self.p) * p0

    def pred(self, i):
        return self.x(i) @ self.beta

    def pred_var(self, i):
        s2 = getattr(self, "s2", None); x = self.x(i)
        return np.zeros(3) if s2 is None else float(x @ self.P @ x) * s2

    def update(self, i, r):
        x = self.x(i); P = self.P + np.eye(self.p) * self.q; Px = P @ x; S = 1.0 + x @ Px
        e = np.asarray(r, float) - x @ self.beta
        self.s2 = e ** 2 / S if not hasattr(self, "s2") else 0.995 * self.s2 + 0.005 * e ** 2 / S
        k = Px / S; self.beta = self.beta + np.outer(k, e); P = P - np.outer(k, Px); self.P = 0.5 * (P + P.T)


class SpinRLSBlock:
    def __init__(self, L, phi_g=0.998, phi_e=1.0, p0=10.0):
        import baselines_corr as B
        self.x, self.p = B._design(L); self.p0 = p0
        self.phi = np.full(self.p, phi_e); self.phi[:N_GLOBAL_SPIN] = phi_g; self.phi_g = phi_g
        self.beta = np.zeros((self.p, 3)); self.P = np.eye(self.p) * p0

    def pred(self, i):
        return self.x(i) @ self.beta

    def pred_var(self, i):
        s2 = getattr(self, "s2", None); x = self.x(i)
        return np.zeros(3) if s2 is None else float(x @ self.P @ x) * s2

    def update(self, i, r):
        x = self.x(i); Px = self.P @ x; S = 1.0 + x @ Px; e = np.asarray(r, float) - x @ self.beta
        self.s2 = e ** 2 / S if not hasattr(self, "s2") else self.phi_g * self.s2 + (1 - self.phi_g) * e ** 2 / S
        k = Px / S; self.beta = self.beta + np.outer(k, e)
        f = 1.0 / np.sqrt(self.phi); P = (self.P - np.outer(k, Px)) * f[:, None] * f[None, :]
        s = np.minimum(1.0, np.sqrt(self.p0 / np.maximum(np.diag(P), 1e-300)))
        P = P * s[:, None] * s[None, :]; self.P = 0.5 * (P + P.T)


def install():
    """Register the new methods in the factories of cmp_release (also used by pharma_release) and baselines_corr."""
    import cmp_release as C, baselines_corr as B
    if getattr(C, "_ctx27", False):
        return
    mk_c, mk_b = C.make, B.make

    def make_c(method, des, s0, par):
        if method == "ctx_rw":
            return CtxRW(des, s0, p0=par[0], q=par[1])
        if method == "rls_cw":
            return RLSBlock(des, s0, phi_g=par[0], phi_e=par[1], p0=par[2])
        return mk_c(method, des, s0, par)

    def make_b(kind, L, **kw):
        if kind == "ctx_rw":
            return SpinCtxRW(L, **kw)
        if kind == "rls_cw":
            return SpinRLSBlock(L, **kw)
        return mk_b(kind, L, **kw)
    C.make, B.make, C._ctx27 = make_c, make_b, True
