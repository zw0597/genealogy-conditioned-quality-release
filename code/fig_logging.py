"""Read-only logging helpers for the manuscript figures (figures_main.py).

Nothing here changes a computation or a random stream: the logging filter is a subclass of
twin_ops.DecompKF whose methods call the parent implementation unchanged and only copy the
returned arrays into a list. It is installed by temporarily rebinding the name
twin_ops.DecompKF while one run_gate call executes, and restored afterwards.

Per main-loop part i, run_gate evaluates (in this order) predictive(i): z_delta(ctx(i)), z_eps(),
pred(zd) -> (md, vd), pred(zd + ze); possibly pred(ze) for the VoI score; pred(ze) for eps_hat;
and exactly once z_delta(ctx(i), global_only=True). The global-only call happens only in the
main loop (n_commission <= i < N), so appending the most recent pred(zd) result at that call
yields one (md, vd) record per released part, i.e. the plant-HF discrepancy predicted at release.
"""
from contextlib import contextmanager

import numpy as np

import twin_ops as twin


class LoggingDecompKF(twin.DecompKF):
    log = None            # class-level list, set by logging_filter()

    def z_delta(self, ctx, global_only=False):
        z = super().z_delta(ctx, global_only)
        if global_only:
            if LoggingDecompKF.log is not None:
                LoggingDecompKF.log.append(self._last_zd_pred)
        else:
            self._last_zd = z
        return z

    def pred(self, z):
        m, v = super().pred(z)
        if z is getattr(self, "_last_zd", None):
            self._last_zd_pred = (np.array(m, copy=True), np.array(v, copy=True))
        return m, v


@contextmanager
def logging_filter():
    """Within the block, run_gate builds LoggingDecompKF instead of DecompKF; yields the log list."""
    orig = twin.DecompKF
    LoggingDecompKF.log = []
    twin.DecompKF = LoggingDecompKF
    try:
        yield LoggingDecompKF.log
    finally:
        twin.DecompKF = orig
        LoggingDecompKF.log = None
