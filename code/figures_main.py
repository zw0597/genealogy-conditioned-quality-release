"""Data figures of the manuscript (F3, F4, F5, F6, F7, F8, F9).

usage (from this folder):  OMP_NUM_THREADS=1 python figures_main.py F3 F4 F5 F6 F7 F8 F9
PDFs go to $FIG_OUT (default code/figs_main/), 200-dpi PNG previews to $FIG_PREVIEW.

Provenance. F5, F6, F8, F9 restate published comparisons: every plotted number is recomputed from the
per-seed result files with the same estimator as the table generator (tables_supp8.py, tables_supp15.py,
tables_supp18.py), and the formatted values are asserted to appear verbatim in the paper's tables.
F3 and F7 are illustrative re-runs of one evaluation seed with the existing code and configuration; the
re-run's cost per part/wafer is compared with the stored per-seed result and the figure is not written if
they differ. F4 redraws fig6_backfeeding.pdf (figures.py, fig6) from the same stored runs with the same
expressions (the plotted arrays are asserted to equal those computed with figures.roll). No existing code
or result file is modified; logging is read-only (fig_logging.py).

Style: plain process-control figure style (full box, inward ticks, Times 8 pt, black/grey, one accent colour
for the proposed estimator and a second one only where a second method must be distinguished).
"""
import glob
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import ticker
from scipy.stats import t as tdist, chi2

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
PAPER = Path(os.environ.get("TAB_DIR", HERE / "tables_tex"))
FIGS = Path(os.environ.get("FIG_OUT", HERE / "figs_main"))
PREV = Path(os.environ.get("FIG_PREVIEW", HERE / "figs_main" / "preview"))
FIGS.mkdir(parents=True, exist_ok=True); PREV.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W1, W2 = 88 * MM, 180 * MM
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.weight": "normal", "axes.titleweight": "normal",
         "axes.linewidth": 0.5, "axes.edgecolor": "k", "axes.labelcolor": "k", "text.color": "k",
         "axes.spines.top": True, "axes.spines.right": True,
         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
         "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
         "xtick.minor.visible": False, "ytick.minor.visible": False,
         "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.labelpad": 3, "axes.titlepad": 3,
         "lines.linewidth": 0.9, "lines.markersize": 3.5, "lines.markeredgewidth": 0.6,
         "errorbar.capsize": 1.5, "axes.grid": False, "axes.axisbelow": False,
         "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1.0, "legend.edgecolor": "k",
         "legend.facecolor": "w", "legend.shadow": False, "legend.borderpad": 0.35, "legend.labelspacing": 0.25,
         "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.6, "legend.columnspacing": 1.0,
         "axes.unicode_minus": True, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42}
plt.rcParams.update(STYLE)

ACC = "#1f4e9a"        # proposed estimator (filter)
VER = "#c4511b"        # second method, only where it must be distinguished in the same axes
GREY = "#808080"       # reference method / secondary data
LGREY = "#b3b3b3"      # light data points
BAND = "#d9d9d9"       # neutral uncertainty band
BAND_A = 0.18          # alpha of the accent-tinted band
EB = dict(fmt="none", elinewidth=0.6, capsize=1.5, capthick=0.6)
UM = "µm"


def save(fig, k, name):
    pdf = FIGS / ("main_F%d_%s.pdf" % (k, name)); png = PREV / ("main_F%d_%s.png" % (k, name))
    fig.savefig(pdf); fig.savefig(png, dpi=200)
    plt.close(fig); print("wrote", pdf, "and", png)


def legend(ax, *a, **k):
    lg = ax.legend(*a, **k)
    lg.get_frame().set_linewidth(0.4)
    return lg


def plabel(fig, ax, s, x=0.012):
    """Panel label in plain 8 pt at the left figure margin, level with the top of the axes."""
    fig.text(x, ax.get_position().y1, s, ha="left", va="top", fontsize=8)


def tex(name):
    return (PAPER / ("tab_%s.tex" % name)).read_text()


def check_in(s, text, what):
    assert s in text, "%s: %r not found in table" % (what, s)


def _cached(key, fn):
    """Development cache for the slow illustrative re-runs (FIG_CACHE=1). The final figures are made without it,
    so the identity checks inside fn always run for the files that are written to the paper folder."""
    if os.environ.get("FIG_CACHE") != "1":
        return fn()
    p = PREV / ("_cache_%s.pkl" % key)
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn(); p.write_bytes(pickle.dumps(out)); return out


# ============================================================================ F3: tracking on the spinning testbed
def _F3_data():
    import gq_supplement6 as S6
    import twin_ops as twin
    from fig_logging import logging_filter
    seed = 101
    S6.costs(); L = S6.dev_line()
    with logging_filter() as log:
        O = S6.run(L, 200, seed, **S6.VARIANT["final"](None))       # task U_M0_final_s101: costs(), dev_line(), run(L, 200, s, **VARIANT)
    m = S6.stats(O, L)
    st = json.loads((HERE / "results/supp6/U_M0_final_s101.json").read_text())["m"]
    print("F3 identity: re-run cost per part %r, stored results/supp6/U_M0_final_s101.json m.cost %r" % (m["cost"], st["cost"]))
    assert m["cost"] == st["cost"], "re-run does not reproduce the stored cost"
    n0 = 300; N = len(L["i"])
    md = np.full((N, 3), np.nan); vd = np.full((N, 3), np.nan)
    md[n0:] = np.array([a[0] for a in log]); vd[n0:] = np.array([a[1] for a in log])
    # consistency of the log with the returned arrays: mu_ro = ro_mu + mu.(zd + ze), eps_hat = mu.ze
    alt = O["mu_ro"][n0:] - O["ro_mu_final"][n0:] - O["eps_hat"][n0:]
    print("F3 log check: max |logged delta - (mu_ro - ro_mu - eps_hat)| = %.2e" % np.abs(md[n0:] - alt).max())
    assert np.abs(md[n0:] - alt).max() < 1e-9
    keep = {k: L[k] for k in ("i", "spin", "tool", "lot", "lub")}
    keep["Y0"], keep["Yhf0"] = L["Yplant"][:, 0], L["Yhf"][:, 0]
    return dict(L=keep, md=md, vd=vd, meas=O["meas"], mu_ro0=O["mu_ro"][:, 0], ro0=O["ro_mu_final"][:, 0],
                cost=m["cost"], stored=st["cost"])


def F3():
    R = _cached("F3", _F3_data)
    L, md, vd = R["L"], R["md"], R["vd"]
    Y, Yhf = L["Y0"], L["Yhf0"]
    a, b, cell = 1500, 6000, 0
    idx = np.where((L["spin"] == cell) & (L["i"] >= a) & (L["i"] < b))[0]
    um = 1000.0                                                          # mm -> um
    true_d = (Y - Yhf)[idx] * um
    pred_d = md[idx, 0] * um; pred_s = np.sqrt(vd[idx, 0]) * um
    gauged = R["meas"][idx]
    allc = np.where(L["spin"] == cell)[0]
    tool_ch = [j for j in allc[1:][np.diff(L["tool"][allc]) != 0] if a <= j < b]
    lot_ch = [j for j in allc[1:][np.diff(L["lot"][allc]) != 0] if a <= j < b]
    lub_ch = [j + 1 for j in np.where(np.diff(L["lub"]) != 0)[0] if a <= j + 1 < b]
    # soft-sensor errors for h_min: corrected RO channel (mu_ro) and the uncorrected RO prediction
    e_cor = (R["mu_ro0"][idx] - Y[idx]) * um
    e_raw = (R["ro0"][idx] - Y[idx]) * um
    win = 50
    roll = lambda x: np.convolve(np.abs(x), np.ones(win) / win, mode="valid")
    xr = L["i"][idx][win - 1:]
    print("F3 window parts %d-%d, cell S%d: %d parts, %d gauged; tool changes %s; lot changes %s; lubricant changes %s"
          % (a, b, cell + 1, len(idx), gauged.sum(), tool_ch, lot_ch, lub_ch))
    print("F3 MAE h_min in window (um): corrected %.2f, uncorrected %.2f" % (np.abs(e_cor).mean(), np.abs(e_raw).mean()))

    fig = plt.figure(figsize=(W1, 64 * MM))
    l, r = 0.125, 0.955
    ax1 = fig.add_axes([l, 0.475, r - l, 0.495]); ax2 = fig.add_axes([l, 0.125, r - l, 0.315], sharex=ax1)
    x = L["i"][idx]
    ax1.fill_between(x, pred_d - 2 * pred_s, pred_d + 2 * pred_s, color=ACC, alpha=BAND_A, lw=0, zorder=1)
    ax1.scatter(x[~gauged], true_d[~gauged], s=0.9, c=LGREY, lw=0, zorder=2, rasterized=False)
    ax1.scatter(x[gauged], true_d[gauged], s=1.6, c="k", lw=0, zorder=3)
    ax1.plot(x, pred_d, color=ACC, lw=0.9, zorder=4)
    ax2.plot(xr, roll(e_raw), color=GREY, lw=0.9)
    ax2.plot(xr, roll(e_cor), color=ACC, lw=0.9)
    for ax in (ax1, ax2):
        for j in tool_ch:
            ax.axvline(j, color="k", lw=0.4, ls=(0, (1, 1.5)), zorder=0)
    # entity changes as inward ticks: lots on the top axis (black), lubricant batches on the bottom axis (grey)
    ax1.tick_params(axis="x", which="both", top=False, bottom=False, labelbottom=False)
    for j in lot_ch:
        ax1.plot([j, j], [1.0, 0.945], transform=ax1.get_xaxis_transform(), color="k", lw=0.5, clip_on=False, zorder=5)
    for j in lub_ch:
        ax1.plot([j, j], [0.0, 0.055], transform=ax1.get_xaxis_transform(), color=GREY, lw=0.5, clip_on=False, zorder=5)
    ax1.set_ylabel("Mismatch (%s)" % UM)
    ax1.set_ylim(-40, 37)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax2.set_ylabel("MAE (%s)" % UM)
    ax2.set_xlabel("Part index $i$")
    ax2.set_xlim(a, b)
    ax2.set_ylim(0, 21)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(5))
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(500))
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: "%d" % v if v % 1000 == 0 else ""))
    h = [Line2D([], [], ls="", marker="o", ms=1.9, mfc="k", mec="none"),
         Line2D([], [], ls="", marker="o", ms=1.6, mfc=LGREY, mec="none"),
         (Patch(color=ACC, alpha=BAND_A, lw=0), Line2D([], [], color=ACC, lw=0.9))]
    legend(ax1, h, ["gauged", "not gauged", r"prediction $\pm2$ s.d."], loc="lower left", ncol=3, handlelength=1.4,
           columnspacing=0.9, borderaxespad=0.45, bbox_to_anchor=(0.0, 0.065))
    # direct labels at the right end of panel (b)
    ax2.text(5960, 16.9, "uncorrected", ha="right", va="bottom", fontsize=7.5)
    ax2.text(5960, 5.0, "corrected", ha="right", va="bottom", fontsize=7.5)
    plabel(fig, ax1, "(a)"); plabel(fig, ax2, "(b)")
    save(fig, 3, "tracking")
    return dict(cost=R["cost"], stored=R["stored"])


# ============================================================================ F4: residual backfeeding (redraw of fig6)
def _F4_data():
    import figures as FIG                    # the generator of fig6_backfeeding.pdf; only its roll() is used
    plt.rcParams.update(STYLE)               # figures.py sets its own rcParams on import
    K = {}
    for f in glob.glob("results/supp/D_keep_*.pkl"):
        o = pickle.load(open(f, "rb")); K[o["name"]] = o["keep"]
    L = pickle.load(open("data/line_base.pkl", "rb")); Y = L["Yplant"]
    _, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    V = ["Static twin", "Global KF", "Contextual KF", "Full backfeeding (ours)"]
    n0 = 300; idx = np.arange(len(Y))
    out = dict(idx=idx, n0=n0, V=V, a={}, b={}, c={}, d={})
    for v in V:
        k = K[v]
        e = np.abs(Y - k["mu_ro"]); e[:n0] = np.nan
        out["a"][v] = 1e3 * FIG.roll(e[:, 0], 600)[n0:]
        out["b"][v] = FIG.roll(e[:, 2], 600)[n0:]
        err = k["err"].copy(); err[~k["meas"]] = np.nan; err[:n0] = np.nan
        out["c"][v] = 100 * FIG.roll(err, 1500)[n0:]
        hold = (k["dec"] == "H").astype(float); hold[:n0] = np.nan
        out["d"][v] = 100 * FIG.roll(hold, 600)[n0:]
    true_b = L["Yhf"] - P[0]
    for j, (qi, sc) in enumerate([(0, 1e3), (2, 1.0)]):
        out["ef%d" % j] = dict(
            true=sc * FIG.roll(true_b[:, qi], 600),
            eps=sc * K["Decomposed contextual KF"]["eps_hat"][n0:, qi],
            refresh=sc * FIG.roll(K["Full backfeeding (ours)"]["ro_mu"][:, qi] - P[0][:, qi] + K["Full backfeeding (ours)"]["eps_hat"][:, qi], 600)[n0:])
    # identity with the published figure: run figures.fig6 unchanged (PDF to a temporary folder), capture its
    # figure object and compare every plotted data line with the arrays above
    import tempfile
    cap = {}
    orig_close = plt.close
    FIG.OUT = tempfile.mkdtemp(prefix="fig6_check_")
    plt.close = lambda f=None: cap.setdefault("fig", f)
    try:
        FIG.fig6()
    finally:
        plt.close = orig_close
        plt.rcParams.update(STYLE)
    ax6 = cap["fig"].axes[:6]
    nchk = 0
    for p, a6 in zip("abcd", ax6[:4]):
        for j, v in enumerate(V):
            xd, yd = a6.lines[j].get_xdata(), a6.lines[j].get_ydata()
            assert np.array_equal(xd, idx[n0:]) and np.array_equal(yd, out[p][v], equal_nan=True), "F4 (%s) %s differs from fig6" % (p, v)
            nchk += 1
    for j, a6 in enumerate(ax6[4:]):
        q = out["ef%d" % j]
        for kk, (key, xx) in enumerate((("true", idx), ("eps", idx[n0:]), ("refresh", idx[n0:]))):
            assert np.array_equal(a6.lines[kk].get_xdata(), xx) and np.array_equal(a6.lines[kk].get_ydata(), q[key], equal_nan=True)
            nchk += 1
    orig_close(cap["fig"])
    print("F4 identity: %d plotted data series equal those of figures.fig6 (fig6_backfeeding.pdf); sources results/supp/D_keep_*.pkl (%s), "
          "data/line_base.pkl, data/ro_podgp200.pkl" % (nchk, ", ".join(sorted(K))))
    return out


def F4():
    R = _F4_data()
    idx, n0, V = R["idx"], R["n0"], R["V"]
    x = idx[n0:]
    # static twin: grey; global offset KF: black dashed; contextual KF: accent; with unguarded RO refresh: vermillion
    sty = {"Static twin": dict(color=GREY, ls="-"), "Global KF": dict(color="k", ls=(0, (4, 1.6))),
           "Contextual KF": dict(color=ACC, ls="-"), "Full backfeeding (ours)": dict(color=VER, ls="-")}
    lab = {"Static twin": "no correction", "Global KF": "global KF", "Contextual KF": "contextual KF",
           "Full backfeeding (ours)": "with unguarded RO refresh"}
    fig = plt.figure(figsize=(W2, 88 * MM))
    l0, cw, gap = 0.058, 0.255, 0.078
    rows = (0.585, 0.09); hgt = 0.315
    axs = [fig.add_axes([l0 + c * (cw + gap), y0, cw, hgt]) for y0 in rows for c in range(3)]
    for p, ax in zip("abcd", axs[:4]):
        for v in V:
            ax.plot(x, R[p][v], lw=0.9, **sty[v])
    for j, ax in enumerate(axs[4:]):
        q = R["ef%d" % j]
        ax.plot(idx, q["true"], color="k", lw=0.9)
        ax.plot(x, q["eps"], color=ACC, lw=0.9)
        ax.plot(x, q["refresh"], color=VER, lw=0.9, ls=(0, (4, 1.6)))
    axs[2].axhline(2.5, color=GREY, lw=0.5, ls=(0, (4, 2)), zorder=0)
    for ax in axs:
        for tc in range(2400, 12000, 2400):
            ax.axvline(tc, color="k", lw=0.4, ls=(0, (1, 1.5)), zorder=0)
        ax.set_xlim(0, 12300)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(4000))
    for ax in axs[3:]:
        ax.set_xlabel("Part index $i$")
    axs[0].set_ylabel(r"$|h_{\min}-\mu_R|$ (%s)" % UM)
    axs[1].set_ylabel(r"$|U-\mu_R|$ (g mm)")
    axs[2].set_ylabel("Miscoverage (%)")
    axs[3].set_ylabel("Hold rate (%)")
    axs[4].set_ylabel(r"HF$-$RO bias (%s)" % UM)
    axs[5].set_ylabel(r"HF$-$RO bias (g mm)")
    axs[0].set_ylim(0, 18); axs[1].set_ylim(0, 0.5); axs[2].set_ylim(0, 8); axs[3].set_ylim(0, 110)
    axs[4].set_ylim(-7.8, 1.2); axs[5].set_ylim(-0.22, 0.26)
    axs[3].yaxis.set_major_locator(ticker.MultipleLocator(20))
    axs[4].yaxis.set_major_locator(ticker.MultipleLocator(2))
    axs[5].yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    h1 = [Line2D([], [], lw=0.9, **sty[v]) for v in V]
    fig.legend(h1, [lab[v] for v in V], loc="lower center", ncol=4, handlelength=2.2, columnspacing=1.6,
               bbox_to_anchor=(0.5, rows[0] + hgt + 0.012)).get_frame().set_linewidth(0.4)
    h2 = [Line2D([], [], color="k", lw=0.9), Line2D([], [], color=ACC, lw=0.9), Line2D([], [], color=VER, lw=0.9, ls=(0, (4, 1.6)))]
    xc = (axs[4].get_position().x0 + axs[5].get_position().x1) / 2
    fig.legend(h2, [r"true $f_H-f_R$", r"$\hat{\bar\epsilon}$, genealogy-conditioned filter", r"unguarded refresh $\Delta\hat f+\hat{\bar\epsilon}$"],
               loc="lower center", ncol=3, handlelength=2.2, columnspacing=1.6,
               bbox_to_anchor=(xc, rows[1] + hgt + 0.012)).get_frame().set_linewidth(0.4)
    for ax, s in zip(axs, "abcdef"):
        fig.text(ax.get_position().x0 - 0.052, ax.get_position().y1, "(%s)" % s, ha="left", va="top", fontsize=8)
    save(fig, 4, "backfeeding")


# ============================================================================ F5: forest plot of the spinning baselines
def _pr6(a, b):          # tables_supp6.pr
    d = np.array(a) - np.array(b); m = d.mean()
    h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return dict(delta=float(m), ci=[float(m - h), float(m + h)], lower=int((d < 0).sum()), n=len(d), pct=float(100 * m / np.mean(b)))


def _fci(p, nd=3):      # tables_supp6.fci
    return (("%+." + str(nd) + "f [%+." + str(nd) + "f, %+." + str(nd) + "f]") % (p["delta"], p["ci"][0], p["ci"][1])).replace("+", "$+$").replace("-", "$-$")


def baselines_data():
    U = defaultdict(dict)
    for d, pre in ((HERE / "results/supp6", "U_"), (HERE / "results/supp8", "U8_"), (HERE / "results/supp11", "U11_")):
        for p in sorted(d.glob(pre + "*.json")):
            r = json.loads(p.read_text()); U[(r["plant"], r["variant"])][r["seed"]] = r["m"]
    T = tex("baselines"); blocks = {}
    heads = {"M0": "Released testbed plant", "Mall": "Interaction, drift", "M4": "Non-additive"}
    for pl, h in heads.items():
        s = T.index(h); e = T.find(r"\addlinespace", s); blocks[pl] = T[s:e if e > 0 else len(T)]
    out = {}
    for pl in ("M0", "Mall", "M4"):
        seeds = sorted(U[(pl, "final")]); out[pl] = {}
        for v in ("static_aci", "global_kf", "ewma", "ridge", "ridge_slope", "ridge_slope_var", "rls", "rls_var", "contextual_kf"):
            if (pl, v) not in U:
                continue
            d = U[(pl, v)]; assert sorted(d) == seeds
            p = _pr6([U[(pl, "final")][s]["cost"] for s in seeds], [d[s]["cost"] for s in seeds])
            Jb = float(np.mean([d[s]["cost"] for s in seeds]))
            check_in("%d/%d & %s (%+.0f\\%%)" % (p["lower"], p["n"], _fci(p), p["pct"]), blocks[pl], "tab_baselines %s %s" % (pl, v))
            out[pl][v] = dict(p=p, J=Jb, pct=p["pct"], lo=100 * p["ci"][0] / Jb, hi=100 * p["ci"][1] / Jb)
    return out


def F5():
    B = baselines_data()
    rows = [("static_aci", "Calibration only"), ("global_kf", "Global KF"), ("ewma", "Threaded EWMA"),
            ("ridge", "Ridge random effects"), ("ridge_slope", "Same-design ridge"), ("ridge_slope_var", "   with pred. variance"),
            ("rls", "Same-design RLS"), ("rls_var", "   with pred. variance"), ("contextual_kf", "Contextual KF")]
    # plant encoded by the marker only: filled circle released plant, open square interaction/drift, open triangle non-additive
    plants = [("M0", "reference plant", dict(marker="o", ms=3.3, mfc="k", mec="k"), -0.25),
              ("Mall", "interaction, drift, wear", dict(marker="s", ms=3.0, mfc="w", mec="k"), 0.0),
              ("M4", "non-additive", dict(marker="^", ms=3.5, mfc="w", mec="k"), 0.25)]
    fig = plt.figure(figsize=(W1, 60 * MM))
    ax = fig.add_axes([0.305, 0.135, 0.665, 0.835])
    for r, (v, lab) in enumerate(rows):
        for pl, pn, mk, off in plants:
            if v not in B[pl]:
                continue
            q = B[pl][v]; y = r + off
            ax.errorbar(q["pct"], y, xerr=[[q["pct"] - q["lo"]], [q["hi"] - q["pct"]]], ecolor="k", **EB, zorder=2)
            ax.plot(q["pct"], y, ls="", mew=0.6, zorder=3, **mk)
    ax.axvline(0, color="k", lw=0.5, zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="y", which="both", left=False, right=False, pad=68)
    for t_ in ax.get_yticklabels():
        t_.set_ha("left")
    ax.set_xlim(-90, 10)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.set_xlabel("Relative cost difference (%)")
    h = [Line2D([], [], ls="", mew=0.6, **mk) for _, _, mk, _ in plants]
    legend(ax, h, [pn for _, pn, _, _ in plants], loc="lower left", handlelength=0.8, handletextpad=0.4, borderaxespad=0.4)
    save(fig, 5, "forest")
    return B


# ============================================================================ F6: cost-escape frontier
def frontier_data():
    VV = defaultdict(dict)
    for d, pre in ((HERE / "results/supp6", "V_"), (HERE / "results/supp11", "V11_")):
        for p in sorted(d.glob(pre + "*.json")):
            r = json.loads(p.read_text()); VV[(r["nt"], r["c_fa"], r["gate"])][r["seed"]] = r["m"]
    cost = lambda m, c: (c * m["FA"] + 5 * m["FR"] + 1.5 * m["hold"] * m["n"] / 100 + 0.3 * (m["calls"] + m["audits"])) / m["n"]
    T = tex("frontier"); out = {}
    for nt in (40, 200):
        blk = T[T.index("Immature" if nt == 40 else "Mature"):]
        for fa, g in ((50, "fixed"), (50, "cost_alpha"), (15, "bayes"), (50, "bayes"), (150, "bayes"), (500, "bayes"), (1500, "bayes")):
            d = VV[(nt, fa, g)]; sd = sorted(d)
            acc = np.mean([d[k]["acc"] for k in sd]) / 100 * np.mean([d[k]["n"] for k in sd])
            ppm = 1e6 * sum(d[k]["FA"] for k in sd) / (acc * len(sd))
            J = float(np.mean([cost(d[k], 50) for k in sd]))
            nfa = int(sum(d[k]["FA"] for k in sd)); expo = acc * len(sd)
            lo = 0.0 if nfa == 0 else chi2.ppf(0.025, 2 * nfa) / 2; hi = chi2.ppf(0.975, 2 * nfa + 2) / 2
            hold = np.mean([d[k]["hold"] for k in sd])
            check_in("%.3f & %d & %.0f [%.0f, %.0f] & %.1f" % (J, nfa, ppm, 1e6 * lo / expo, 1e6 * hi / expo, hold), blk[:blk.find(r"\addlinespace") if nt == 40 else len(blk)],
                     "tab_frontier n%d %s %g" % (nt, g, fa))
            out[(nt, g, fa)] = dict(J=J, ppm=ppm, lo=1e6 * lo / expo, hi=1e6 * hi / expo, FA=nfa, hold=hold)
    return out


def F6():
    F = frontier_data()
    fig = plt.figure(figsize=(W1, 62 * MM))
    ax = fig.add_axes([0.135, 0.15, 0.835, 0.815])
    fas = (15, 50, 150, 500, 1500)
    fam = {200: dict(color="k", ls="-", mfc="k"), 40: dict(color=GREY, ls=(0, (4, 1.6)), mfc=GREY)}
    for nt in (200, 40):
        s = fam[nt]
        for fa in fas:
            q = F[(nt, "bayes", fa)]
            ax.errorbar(q["ppm"], q["J"], xerr=[[q["ppm"] - q["lo"]], [q["hi"] - q["ppm"]]], ecolor="#a6a6a6", **EB, zorder=1)
        xs = [F[(nt, "bayes", fa)]["ppm"] for fa in fas]; ys = [F[(nt, "bayes", fa)]["J"] for fa in fas]
        ax.plot(xs, ys, color=s["color"], ls=s["ls"], lw=0.9, marker="o", ms=3.0, mfc=s["mfc"], mec=s["color"], mew=0.6, zorder=3)
        for g, mk, ms in (("fixed", "s", 3.4), ("cost_alpha", "D", 3.0)):
            q = F[(nt, g, 50)]
            ax.errorbar(q["ppm"], q["J"], xerr=[[q["ppm"] - q["lo"]], [q["hi"] - q["ppm"]]], ecolor="#a6a6a6", **EB, zorder=1)
            ax.plot(q["ppm"], q["J"], ls="", marker=mk, ms=ms, mfc="w", mec=ACC, mew=0.8, zorder=4)
    ax.set_xscale("symlog", linthresh=10, linscale=0.45)
    ax.set_xlim(-1.5, 4500)
    ax.xaxis.set_major_locator(ticker.FixedLocator([0, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(["0", "10", "100", "1000"]))
    ax.xaxis.set_minor_locator(ticker.FixedLocator([20, 30, 40, 50, 60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900, 2000, 3000, 4000]))
    ax.tick_params(axis="x", which="minor", top=True, bottom=True)
    ax.set_xlabel("Escape rate (ppm of accepted parts)")
    ax.set_ylabel(r"Cost per part $J$")
    ax.set_ylim(0.15, 0.45)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    # design c_FA of each Bayes rule, as a small plain label next to the point (offsets in points)
    offs = {(40, 15): (2.5, 2, "left", "bottom"), (40, 50): (2.5, 2, "left", "bottom"), (40, 150): (3, 1.5, "left", "bottom"),
            (40, 500): (3, 2, "left", "bottom"), (40, 1500): (0, 3, "center", "bottom"),
            (200, 15): (3.5, -1.5, "left", "top"), (200, 50): (0, -3.5, "center", "top"), (200, 150): (0, -3.5, "center", "top"),
            (200, 500): (2.5, -2.5, "left", "top"), (200, 1500): (3.5, 1.5, "left", "bottom")}
    for (nt, fa), (dx, dy, ha, va) in offs.items():
        q = F[(nt, "bayes", fa)]
        ax.annotate("%d" % fa, (q["ppm"], q["J"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7)
    h = [Line2D([], [], color="k", lw=0.9, marker="o", ms=3.0, mfc="k", mec="k", mew=0.6),
         Line2D([], [], color=GREY, lw=0.9, ls=(0, (4, 1.6)), marker="o", ms=3.0, mfc=GREY, mec=GREY, mew=0.6),
         Line2D([], [], ls="", marker="s", ms=3.4, mfc="w", mec=ACC, mew=0.8),
         Line2D([], [], ls="", marker="D", ms=3.0, mfc="w", mec=ACC, mew=0.8)]
    legend(ax, h, ["Bayes rule, mature", "Bayes rule, immature", r"gate, fixed $\alpha$", r"gate, cost-derived $\alpha$"],
           loc="upper right", handlelength=2.0)
    save(fig, 6, "frontier")
    return F


# ============================================================================ F7: measured CMP wafers
def _F7_data():
    sys.path.insert(0, str(HERE / "cmp"))
    import cmp_release as C
    D = C.load(); mu0, sd0 = C.ro_channel(D)
    tuned = json.loads((HERE / "results/supp14/tuned.json").read_text())
    k, rho, seed = 3.0, 0.2, 1
    R = {}
    for meth in ("filter", "ewma"):
        R[meth] = C.replay(D, mu0, sd0, meth, tuned[meth], k=k, rho=rho, seed=seed)
        m = C.metrics(R[meth], C.TUNE_END, D["N"])
        st = json.loads((HERE / ("results/supp14/eval_%s_k3_rho0.2_s1.json" % meth)).read_text())
        assert st["par"] == tuned[meth] and st["k"] == k and st["rho"] == rho and st["seed"] == seed
        print("F7 identity (%s, par %s): re-run cost per wafer %r, stored results/supp14/eval_%s_k3_rho0.2_s1.json m.cost %r"
              % (meth, tuned[meth], m["cost"], meth, st["m"]["cost"]))
        assert m["cost"] == st["m"]["cost"] and m["cost_i"] == st["m"]["cost_i"]
    lo, hi = C.spec(D, k)
    return dict(D={kk: D[kk] for kk in ("y", "regime", "N")}, TUNE_END=C.TUNE_END, mu0=mu0, lo=lo, hi=hi, R=R)


def F7():
    Z = _cached("F7", _F7_data)
    D, R, mu0, lo, hi = Z["D"], Z["R"], Z["mu0"], Z["lo"], Z["hi"]
    Rf = R["filter"]; y = D["y"]
    # display window fixed by rule (no selection on outcomes): the first 250 evaluated wafers of chamber group 4-6
    # (regime 1, 1259 of the 1533 evaluated wafers); x is the running count within that group
    ev = np.arange(Z["TUNE_END"], D["N"]); w = ev[D["regime"][ev] == 1][:250]
    x = np.arange(1, len(w) + 1)
    g = Rf["meas"][w]
    band_lo = Rf["mu"][w] - Rf["q"][w] * Rf["sd"][w]; band_hi = Rf["mu"][w] + Rf["q"][w] * Rf["sd"][w]
    for meth in ("filter", "ewma"):
        d = R[meth]["dec"][w]
        print("F7 window records %d-%d (first 250 evaluated wafers of chambers 4-6) %s: accept %d, hold %d, reject %d, nonconforming %d, FA %d, gauged %d"
              % (w[0], w[-1], meth, (d == "A").sum(), (d == "H").sum(), (d == "R").sum(), (~R[meth]["good"][w]).sum(),
                 ((d == "A") & ~R[meth]["good"][w]).sum(), R[meth]["meas"][w].sum()))
        assert (d == "R").sum() == 0, "panel (b) shows holds only; a reject would need its own mark"
    fig = plt.figure(figsize=(W1, 64 * MM))
    l, r = 0.14, 0.975
    ax1 = fig.add_axes([l, 0.32, r - l, 0.65]); ax2 = fig.add_axes([l, 0.135, r - l, 0.135], sharex=ax1)
    ax1.fill_between(x, band_lo, band_hi, color=ACC, alpha=BAND_A, lw=0, zorder=1)
    ax1.plot(x, lo[w], color=GREY, lw=0.5, ls=(0, (4, 2)), zorder=1)
    ax1.plot(x, hi[w], color=GREY, lw=0.5, ls=(0, (4, 2)), zorder=1)
    ax1.plot(x, mu0[w], color=GREY, lw=0.6, zorder=2)
    ax1.plot(x, Rf["mu"][w], color=ACC, lw=0.9, zorder=3)
    ax1.plot(x[~g], y[w][~g], ls="", marker="o", ms=2.2, mfc="none", mec=GREY, mew=0.45, zorder=4)
    ax1.plot(x[g], y[w][g], ls="", marker="o", ms=2.2, mfc="k", mec="k", mew=0.45, zorder=5)
    ax1.set_ylabel("Removal rate")
    ax1.set_ylim(14, 108)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax1.tick_params(axis="x", labelbottom=False)
    h = [Line2D([], [], ls="", marker="o", ms=2.6, mfc="k", mec="k", mew=0.45),
         Line2D([], [], ls="", marker="o", ms=2.6, mfc="none", mec=GREY, mew=0.45),
         Line2D([], [], color=GREY, lw=0.6),
         (Patch(color=ACC, alpha=BAND_A, lw=0), Line2D([], [], color=ACC, lw=0.9))]
    legend(ax1, h, ["gauged", "not gauged", "VM prediction", "corrected, interval"], loc="lower center", ncol=2,
           handlelength=1.6, columnspacing=1.2, borderaxespad=0.4)
    # (b) one thin row per method: grey baseline, a short black tick for every held wafer
    for r_, meth in enumerate(("filter", "ewma")):
        d = R[meth]["dec"][w]
        ax2.plot([0.5, len(w) + 0.5], [r_, r_], color="#bfbfbf", lw=0.4, zorder=1)
        hx = x[d == "H"]
        ax2.vlines(hx, r_ - 0.32, r_ + 0.32, color="k", lw=0.5, zorder=2)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Filter", "EWMA"]); ax2.set_ylim(1.6, -0.6)
    ax2.tick_params(axis="y", which="both", left=False, right=False)
    ax2.set_xlabel("Evaluated wafer of chambers 4–6")
    ax2.set_xlim(0.5, len(w) + 0.5)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(50))
    plabel(fig, ax1, "(a)"); plabel(fig, ax2, "(b)")
    save(fig, 7, "cmp_series")


# ============================================================================ F8: persistence
def _pr15(a, b):         # tables_supp15.pr
    d = np.array(a) - np.array(b); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h, int((d < 0).sum()), len(d)


_fmt15 = lambda p: ("%+.3f [%+.3f, %+.3f] (%d/%d)" % p).replace("+", "$+$").replace("-", "$-$")


def synth_data():
    B = json.loads((HERE / "results/supp15/b_eval.json").read_text()); T = tex("cmp_synth"); out = {}
    for n in (12, 50, 200, 800):
        gg = lambda m: {(r["eseed"], r["gseed"]): r["m"]["cost"] for r in B if r["method"] == m and r["n_e"] == n}
        F, RV, NO = gg("filter"), gg("rls_var"), gg("none"); k = sorted(F)
        p1, p2 = _pr15([F[x] for x in k], [NO[x] for x in k]), _pr15([F[x] for x in k], [RV[x] for x in k])
        row = r"%d & %.1f & %.3f & %.3f & %.3f & %s & %s \\" % (n, 0.2 * (n - 10), np.mean([NO[x] for x in k]), np.mean([RV[x] for x in k]),
                                                              np.mean([F[x] for x in k]), _fmt15(p1), _fmt15(p2))
        check_in(row, T, "tab_cmp_synth n_e=%d" % n)
        p3 = _pr15([RV[x] for x in k], [NO[x] for x in k])             # RLS+var minus calibration only, same estimator
        Jn = float(np.mean([NO[x] for x in k]))
        out[n] = dict(rho=0.2 * (n - 10), Jnone=Jn, filter=[100 * v / Jn for v in p1[:3]], rls_var=[100 * v / Jn for v in p3[:3]],
                      filter_abs=p1, rls_abs=p3)
    return out


R18 = None


def supp18():
    global R18
    if R18 is None:
        R18 = defaultdict(dict)
        for p in glob.glob(str(HERE / "results/supp18/eval_*.json")):
            r = json.load(open(p)); R18[(r["char"], r["chan"], r["k"], r["rho"], r["method"])][r["seed"]] = r["m"]
    return R18


def _diff18(a, b, key="cost"):    # tables_supp18.diff
    s = sorted(set(a) & set(b)); d = np.array([a[i][key] - b[i][key] for i in s]); n = len(d)
    m = np.mean([b[i][key] for i in s])
    if n < 2:
        return d.mean(), None, None, None, n, m
    h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
    return d.mean(), d.mean() - h, d.mean() + h, int((d < 0).sum()), n, m


def _rel18(a, b):                 # tables_supp18.rel
    d, lo, hi, w, n, m = _diff18(a, b)
    if lo is None:
        return "%+.0f" % (100 * d / m)
    sig = "$^{*}$" if (hi < 0 or lo > 0) else ""
    return "%+.0f%s (%d)" % (100 * d / m, sig, w)


def lots_data():
    R = supp18(); T = tex("pharma"); out = {}
    f = lambda x: ("$-$" if x < 0 else "$+$") + "%.3f" % abs(x)
    for c in ("imp", "dis"):
        F = R[(c, "S", 3.0, 0.5, "filter")]
        for m_ in ("none", "filter_api", "filter_exc"):
            d, lo, hi, w, n, _ = _diff18(F, R[(c, "S", 3.0, 0.5, m_)])
            check_in("%s [%s, %s] (%d/%d)" % (f(d), f(lo), f(hi), w, n), T, "tab_pharma %s %s" % (c, m_))
        none = R[(c, "S", 3.0, 0.5, "none")]
        for m_ in ("filter_api", "filter_exc", "filter"):
            d, lo, hi, w, n, Jn = _diff18(R[(c, "S", 3.0, 0.5, m_)], none)
            out[(c, m_)] = dict(pct=100 * d / Jn, lo=100 * lo / Jn, hi=100 * hi / Jn, wins=w, n=n, d=(d, lo, hi), Jnone=Jn,
                                J=float(np.mean([x["cost"] for x in R[(c, "S", 3.0, 0.5, m_)].values()])))
    return out


def F8():
    S = synth_data(); P = lots_data()
    fig = plt.figure(figsize=(W1, 72 * MM))
    l, r = 0.135, 0.965
    ax1 = fig.add_axes([l, 0.545, r - l, 0.355]); ax2 = fig.add_axes([0.40, 0.115, r - 0.40, 0.255])
    ns = np.array([12, 50, 200, 800])
    sty = {"filter": dict(color=ACC, ls="-", marker="o", mfc=ACC, mec=ACC, off=1 / 1.06),
           "rls_var": dict(color=GREY, ls=(0, (4, 1.6)), marker="s", mfc="w", mec=GREY, off=1.06)}
    for meth in ("rls_var", "filter"):
        s = sty[meth]
        v = np.array([S[n][meth] for n in ns]); xx = ns * s["off"]
        ax1.errorbar(xx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], ecolor=s["color"], **EB, zorder=2)
        ax1.plot(xx, v[:, 0], color=s["color"], ls=s["ls"], lw=0.9, marker=s["marker"], ms=3.2, mfc=s["mfc"], mec=s["mec"],
                 mew=0.6, zorder=3)
    ax1.axhline(0, color=GREY, lw=0.5, ls=(0, (4, 2)), zorder=0)
    ax1.set_xscale("log"); ax1.set_xlim(8, 1250)
    ax1.xaxis.set_major_locator(ticker.FixedLocator(ns)); ax1.xaxis.set_major_formatter(ticker.FixedFormatter([str(n) for n in ns]))
    ax1.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10)))
    ax1.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax1.tick_params(axis="x", which="both", top=False)
    ax1.set_xlabel(r"Entity lifetime $n_e$ (wafers)")
    ax1.set_ylabel("Cost difference (%)")
    ax1.set_ylim(-36, 10)
    ax1.yaxis.set_major_locator(ticker.FixedLocator([-30, -20, -10, 0]))
    top = ax1.secondary_xaxis("top")
    top.set_xticks(ns); top.set_xticklabels(["%g" % S[n]["rho"] for n in ns]); top.xaxis.set_minor_locator(ticker.NullLocator())
    top.tick_params(direction="in", length=3.0, width=0.5, pad=2)
    top.set_xlabel(r"$\rho_m(n_e-D)$", labelpad=3)
    legend(ax1, [Line2D([], [], color=ACC, lw=0.9, marker="o", ms=3.2, mfc=ACC, mec=ACC, mew=0.6),
                 Line2D([], [], color=GREY, lw=0.9, ls=(0, (4, 1.6)), marker="s", ms=3.2, mfc="w", mec=GREY, mew=0.6)],
           ["filter", "RLS with pred. variance"], loc="upper center", ncol=2, borderaxespad=0.4)
    # (b) tablets, primary cells: horizontal dot plot, filled = dissolution, open = impurities
    rows = [("filter_api", "API-lot blocks only\n" + r"($\rho_m(n_e-D)=0$)"),
            ("filter_exc", "excipient-lot blocks only\n" + r"($\rho_m(n_e-D)=14.8$" + "–" + r"$27.5$)"),
            ("filter", "all lots")]
    chars = [("dis", dict(marker="o", ms=3.3, mfc="k", mec="k"), -0.14), ("imp", dict(marker="o", ms=3.3, mfc="w", mec="k"), 0.14)]
    for r_, (m_, lab) in enumerate(rows):
        for c, mk, off in chars:
            q = P[(c, m_)]; yy = r_ + off
            ax2.errorbar(q["pct"], yy, xerr=[[q["pct"] - q["lo"]], [q["hi"] - q["pct"]]], ecolor="k", **EB, zorder=2)
            ax2.plot(q["pct"], yy, ls="", mew=0.6, zorder=3, **mk)
    ax2.axvline(0, color="k", lw=0.5)
    ax2.set_yticks(range(3)); ax2.set_yticklabels([lab for _, lab in rows], linespacing=1.35)
    ax2.set_ylim(2.5, -0.5); ax2.tick_params(axis="y", which="both", left=False, right=False)
    ax2.set_xlabel("Cost difference (%)")
    ax2.set_xlim(-50, 115)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(50))
    legend(ax2, [Line2D([], [], ls="", mew=0.6, **chars[0][1]), Line2D([], [], ls="", mew=0.6, **chars[1][1])],
           ["dissolution", "impurities"], loc="lower right", handlelength=1.0)
    fig.text(0.012, 0.985, "(a)", ha="left", va="top", fontsize=8)
    plabel(fig, ax2, "(b)")
    save(fig, 8, "persistence")
    return S, P


# ============================================================================ F9: tablets, all sampled cells
def pharma_grid_data():
    R = supp18(); T = tex("pharma_grid"); out = {}
    for c, cn in (("imp", "Impurities"), ("dis", "Dissolution")):
        for h, hn in (("S", "strong"), ("W", "weak")):
            for k in (3.0, 4.0):
                for rho in (0.2, 0.5, 1.0):
                    G = lambda m: R[(c, h, k, rho, m)]; F = G("filter")
                    row = r"%s & %s & %g & %g & %.3f & %s & %s & %s & %s & %s \\" % (cn, hn, k, rho, np.mean([x["cost"] for x in F.values()]),
                          _rel18(F, G("none")), _rel18(F, G("ewma")), _rel18(F, G("rls_var")), _rel18(F, G("gbm_ent")), _rel18(G("filter_exc"), G("filter_api")))
                    check_in(row, T, "tab_pharma_grid %s %s %g %g" % (c, h, k, rho))
                    if rho == 1.0:
                        continue
                    for m_ in ("none", "ewma", "rls_var", "gbm_ent"):
                        d, lo, hi, w, n, Jm = _diff18(F, G(m_))
                        out[(c, h, k, rho, m_)] = dict(pct=100 * d / Jm, lo=100 * lo / Jm, hi=100 * hi / Jm, wins=w, n=n, sig=(hi < 0 or lo > 0))
    return out


def F9():
    G = pharma_grid_data()
    meths = [("none", "Calibration\nonly"), ("ewma", "Threaded\nEWMA"), ("rls_var", "RLS with\npred. var."), ("gbm_ent", "Gradient-\nboosted (GBM)")]
    cells = [(c, h, k, rho) for c in ("imp", "dis") for h in ("S", "W") for k in (3.0, 4.0) for rho in (0.2, 0.5)]
    fig = plt.figure(figsize=(W1, 76 * MM))
    l, r, gap = 0.215, 0.985, 0.022
    pw = (r - l - 3 * gap) / 4
    axs = []
    for j in range(4):
        axs.append(fig.add_axes([l + j * (pw + gap), 0.115, pw, 0.79], sharey=axs[0] if axs else None))
    xl = {"none": (-125, 115), "ewma": (-75, 30), "rls_var": (-45, 95), "gbm_ent": (-115, 55)}
    xt = {"none": [-100, 0, 100], "ewma": [-50, 0], "rls_var": [0, 50], "gbm_ent": [-100, 0]}
    for ax, (m_, lab) in zip(axs, meths):
        for b_ in (3.5, 7.5, 11.5):
            ax.axhline(b_, color="#bfbfbf", lw=0.4, zorder=0)
        for r_, cell in enumerate(cells):
            q = G[cell + (m_,)]
            ax.errorbar(q["pct"], r_, xerr=[[q["pct"] - q["lo"]], [q["hi"] - q["pct"]]], ecolor="k", **EB, zorder=2)
            ax.plot(q["pct"], r_, ls="", marker="o", ms=3.0, mfc="k" if q["sig"] else "w", mec="k", mew=0.6, zorder=3)
        ax.axvline(0, color="k", lw=0.5, zorder=1)
        ax.set_xlim(*xl[m_]); ax.xaxis.set_major_locator(ticker.FixedLocator(xt[m_]))
        ax.set_title(lab, fontsize=8, linespacing=1.0)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        if ax is not axs[0]:
            ax.tick_params(axis="y", labelleft=False)
    axs[0].set_ylim(len(cells) - 0.5, -0.5)
    axs[0].set_yticks(range(len(cells)))
    axs[0].set_yticklabels(["%d, %g" % (cell[2], cell[3]) for cell in cells])
    grp = ["Impurities\nstrong VM", "Impurities\nweak VM", "Dissolution\nstrong VM", "Dissolution\nweak VM"]
    for gi, gname in enumerate(grp):
        axs[0].text(-0.75, 4 * gi + 1.5, gname, transform=axs[0].get_yaxis_transform(), rotation=90, ha="center", va="center",
                    fontsize=7.5, linespacing=1.0)
    fig.text((l + r) / 2, 0.012, r"Relative cost difference (%)", ha="center", va="bottom", fontsize=8)
    save(fig, 9, "pharma_forest")
    return G


if __name__ == "__main__":
    todo = sys.argv[1:] or ["F3", "F4", "F5", "F6", "F7", "F8", "F9"]
    for f in todo:
        globals()[f]()
