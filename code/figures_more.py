"""Five further data figures of paper A redrawn in the house style of figures_main.py, for the main text (F10-F14).

usage (from this folder):  OMP_NUM_THREADS=1 python figures_more.py F10 F11 F12 F13 F14
PDFs go to $FIG_OUT (default code/figs_main/), 200-dpi PNG previews to $FIG_PREVIEW.

  F10 testbed   redraw of fig3_testbed.pdf   (figures.py, fig3)
  F11 oracle    redraw of fig12_oracle.pdf   (figures.py, fig12)
  F12 ddacs     redraw of fig10_ddacs.pdf    (ddacs/fig10.py, release variant FIG10_NOTRACE=1)
  F13 realdata  redraw of fig9_realdata.pdf  (../realdata/fig9.py)
  F14 rddac     redraw of fig11_rddac.pdf    (rddac/fig11.py)

Provenance. Every plotted array is obtained with the data code of the original generator (same files, same
expressions, copied below). The original generator is then run unchanged with its PDF sent to a temporary
folder (and, for fig9.py, its side output fig9_stats.json redirected there too), its figure object is
captured, and every plotted data series, image, bar height, error bar and numeric annotation of that figure
is asserted to equal what is plotted here; the figure is not written otherwise. No existing code or result
file is modified.

Style: figures_main.STYLE (full box, inward ticks, Times 8 pt, black/grey, accent #1f4e9a for the proposed
policy), single-hue sequential maps with boxed colourbars, no grid, no explanatory text inside the axes.
"""
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib import ticker

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
import figures_main as J                              # house style (applies STYLE on import)
from figures_main import STYLE, ACC, GREY, LGREY, BAND, BAND_A, EB, MM, W2, legend, plabel

FIGS = Path(os.environ.get("FIG_OUT", HERE / "figs_main"))
PREV = Path(os.environ.get("FIG_PREVIEW", HERE / "figs_main" / "preview"))
FIGS.mkdir(parents=True, exist_ok=True); PREV.mkdir(parents=True, exist_ok=True)
REAL = HERE.parent / "realdata"
DGREY = "#4d4d4d"
BARC = "#d0d0d0"     # bars of the calibration/backfeeding variants
BARA = "#8c8c8c"     # bars of the arbitration baselines
NUMBOX = dict(boxstyle="square,pad=0.12", fc="w", ec="none")   # backing of in-bar numbers


def style():
    """house style on top of matplotlib defaults (the original generators change rcParams when they run)"""
    plt.rcdefaults(); plt.rcParams.update(STYLE)


def save(fig, k, name):
    pdf = FIGS / ("main_F%d_%s.pdf" % (k, name)); png = PREV / ("main_F%d_%s.png" % (k, name))
    fig.savefig(pdf); fig.savefig(png, dpi=200)
    w, h = fig.get_size_inches() * 25.4
    plt.close(fig); print("wrote %s (%.0f x %.1f mm) and %s" % (pdf, w, h, png))


class Check:
    """counts equality checks between the arrays plotted here and those of the original figure"""
    def __init__(self, tag):
        self.tag, self.n = tag, 0

    def eq(self, a, b, what, exact=False):
        a, b = np.asarray(a, float), np.asarray(b, float)
        assert a.shape == b.shape, "%s %s: shape %s vs %s" % (self.tag, what, a.shape, b.shape)
        ok = np.array_equal(a, b, equal_nan=True) if exact else np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert ok, "%s %s differs from the original figure (max |d| %.3g)" % (self.tag, what, np.nanmax(np.abs(a - b)))
        self.n += 1

    def same(self, a, b, what):
        assert list(a) == list(b), "%s %s: %r vs %r" % (self.tag, what, a, b)
        self.n += 1


def lines(ax):
    """plotted data lines of an axes (legend proxies without data are skipped)"""
    return [l for l in ax.lines if len(np.atleast_1d(l.get_xdata()))]


def texts(ax):
    return [t.get_text() for t in ax.texts]


def bars(ax):
    """heights and error-bar segments of every bar container of an axes, in drawing order"""
    out = []
    for c in ax.containers:
        if isinstance(c, BarContainer):
            out.append(dict(x=[p.get_x() + p.get_width() / 2 for p in c.patches], h=[p.get_height() for p in c.patches],
                            err=None if c.errorbar is None else np.array(c.errorbar.lines[2][0].get_segments())))
    return out


def errbars(ax):
    return [np.array(c.lines[2][0].get_segments()) for c in ax.containers if isinstance(c, ErrorbarContainer)]


def capture_fn(fn):
    """run a figures.py function unchanged with its PDF in a temporary folder; return its figure"""
    import figures as FIG
    FIG.OUT = tempfile.mkdtemp(prefix="fig_check_")
    cap = {}; orig_close = plt.close
    plt.close = lambda f=None: cap.setdefault("fig", f)
    try:
        fn()
    finally:
        plt.close = orig_close; style()
    return cap["fig"]


def capture_script(path, env=None, argv_keep=True):
    """run a figure script unchanged (runpy) with FIG_OUT in a temporary folder and every file it writes with
    open() redirected there; return its globals (the figure is g['fig'])"""
    tmp = tempfile.mkdtemp(prefix="fig_check_")
    env = dict(env or {}); env["FIG_OUT"] = tmp
    old_env = {k: os.environ.get(k) for k in env}; os.environ.update(env)
    import builtins

    def guarded_open(f, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            f = os.path.join(tmp, os.path.basename(str(f)))
        return builtins.open(f, mode, *a, **k)
    argv, cwd, spath = list(sys.argv), os.getcwd(), list(sys.path)
    try:
        g = runpy.run_path(str(path), init_globals={"open": guarded_open}, run_name="__fig_check__")
    finally:
        sys.argv[:] = argv; os.chdir(cwd); sys.path[:] = spath
        for k, v in old_env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        style()
    written = sorted(os.listdir(tmp))
    return g, written


def two_axes_bar_style(ax):
    ax.tick_params(axis="x", which="both", bottom=False, top=False)


# ============================================================================ F10: HF channel of the testbed (fig3)
def _F10_data():
    import hf_model as hm
    F = np.load("results/exp1_fields.npz")
    E = json.load(open("results/exp1.json"))
    x = F["X"][1:2]
    h, e, hist = hm.hf_solve(x, return_history=True)
    j = 1
    sv = np.array(E["pod_sv"])
    return dict(S=hm.S, LSL=hm.LSL_H, GROOVE=tuple(hm.GROOVE), h=[hh[0] for hh, ee in hist], e=[ee[0] for hh, ee in hist],
                s_hf=F["s"][j], s_ro=F["sp"][j], rank=np.arange(1, 41), une=1 - np.cumsum(sv)[:40], trunc=1e-5)


def F10():
    R = _F10_data()
    import figures as FIG
    style()
    f0 = capture_fn(FIG.fig3); ax0 = f0.axes; ck = Check("F10")
    for p in range(len(R["h"])):
        l = lines(ax0[0])[p]; ck.eq(l.get_xdata(), R["S"], "(a) s, pass %d" % (p + 1)); ck.eq(l.get_ydata(), R["h"][p], "(a) h, pass %d" % (p + 1))
        l = lines(ax0[1])[p]; ck.eq(l.get_xdata(), R["S"], "(b) s"); ck.eq(l.get_ydata(), R["e"][p], "(b) strain, pass %d" % (p + 1))
    ck.same([l.get_label() for l in lines(ax0[0])], ["pass %d" % (p + 1) for p in range(len(R["h"]))], "(a) pass labels")
    for l, y in zip(lines(ax0[2]), (R["s_hf"], R["s_ro"])):
        ck.eq(l.get_xdata(), R["S"], "(c) s"); ck.eq(l.get_ydata(), y, "(c) %s" % l.get_label())
    l3 = lines(ax0[3])
    ck.eq(l3[0].get_xdata(), R["rank"], "(d) rank"); ck.eq(l3[0].get_ydata(), R["une"], "(d) unexplained energy")
    ck.eq(l3[1].get_ydata(), [R["trunc"]] * 2, "(d) truncation level")
    sp = [(p.get_y(), p.get_height()) for p in ax0[0].patches if p.get_width() == 1]           # axhspan (full width)
    ck.eq(sp[0], (-1, R["LSL"] + 1), "(a) below-LSL band")
    vs = [(p.get_x(), p.get_width()) for a in ax0[:2] for p in a.patches if p.get_height() == 1]  # axvspan
    for v in vs:
        ck.eq(v, (R["GROOVE"][0], R["GROOVE"][1] - R["GROOVE"][0]), "groove zone")
    plt.close(f0)
    print("F10 identity: %d checks; every plotted series (4 passes x thickness/strain, HF/RO residual stress, POD energy, "
          "truncation level, LSL band, groove zone) equals figures.fig3 (fig3_testbed.pdf); sources hf_model.hf_solve(X[1]), "
          "results/exp1_fields.npz, results/exp1.json" % ck.n)

    fig = plt.figure(figsize=(W2, 58 * MM))
    l0, cw, gap, b0, hh = 0.058, 0.182, 0.068, 0.175, 0.795
    ax = [fig.add_axes([l0 + k * (cw + gap), b0, cw, hh]) for k in range(4)]
    S = R["S"]
    pc = [LGREY, GREY, DGREY, "k"]                                         # passes 1-4: light to dark
    for a in ax[:2]:
        a.axvspan(*R["GROOVE"], color="#ececec", lw=0, zorder=0)
    ax[0].axhspan(-1, R["LSL"], color="#c4c4c4", lw=0, zorder=0)
    for p in range(len(R["h"])):
        ax[0].plot(S, R["h"][p], color=pc[p], lw=0.9)
        ax[1].plot(S, R["e"][p], color=pc[p], lw=0.9)
    ax[0].set_ylim(1.95, 2.62)
    ax[0].yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    legend(ax[0], [Line2D([], [], color=c, lw=0.9) for c in pc], ["pass %d" % (p + 1) for p in range(4)], loc="lower left",
           bbox_to_anchor=(0.0, 0.17), handlelength=1.6)
    ax[1].set_ylim(0, 0.138)
    ax[1].yaxis.set_major_locator(ticker.MultipleLocator(0.02))
    ax[2].plot(S, R["s_hf"], color="k", lw=0.9)
    ax[2].plot(S, R["s_ro"], color=ACC, lw=0.9, ls=(0, (3.5, 1.6)))
    ax[2].set_ylim(-7.5, 8.5)
    legend(ax[2], [Line2D([], [], color="k", lw=0.9), Line2D([], [], color=ACC, lw=0.9, ls=(0, (3.5, 1.6)))], ["HF", "RO"],
           loc="lower left", handlelength=2.0)
    ax[3].semilogy(R["rank"], R["une"], color=ACC, lw=0.9, marker="o", ms=2.2, mew=0)
    ax[3].axhline(R["trunc"], color=GREY, lw=0.6, ls=(0, (1, 1.5)))
    ax[3].set_xlim(-1, 42); ax[3].set_ylim(5e-8, 2)
    ax[3].xaxis.set_major_locator(ticker.MultipleLocator(10))
    ax[3].yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=10))
    ax[3].yaxis.set_minor_locator(ticker.NullLocator())
    legend(ax[3], [Line2D([], [], color=ACC, lw=0.9, marker="o", ms=2.2, mew=0), Line2D([], [], color=GREY, lw=0.6, ls=(0, (1, 1.5)))],
           ["POD", r"truncation $10^{-5}$"], loc="upper right", handlelength=2.0)
    for a in ax[:3]:
        a.set_xlim(-3, 63); a.xaxis.set_major_locator(ticker.MultipleLocator(20))
        a.set_xlabel("Generatrix $s$ (mm)")
    ax[0].set_ylabel("Wall thickness $h$ (mm)")
    ax[1].set_ylabel(r"Strain $\bar\varepsilon$ (–)")
    ax[2].set_ylabel(r"Residual stress $\sigma_r$ (MPa)")
    ax[3].set_xlabel("POD rank $r$"); ax[3].set_ylabel("Unexplained energy")
    for a, s in zip(ax, "abcd"):
        fig.text(a.get_position().x0 - 0.052, a.get_position().y1, "(%s)" % s, ha="left", va="top", fontsize=8)
    save(fig, 10, "testbed")


# ============================================================================ F11: hindsight headroom (fig12)
def _F11_data():
    Sm = json.load(open("results/cie_supplement2_summary.json"))
    K = Sm["K"]; I = Sm["I"]; F = Sm["F"]
    fa, hf = [15, 50, 150], [0.1, 0.3, 0.9]
    vmax = max(c["pct_cap"] for c in K)
    M = {state: np.array([[next(c["pct_cap"] for c in K if c["state"] == state and c["c_fa"] == a and c["c_hf"] == h)
                           for h in hf] for a in fa]) for state in ("cold", "mature")}
    d = {c["state"]: c for c in K if c["c_fa"] == 50 and c["c_hf"] == 0.3}
    real = {"cold": 100 * -I["paired"]["cold_plus - cold_ro_gate"]["delta"] / I["arms"]["cold_ro_gate"]["cost"],
            "mature": 100 * -F["paired"]["mature_plus - mature_ro_norefresh"]["delta"] / F["arms"]["mature_ro_norefresh"]["cost"]}
    ci = {"cold": I["paired"]["cold_plus - cold_ro_gate"]["ci"], "mature": F["paired"]["mature_plus - mature_ro_norefresh"]["ci"]}
    base = {"cold": I["arms"]["cold_ro_gate"]["cost"], "mature": F["arms"]["mature_ro_norefresh"]["cost"]}
    vals, err = {}, {}
    for state in ("cold", "mature"):
        vals[state] = [d[state]["pct_unlim"], d[state]["pct_cap"], d[state]["pct_matched"], real[state]]
        lo, hi = [-100 * v / base[state] for v in ci[state]][::-1]
        err[state] = (lo, hi)
    return dict(fa=fa, hf=hf, vmax=vmax, M=M, vals=vals, err=err, real=real)


def F11():
    R = _F11_data()
    import figures as FIG
    style()
    f0 = capture_fn(FIG.fig12); a0 = f0.axes; ck = Check("F11")
    x = np.arange(4); w = 0.36
    for j, state in enumerate(("cold", "mature")):
        im = a0[j].images[0]
        ck.eq(np.asarray(im.get_array()), R["M"][state], "(%s) heatmap" % "ab"[j])
        ck.eq(im.get_clim(), (0, R["vmax"] * 1.15), "(%s) colour limits" % "ab"[j])
        ck.same(texts(a0[j]), ["%.1f%%" % R["M"][state][r, q] for r in range(3) for q in range(3)], "(%s) cell labels" % "ab"[j])
        ck.same([t.get_text() for t in a0[j].get_xticklabels()], [str(h) for h in R["hf"]], "c_HF ticks")
        ck.same([t.get_text() for t in a0[j].get_yticklabels()], [str(a) for a in R["fa"]], "c_FA ticks")
        fr = [p for p in a0[j].patches if isinstance(p, Rectangle) and not p.get_fill()][0]
        ck.eq((fr.get_x(), fr.get_y(), fr.get_width(), fr.get_height()), (0.5, 0.5, 1, 1), "default-cost frame")
    B0 = bars(a0[2]); E0 = errbars(a0[2])
    for j, state in enumerate(("cold", "mature")):
        ck.eq(B0[j]["h"], R["vals"][state], "(c) bars %s" % state)
        ck.eq(B0[j]["x"], x + (j - 0.5) * w, "(c) bar positions")
        lo, hi = R["err"][state]
        ck.eq(E0[j][0][:, 1], [lo, hi], "(c) 95%% interval %s" % state)
    plt.close(f0)
    print("F11 identity: %d checks; heatmaps (pct_cap, 2 x 9 cells), colour limits, cell labels, frame, bar heights and "
          "95%% paired intervals equal figures.fig12 (fig12_oracle.pdf); source results/cie_supplement2_summary.json" % ck.n)

    fig = plt.figure(figsize=(W2, 59 * MM))
    b0, hh = 0.175, 0.715
    pos = [[0.068, b0, 0.205, hh], [0.352, b0, 0.205, hh]]
    cmap = plt.get_cmap("Blues")
    hax = [fig.add_axes(p) for p in pos]
    for j, state in enumerate(("cold", "mature")):
        a = hax[j]; M = R["M"][state]
        im = a.imshow(M, cmap=cmap, vmin=0, vmax=R["vmax"] * 1.15, origin="lower", aspect="auto")
        for r in range(3):
            for q in range(3):
                a.text(q, r, "%.1f%%" % M[r, q], ha="center", va="center", fontsize=7.5,
                       color="w" if M[r, q] > 0.6 * R["vmax"] else "k")
        a.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False, ec="k", lw=1.0))
        a.set_xticks(range(3)); a.set_xticklabels([str(h) for h in R["hf"]])
        a.set_yticks(range(3)); a.set_yticklabels([str(v) for v in R["fa"]])
        a.tick_params(which="both", length=0)
        a.set_xlabel(r"HF call cost $c_{HF}$"); a.set_ylabel(r"False-accept cost $c_{FA}$")
        a.set_title("Immature surrogate" if state == "cold" else "Mature surrogate", fontsize=8)
    cax = fig.add_axes([pos[1][0] + pos[1][2] + 0.012, b0, 0.011, hh])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(direction="in", length=2.5, width=0.5, right=True, left=True)
    cb.ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
    cb.set_label("Oracle saving, 5% cap (%)")
    ax = fig.add_axes([0.705, b0, 0.283, hh + 0.08])
    cols = {"cold": ACC, "mature": GREY}
    for j, state in enumerate(("cold", "mature")):
        ax.bar(x + (j - 0.5) * w, R["vals"][state], w * 0.92, color=cols[state], lw=0, zorder=2)
        lo, hi = R["err"][state]; r = R["real"][state]
        ax.errorbar(x[3] + (j - 0.5) * w, r, yerr=[[r - lo], [hi - r]], ecolor="k", **EB, zorder=3)
    ax.axhline(0, color="k", lw=0.5, zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(["Oracle\nunlim.", "Oracle\n5% cap", "Oracle\nmatched", "VoI-R+\nrealised"])
    two_axes_bar_style(ax)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-1.8, 14.5)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.set_ylabel("Saving vs RO-only (%)")
    legend(ax, [Patch(color=ACC, lw=0), Patch(color=GREY, lw=0)], ["immature", "mature"], loc="upper right", handlelength=1.2)
    for a, s in zip(hax + [ax], "abc"):
        fig.text(a.get_position().x0 - 0.06, a.get_position().y1 + (0.08 if s != "c" else 0), "(%s)" % s,
                 ha="left", va="top", fontsize=8)
    save(fig, 11, "oracle")


# ============================================================================ F12: DDACS deep drawing (fig10, release variant)
DD_NAMES = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "RO + ACI + contextual filter (no physics)",
            "RO + ACI + physics-informed filter", "Random escalation", "Hold-only VoI", "Full framework (VoI-R)",
            "Hold-only VoI b=0.5", "VoI-R b=0.5", "Escalate all ambiguous"]


def _F12_data():
    z = np.load(HERE / "ddacs" / "fig_small.npz"); S = json.load(open(HERE / "ddacs" / "exp8_summary.json"))
    P, Q = z["P"], z["Q"]
    out = dict(USL=0.13, fields={}, curves=[])
    for nm in ("cc", "cv"):
        xy, r = z[nm + "_xyz"][:, :2], 1 - z[nm + "_r"]
        i = np.argmax(r)
        out["fields"][nm] = dict(xy=xy, c=100 * r, imax=i, lab="max %.1f%%" % (100 * r[i]))
    for g in (0, 1):
        for j, b in enumerate((1e5, 3e5, 5e5)):
            m = (P[:, 0] == g) & (P[:, 1] == b) & np.isclose(P[:, 2], 0.98)
            o = np.argsort(P[m, 3])
            out["curves"].append(dict(g=g, j=j, x=P[m, 3][o], y=100 * Q[m, 0][o]))
    n = DD_NAMES
    out["cost"] = [np.mean(S["cost_esc"][k]["cost"]) for k in n]; out["sd"] = [np.std(S["cost_esc"][k]["cost"]) for k in n]
    out["esc"] = [np.mean(S["cost_esc"][k]["esc"]) for k in n]; out["hold"] = [S["means"][k][1] for k in n]
    return out


def F12():
    R = _F12_data()
    g, written = capture_script(HERE / "ddacs" / "fig10.py", env={"FIG10_NOTRACE": "1"})
    f0 = g["fig"]; ck = Check("F12")
    assert g["NOTRACE"] and g["names"] == DD_NAMES
    axs = f0.axes                       # (a), (b), colourbar, (c), (d), (d) twin
    for k, nm in enumerate(("cc", "cv")):
        q = R["fields"][nm]; sc = axs[k].collections[0]
        ck.eq(sc.get_offsets(), q["xy"], "(%s) element coordinates" % "ab"[k])
        ck.eq(sc.get_array(), q["c"], "(%s) thinning" % "ab"[k])
        ck.eq(sc.get_clim(), (-8, 13), "(%s) colour limits" % "ab"[k])
        mk = lines(axs[k])[0]
        ck.eq([mk.get_xdata()[0], mk.get_ydata()[0]], q["xy"][q["imax"]], "(%s) max marker" % "ab"[k])
        ck.same(texts(axs[k]), [q["lab"]], "(%s) max label" % "ab"[k])
    lc = lines(axs[3])
    for c, l in zip(R["curves"], lc[:6]):
        ck.eq(l.get_xdata(), c["x"], "(c) mu"); ck.eq(l.get_ydata(), c["y"], "(c) max thinning")
    ck.eq(lc[6].get_ydata(), [100 * R["USL"]] * 2, "(c) USL")
    vs = [(p.get_x(), p.get_width()) for p in axs[3].patches]
    ck.eq(vs[0], (0.08, 0.04), "(c) lot-to-lot range")
    B0 = bars(axs[4])[0]
    ck.eq(B0["h"], R["cost"], "(d) cost"); ck.eq(B0["x"], np.arange(11), "(d) bar positions")
    ck.eq(B0["err"][:, :, 1], np.column_stack([np.array(R["cost"]) - R["sd"], np.array(R["cost"]) + R["sd"]]), "(d) s.d.")
    ck.same([t.get_text() for t in axs[4].texts if t.get_text().endswith("%")], ["%.0f%%" % e for e in R["esc"] if e > 0], "(d) escalation shares")
    ck.eq(lines(axs[5])[0].get_ydata(), R["hold"], "(d) hold rate")
    bc = [c for c in axs[4].containers if isinstance(c, BarContainer)][0]
    ck.same([i for i, p in enumerate(bc.patches) if p.get_hatch()], [8, 9], "(d) hatched bars")
    plt.close(f0)
    print("F12 identity: %d checks; FE fields (2 x %d elements: coordinates, thinning, colour limits, max marker and label), "
          "6 friction curves, USL, lot-to-lot range, 11 bar heights and s.d., %d escalation shares, hold rate and hatching equal "
          "ddacs/fig10.py (FIG10_NOTRACE=1, fig10_ddacs.pdf); sources ddacs/fig_small.npz, ddacs/exp8_summary.json; original run wrote only %s to a temp folder"
          % (ck.n, len(R["fields"]["cc"]["c"]), sum(e > 0 for e in R["esc"]), written))

    fig = plt.figure(figsize=(W2, 102 * MM))
    Wf, Hf = 180.0, 102.0
    fx = lambda mm: mm / Wf; fy = lambda mm: mm / Hf
    side = 41.0; ytop = 59.0                                    # field panels: 41 mm squares, bottom at 59 mm
    axa = fig.add_axes([fx(13), fy(ytop), fx(side), fy(side)])
    axb = fig.add_axes([fx(13 + side + 8), fy(ytop), fx(side), fy(side)])
    cax = fig.add_axes([fx(13 + 2 * side + 11), fy(ytop), fx(2.6), fy(side)])
    axc = fig.add_axes([fx(13 + 2 * side + 41), fy(ytop), fx(180 - 2.5 - (13 + 2 * side + 41)), fy(side)])
    cmap = LinearSegmentedColormap.from_list("blues_t", plt.get_cmap("Blues")(np.linspace(0.06, 1.0, 256)))
    for a, nm in ((axa, "cc"), (axb, "cv")):
        q = R["fields"][nm]; xy = q["xy"]; i = q["imax"]
        sc = a.scatter(xy[:, 0], xy[:, 1], c=q["c"], s=1.9, marker="s", lw=0, cmap=cmap, vmin=-8, vmax=13, rasterized=True)
        a.plot(xy[i, 0], xy[i, 1], marker="o", ms=5, mfc="none", mec="w", mew=1.6, zorder=4)
        a.plot(xy[i, 0], xy[i, 1], marker="o", ms=5, mfc="none", mec="k", mew=0.7, zorder=5)
        a.annotate(q["lab"], xy[i], xytext=(58, 88), fontsize=7.5, ha="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="k", shrinkA=0, shrinkB=2.5),
                   bbox=dict(boxstyle="square,pad=0.15", fc="w", ec="none"), zorder=6)
        a.set_aspect("equal"); a.set_xlim(-2, 104); a.set_ylim(-2, 104)
        a.xaxis.set_major_locator(ticker.MultipleLocator(25)); a.yaxis.set_major_locator(ticker.MultipleLocator(25))
        a.set_xlabel("$x$ (mm)")
    axa.set_ylabel("$y$ (mm)")
    axb.tick_params(axis="y", labelleft=False)
    cb = fig.colorbar(sc, cax=cax)
    cb.outline.set_linewidth(0.5); cb.solids.set_rasterized(True)
    cb.ax.tick_params(direction="in", length=2.5, width=0.5, right=True, left=True)
    cb.set_label("Thinning after OP10 (%)")
    # (c) friction response
    mk = ["o", "s", "^"]; gs = {0: dict(color="k", ls="-"), 1: dict(color=GREY, ls=(0, (3.5, 1.6)))}
    axc.axvspan(0.08, 0.12, color="#e6e6e6", lw=0, zorder=0)
    axc.axhline(100 * R["USL"], color="k", lw=0.5, ls=(0, (4, 2)), zorder=1)
    for c in R["curves"]:
        s = gs[c["g"]]
        axc.plot(c["x"], c["y"], marker=mk[c["j"]], ms=2.6, lw=0.8, mew=0.6, mec=s["color"],
                 mfc="w" if c["g"] else s["color"], zorder=3, **s)
    axc.set_xlim(0.045, 0.155); axc.set_ylim(0.5, 23.5)
    axc.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    axc.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    axc.xaxis.set_minor_locator(ticker.MultipleLocator(0.025)); axc.tick_params(axis="x", which="minor", top=True, bottom=True)
    axc.yaxis.set_major_locator(ticker.MultipleLocator(5))
    axc.set_xlabel(r"Friction coefficient $\mu$"); axc.set_ylabel("Max. thinning (%)")
    l1 = legend(axc, [Line2D([], [], lw=0.8, **gs[0]), Line2D([], [], lw=0.8, **gs[1]),
                      Line2D([], [], color="k", lw=0.5, ls=(0, (4, 2))), Patch(color="#e6e6e6", lw=0)],
                ["concave", "convex", "USL", "lot-to-lot range"], loc="upper left", handlelength=1.8)
    axc.add_artist(l1)                                        # keep the first legend when the second is added
    legend(axc, [Line2D([], [], color=DGREY, marker=mk[j], ls="", ms=2.6, mew=0.6) for j in range(3)],
           ["100 kN", "300 kN", "500 kN"], loc="lower right", ncol=3, handlelength=0.8, handletextpad=0.3, columnspacing=0.8)
    # (d) policies
    axd = fig.add_axes([fx(13), fy(10.5), fx(180 - 13 - 13), fy(34)])
    x = np.arange(11)
    cols = [BARC] * 5 + [BARA, BARA, ACC, BARA, ACC, BARA]
    bb = axd.bar(x, R["cost"], width=0.64, color=cols, ec="k", lw=0.4, zorder=2)
    axd.errorbar(x, R["cost"], yerr=R["sd"], ecolor="k", **EB, zorder=3)
    for xi in (8, 9):                                          # b = 0.5 variants: hatched in the colour of the series
        bb[xi].set_facecolor("w"); bb[xi].set_edgecolor(cols[xi]); bb[xi].set_linewidth(0.7)
        bb[xi].set_hatch("//////"); bb[xi].set_hatchcolor(cols[xi]); bb[xi].set_hatch_linewidth(0.5)
    for xi, e_ in zip(x, R["esc"]):
        if e_ > 0:
            axd.text(xi, 0.035, "%.0f%%" % e_, ha="center", va="bottom", fontsize=7, bbox=NUMBOX, zorder=4)
    axd.axvline(4.5, color="k", lw=0.4, ls=(0, (1, 1.5)), zorder=1)
    axd.set_xlim(-0.6, 10.6); axd.set_ylim(0, 2.0)
    axd.set_yticks(np.arange(0, 1.76, 0.25))
    axd.set_xticks(x)
    axd.set_xticklabels(["Static RO", "RO + ACI", "+ residual\nfilter", "+ context\nfilter", "+ physics\nfilter", "Random",
                         "VoI (hold)", "VoI-R", "VoI,\n$b$ = 0.5", "VoI-R,\n$b$ = 0.5", "All (no cap)"])
    axd.tick_params(axis="x", which="both", bottom=False, top=False)
    axd.tick_params(axis="y", right=False)
    axd.set_ylabel("Expected cost per part")
    # group names of the two blocks of variants as category labels on the top axis
    top = axd.secondary_xaxis("top")
    top.set_xticks([2.0, 7.5]); top.set_xticklabels(["Calibration and backfeeding", "Arbitration (on physics-informed filter)"])
    top.tick_params(length=0, pad=2.5)
    a2 = axd.twinx()
    a2.plot(x, R["hold"], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5, zorder=5)
    a2.set_ylim(-18.5, 79); a2.set_yticks(np.arange(0, 61, 20))
    a2.tick_params(axis="y", direction="in", right=True, left=False)
    a2.set_ylabel("Hold rate (%)")
    legend(a2, [Line2D([], [], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5)], ["hold rate"],
           loc="upper right", handlelength=2.0, bbox_to_anchor=(1.0, 0.86))
    for a, s in ((axa, "a"), (axb, "b"), (axc, "c"), (axd, "d")):
        dx = 0.052 if s in "ad" else (0.022 if s == "b" else 0.05)
        fig.text(a.get_position().x0 - dx, a.get_position().y1 + (0.035 if s == "d" else 0), "(%s)" % s, ha="left", va="top", fontsize=8)
    save(fig, 12, "ddacs")


# ============================================================================ F13: TubeBEND rotary draw bending (fig9)
TB_NAMES = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "Random escalation", "Hold-only VoI",
            "Escalate all ambiguous", "Full framework (VoI-R)"]


def _F13_data():
    cwd = os.getcwd(); os.chdir(REAL); sys.path.insert(0, str(REAL))
    try:
        import exp7_real as E
        n0 = 80
        tr = np.arange(n0); te = np.arange(n0, E.N)
        ro = E.ROChannel(E.Xs[tr], E.P[tr], E.Y[tr, 1], nmc=400)
        hf = E.SensorChannel(E.Xl[tr], E.Y[tr])
        Z = E.nrm(E.Xs[te], ro.Xref)
        ms = [g(Z) for g in ro.g]; M = np.column_stack([m for m, s in ms]); S = np.column_stack([s for m, s in ms])
        eps = ro.rng.standard_normal((400, len(te), ro.r))
        F = ro.mean + (M[None] + S[None] * eps) @ ro.V
        m1, s1 = ro.predict(E.Xs[te]); m2, s2 = hf.predict(E.Xl[te])
        res = json.load(open(REAL / "exp7_real.json"))
        order = np.argsort(E.Y[te, 0]); pick = [order[int(0.1 * len(order))], order[int(0.55 * len(order))], order[int(0.97 * len(order))]]
        tubes = []
        for j in pick:
            lo, hi = np.percentile(F[:, j], [2.5, 97.5], axis=0)
            tubes.append(dict(lo=100 * lo, hi=100 * hi, mean=100 * F[:, j].mean(0), meas=100 * E.P[te[j]][::3]))
        y = E.Y[te, 1]
        n = TB_NAMES
        out = dict(ang=np.arange(45), tubes=tubes, USL=100 * E.HI[0], y=y, m1=m1[:, 1], m2=m2[:, 1], F=F, pick=pick,
                   mae1=np.mean(np.abs(y - m1[:, 1])), mae2=np.mean(np.abs(y - m2[:, 1])),
                   cost=[np.mean([r["cost"] for r in res[k]]) for k in n], sd=[np.std([r["cost"] for r in res[k]]) for k in n],
                   hold=[np.mean([r["hold"] for r in res[k]]) for k in n], esc=[np.mean([r["esc"] for r in res[k]]) for k in n])
    finally:
        os.chdir(cwd); sys.path.remove(str(REAL))
    return out


def F13():
    R = _F13_data()
    g, written = capture_script(REAL / "fig9.py")
    f0 = g["fig"]; ck = Check("F13")
    assert g["names"] == TB_NAMES
    ck.eq(g["F"], R["F"], "POD-GP draws F (400 x 235 x 45)", exact=True)
    ck.same(g["pick"], R["pick"], "picked test tubes")
    a0 = f0.axes
    la = lines(a0[0])
    for c, t in enumerate(R["tubes"]):
        ck.eq(la[2 * c].get_ydata(), t["mean"], "(a) mean, tube %d" % c)
        ck.eq(la[2 * c + 1].get_ydata(), t["meas"], "(a) measured, tube %d" % c)
        ck.eq(la[2 * c + 1].get_xdata(), R["ang"][::3], "(a) measured angles")
        v = a0[0].collections[c].get_paths()[0].vertices
        n = len(R["ang"])
        ck.eq(v[1:n + 1, 1], t["lo"], "(a) band lower, tube %d" % c); ck.eq(v[n + 2:2 * n + 2, 1][::-1], t["hi"], "(a) band upper, tube %d" % c)
    ck.eq(la[6].get_ydata(), [R["USL"]] * 2, "(a) USL")
    lb = lines(a0[1])
    ck.eq(lb[0].get_xdata(), R["y"], "(b) measured angle"); ck.eq(lb[0].get_ydata(), R["m1"], "(b) RO prediction")
    ck.eq(lb[1].get_xdata(), R["y"], "(b) measured angle"); ck.eq(lb[1].get_ydata(), R["m2"], "(b) sensor-channel prediction")
    lab1, lab2 = "RO (settings):\nMAE %.3f°" % R["mae1"], "sensor channel:\nMAE %.3f°" % R["mae2"]
    ck.same([lb[0].get_label(), lb[1].get_label()], [lab1, lab2], "(b) MAE labels")
    B0 = bars(a0[2])[0]
    ck.eq(B0["h"], R["cost"], "(c) cost")
    ck.eq(B0["err"][:, :, 1], np.column_stack([np.array(R["cost"]) - R["sd"], np.array(R["cost"]) + R["sd"]]), "(c) s.d.")
    ck.same(texts(a0[2]), ["%.0f%%" % e for e in R["esc"] if e > 0], "(c) escalation shares")
    ck.eq(lines(a0[3])[0].get_ydata(), R["hold"], "(c) hold rate")
    plt.close(f0)
    print("F13 identity: %d checks; POD-GP draws (exact), picked tubes, 3 mean/band/measured profiles, USL, 2 x 235 predicted angles, "
          "MAE labels (%s / %s), 7 bar heights and s.d., %d escalation shares and hold rate equal ../realdata/fig9.py (fig9_realdata.pdf); "
          "sources realdata/exp7_real.py data, exp7_real.json; the original run's side outputs %s went to a temp folder"
          % (ck.n, lab1.split("MAE ")[1], lab2.split("MAE ")[1], sum(e > 0 for e in R["esc"]), written))

    fig = plt.figure(figsize=(W2, 60 * MM))
    b0, hh = 0.185, 0.785
    ax = [fig.add_axes([0.052, b0, 0.19, hh]), fig.add_axes([0.317, b0, 0.18, hh]), fig.add_axes([0.567, b0, 0.37, hh])]
    ang = R["ang"]
    for t in R["tubes"]:
        ax[0].fill_between(ang, t["lo"], t["hi"], color=ACC, alpha=BAND_A, lw=0, zorder=1)
        ax[0].plot(ang, t["mean"], color=ACC, lw=0.9, zorder=2)
        ax[0].plot(ang[::3], t["meas"], ls="", marker="o", ms=2.6, mfc="w", mec="k", mew=0.6, zorder=3)
    ax[0].axhline(R["USL"], color="k", lw=0.5, ls=(0, (4, 2)), zorder=1)
    ax[0].set_xlim(-2, 46); ax[0].set_ylim(0.5, 9.4)
    ax[0].xaxis.set_major_locator(ticker.MultipleLocator(10))
    ax[0].set_xlabel("Arc angle (deg)"); ax[0].set_ylabel("Ovality (%)")
    legend(ax[0], [(Patch(color=ACC, alpha=BAND_A, lw=0), Line2D([], [], color=ACC, lw=0.9)),
                   Line2D([], [], ls="", marker="o", ms=2.6, mfc="w", mec="k", mew=0.6),
                   Line2D([], [], color="k", lw=0.5, ls=(0, (4, 2)))],
           ["POD-GP mean,\n95% band", "measured", "USL"], loc="upper right", handlelength=1.8)
    lim = [44.35, 45.65]
    ax[1].plot(lim, lim, color=GREY, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax[1].plot(R["y"], R["m1"], ls="", marker="o", ms=2.4, mfc=GREY, mec="none", alpha=0.6, zorder=2)
    ax[1].plot(R["y"], R["m2"], ls="", marker="s", ms=2.2, mfc=ACC, mec="none", alpha=0.65, zorder=3)
    ax[1].set_xlim(lim); ax[1].set_ylim(lim[0], 45.95)                # headroom above the data for the legend
    ax[1].xaxis.set_major_locator(ticker.MultipleLocator(0.4)); ax[1].yaxis.set_major_locator(ticker.MultipleLocator(0.4))
    ax[1].xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f")); ax[1].yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax[1].set_xlabel("Measured bend angle (deg)"); ax[1].set_ylabel("Predicted bend angle (deg)")
    legend(ax[1], [Line2D([], [], ls="", marker="o", ms=2.6, mfc=GREY, mec="none"), Line2D([], [], ls="", marker="s", ms=2.4, mfc=ACC, mec="none")],
           [lab1, lab2], loc="upper left", handlelength=0.9, labelspacing=0.45)
    a = ax[2]; x = np.arange(7)
    cols = [BARC] * 3 + [BARA, BARA, BARA, ACC]
    a.bar(x, R["cost"], width=0.64, color=cols, ec="k", lw=0.4, zorder=2)
    a.errorbar(x, R["cost"], yerr=R["sd"], ecolor="k", **EB, zorder=3)
    for xi, e_ in zip(x, R["esc"]):
        if e_ > 0:
            a.text(xi, 0.011, "%.0f%%" % e_, ha="center", va="bottom", fontsize=7, bbox=NUMBOX, zorder=4)
    a.set_xlim(-0.6, 6.6); a.set_ylim(0, 0.62); a.set_yticks(np.arange(0, 0.51, 0.1))
    a.set_xticks(x); a.set_xticklabels(["Static\nRO", "RO +\nACI", "+ filter", "Random", "VoI\n(hold)", "All, no\ncap", "VoI-R\n(ours)"])
    a.tick_params(axis="x", which="both", bottom=False, top=False); a.tick_params(axis="y", right=False)
    a.set_ylabel("Expected cost per tube")
    a2 = a.twinx()
    a2.plot(x, R["hold"], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5, zorder=5)
    a2.set_ylim(-15.6, 28.7); a2.set_yticks(np.arange(0, 26, 5))
    a2.tick_params(axis="y", direction="in", right=True, left=False)
    a2.set_ylabel("Hold rate (%)")
    legend(a2, [Line2D([], [], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5)], ["hold rate"],
           loc="upper right", handlelength=2.0)
    for a_, s in zip(ax, "abc"):
        fig.text(a_.get_position().x0 - 0.052, a_.get_position().y1, "(%s)" % s, ha="left", va="top", fontsize=8)
    save(fig, 13, "realdata")


# ============================================================================ F14: RDDAC deep-drawn and trimmed parts (fig11)
RD_NAMES = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "RO + ACI + contextual filter", "Random escalation",
            "Hold-only VoI", "Full framework (VoI-R)", "Escalate all ambiguous"]
RD_RUNS = ("Static RO gate", "RO + ACI", "RO + ACI + contextual filter")


def _F14_data():
    argv = list(sys.argv); sys.path.insert(0, str(HERE / "rddac"))
    try:
        sys.argv[:] = ["x", str(HERE / "rddac" / "rddac_small.csv")]       # as rddac/fig11.py does before the import
        import exp9_rddac as E
    finally:
        sys.argv[:] = argv; sys.path.remove(str(HERE / "rddac"))
    S = json.load(open(HERE / "rddac" / "exp9_summary.json"))
    d = E.D0[E.D0.geometry == "concave"].reset_index(drop=True); LO, HI = E.spec(d)
    orders = []
    for o in range(9):
        m = d.order.values == o; x = np.where(m)[0]
        orders.append(dict(x=x, y=d.H20.values[m], lab="%d kN, %s" % (d.blankholder_force.values[m][0], d.oil_type.values[m][0])))
    _lo, _hi = np.nanpercentile(d.H20.values, [0.5, 99.5]); _pad = 0.12 * (max(_hi, HI[1]) - min(_lo, LO[1]))
    temp = d.mean_punch_temp.rolling(25, min_periods=1).mean().values
    runs = S["runs"]; pts = []
    for k, nm in enumerate(RD_RUNS):
        v = runs[nm]
        for gm in ("concave", "convex"):
            y = [r["miscov"] for r in v if r["geom"] == gm]; n0 = [r["n0"] for r in v if r["geom"] == gm]
            pts.append(dict(k=k, geom=gm, x=np.array(n0) + 2.2 * (k - 1), y=np.array(y)))
    sm = S["summary"]; n = RD_NAMES
    return dict(N=len(d), orders=orders, LSL=LO[1], USL=HI[1], ylim=(min(_lo, LO[1]) - _pad, max(_hi, HI[1]) + _pad), temp=temp,
                pts=pts, cost=[sm[k]["J"] for k in n], sd=[sm[k]["Jsd"] for k in n], hold=[sm[k]["hold"] for k in n],
                esc=[sm[k]["esc"] for k in n], fa=[sm[k]["FA"] for k in n])


def F14():
    R = _F14_data()
    g, written = capture_script(HERE / "rddac" / "fig11.py")
    f0 = g["fig"]; ck = Check("F14")
    assert g["names"] == RD_NAMES
    A, At, B, Cc, Ct = f0.axes
    la = lines(A)
    for o, q in enumerate(R["orders"]):
        ck.eq(la[o if o == 0 else 2 * o - 1].get_xdata(), q["x"], "(a) order %d index" % o, exact=True)
        ck.eq(la[o if o == 0 else 2 * o - 1].get_ydata(), q["y"], "(a) order %d height range" % o, exact=True)
        if o:
            ck.eq(la[2 * o].get_xdata(), [q["x"][0]] * 2, "(a) order boundary %d" % o, exact=True)
    ck.eq(la[17].get_ydata(), [R["LSL"]] * 2, "(a) LSL"); ck.eq(la[18].get_ydata(), [R["USL"]] * 2, "(a) USL")
    ck.same([t for t in texts(A) if "kN" in t], [q["lab"].replace(", ", "\n") for q in R["orders"]], "(a) order labels")
    ck.eq(A.get_ylim(), R["ylim"], "(a) height-range axis limits")
    ck.eq(lines(At)[0].get_ydata(), R["temp"], "(a) punch temperature (25-part moving mean)")
    lb = lines(B)
    for q, l in zip(R["pts"], lb[:6]):
        ck.eq(l.get_xdata(), q["x"], "(b) n0 position"); ck.eq(l.get_ydata(), q["y"], "(b) miscoverage %s %s" % (RD_RUNS[q["k"]], q["geom"]))
    ck.eq(lb[6].get_ydata(), [5, 5], "(b) target")
    B0 = bars(Cc)[0]
    ck.eq(B0["h"], R["cost"], "(c) cost")
    ck.eq(B0["err"][:, :, 1], np.column_stack([np.array(R["cost"]) - R["sd"], np.array(R["cost"]) + R["sd"]]), "(c) s.d.")
    ck.same([t.get_text() for t in Cc.texts], [s for e_, f_ in zip(R["esc"], R["fa"]) for s in (["%.1f%%" % e_] if e_ > 0 else []) + ["FA %d" % f_]],
            "(c) escalation shares and FA counts")
    ck.eq(lines(Ct)[0].get_ydata(), R["hold"], "(c) hold rate")
    plt.close(f0)
    print("F14 identity: %d checks; 9 order series (%d concave parts, exact), order boundaries and labels, LSL/USL, axis limits, "
          "punch temperature, 6 miscoverage series, target, 8 bar heights and s.d., escalation shares and FA counts, hold rate equal "
          "rddac/fig11.py (fig11_rddac.pdf); sources rddac/rddac_small.csv via exp9_rddac, rddac/exp9_summary.json" % (ck.n, R["N"]))

    fig = plt.figure(figsize=(W2, 101 * MM))
    Wf, Hf = 180.0, 101.0
    fx = lambda mm: mm / Wf; fy = lambda mm: mm / Hf
    # (a) height range in record order
    A = fig.add_axes([fx(15), fy(56.5), fx(180 - 15 - 14), fy(36)])
    pc = {"coarse": LGREY, "fine": ACC, "medium": DGREY}
    for o, q in enumerate(R["orders"]):
        A.plot(q["x"], q["y"], ls="", marker="o", ms=1.0, mew=0, mfc=pc[q["lab"].split(", ")[1]], zorder=2, rasterized=True)
        if o:
            A.axvline(q["x"][0], color="k", lw=0.4, ls=(0, (1, 1.5)), zorder=1)
    A.axhline(R["LSL"], color="k", lw=0.5, ls=(0, (4, 2)), zorder=1); A.axhline(R["USL"], color="k", lw=0.5, ls=(0, (4, 2)), zorder=1)
    A.set_xlim(-20, R["N"] + 20); A.set_ylim(*R["ylim"])
    A.xaxis.set_major_locator(ticker.MultipleLocator(500))
    A.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: "%d" % v if v % 1000 == 0 else ""))
    A.yaxis.set_major_locator(ticker.MultipleLocator(5))
    A.set_xlabel("Part in record order (concave geometry)"); A.set_ylabel("Height range after OP20\n(scanner units)")
    A.tick_params(axis="x", which="both", top=False); A.tick_params(axis="y", right=False)
    top = A.secondary_xaxis("top")
    top.set_xticks([q["x"].mean() for q in R["orders"]]); top.set_xticklabels([q["lab"].replace(", ", "\n") for q in R["orders"]])
    top.tick_params(length=0, pad=2.5, labelsize=7.5)
    At = A.twinx()
    At.plot(np.arange(R["N"]), R["temp"], color="k", lw=0.8, zorder=3)
    At.set_ylim(10, 34); At.yaxis.set_major_locator(ticker.MultipleLocator(5))
    At.tick_params(axis="y", direction="in", right=True, left=False)
    At.set_ylabel("Punch temp. (°C)")
    # (b) miscoverage per run
    B = fig.add_axes([fx(15), fy(10.5), fx(41), fy(33)])
    ms = [("o", GREY, 3.2), ("s", "k", 2.9), ("^", ACC, 3.4)]
    B.axhline(5, color="k", lw=0.5, ls=(0, (4, 2)), zorder=1)
    for q in R["pts"]:
        m, c, s = ms[q["k"]]
        B.plot(q["x"], q["y"], ls="", marker=m, ms=s, mec=c, mfc=c if q["geom"] == "concave" else "w", mew=0.7, zorder=3)
    B.set_xlim(14, 56); B.set_ylim(3.5, 14.5); B.set_xticks([20, 30, 40, 50])
    B.yaxis.set_major_locator(ticker.MultipleLocator(2))
    B.set_xlabel("First-article parts per order $n_0$"); B.set_ylabel("RO miscoverage (%)")
    legend(B, [Line2D([], [], ls="", marker=m, ms=s, mec=c, mfc=c, mew=0.7) for m, c, s in ms]
           + [Line2D([], [], ls="", marker="o", ms=3.2, mec=DGREY, mfc="w", mew=0.7)],
           ["static split conformal", "ACI", "ACI + filter", "open: convex"], loc="upper right", handlelength=0.9, handletextpad=0.4)
    # (c) policies
    Cc = fig.add_axes([fx(73), fy(10.5), fx(180 - 73 - 14), fy(33)])
    x = np.arange(8)
    cols = [BARC] * 4 + [BARA, BARA, ACC, BARA]
    Cc.bar(x, R["cost"], width=0.64, color=cols, ec="k", lw=0.4, zorder=2)
    Cc.errorbar(x, R["cost"], yerr=R["sd"], ecolor="k", **EB, zorder=3)
    for xi, e_, f_, c_, s_ in zip(x, R["esc"], R["fa"], R["cost"], R["sd"]):
        if e_ > 0:
            Cc.text(xi, 0.03, "%.1f%%" % e_, ha="center", va="bottom", fontsize=7, bbox=NUMBOX, zorder=4)
        Cc.annotate("FA %d" % f_, (xi, c_ + s_), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    Cc.set_xlim(-0.6, 7.6); Cc.set_ylim(0, 1.3); Cc.set_yticks(np.arange(0, 1.01, 0.2))
    Cc.set_xticks(x)
    Cc.set_xticklabels(["Static\nRO", "RO +\nACI", "+ residual\nfilter", "+ context\nfilter", "Random", "VoI\n(hold)", "VoI-R", "All\n(no cap)"])
    Cc.tick_params(axis="x", which="both", bottom=False, top=False); Cc.tick_params(axis="y", right=False)
    Cc.set_ylabel("Expected cost per part")
    Ct = Cc.twinx()
    Ct.plot(x, R["hold"], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5, zorder=5)
    Ct.set_ylim(-28.0, 57.9); Ct.set_yticks(np.arange(0, 41, 20))
    Ct.tick_params(axis="y", direction="in", right=True, left=False)
    Ct.set_ylabel("Hold rate (%)")
    legend(Ct, [Line2D([], [], color="k", lw=0.8, marker="D", ms=3.0, mfc="k", mec="w", mew=0.5)], ["hold rate"],
           loc="upper right", handlelength=2.0)
    for a_, s, dx, dy in ((A, "a", 0.072, 0.075), (B, "b", 0.072, 0), (Cc, "c", 0.06, 0)):
        fig.text(a_.get_position().x0 - dx, a_.get_position().y1 + dy, "(%s)" % s, ha="left", va="top", fontsize=8)
    save(fig, 14, "rddac")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        style(); globals()[f]()
