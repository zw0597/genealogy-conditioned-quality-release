"""Fig. 11: release of real deep-drawn and trimmed parts (RDDAC)."""
import numpy as np, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
HERE = os.path.dirname(os.path.abspath(__file__))
_LATEX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "latex", "figs"))
OUT = os.environ.get("FIG_OUT", _LATEX if os.path.isdir(_LATEX) else os.path.join(HERE, "figs"))
os.makedirs(OUT, exist_ok=True)
sys.argv = ["x", os.path.join(HERE, "rddac_small.csv")]
sys.path.insert(0, HERE)
import exp9_rddac as E

# common style of the data figures (Arial/Helvetica to match the TikZ schematics, Okabe-Ito colours)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                     "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.fallback": "stixsans",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
                     "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
                     "lines.linewidth": 1.3, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                     "legend.frameon": False, "legend.borderaxespad": 0.3, "legend.handletextpad": 0.5,
                     "legend.columnspacing": 1.2, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


def label_panels(fig, axes, labels, pad=5.0, align=False):
    """Bold panel labels, left-aligned with the y-axis label of each panel and placed just above the axes
    (or level with the axes title); computed after layout so they never run into neighbouring panels.
    align=True puts all labels of the call on one common baseline (one row of panels)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); pos = []
    for ax in axes:
        bb = ax.yaxis.get_tightbbox(r)
        ext = ax.get_window_extent(r)
        x0 = min(bb.x0, ext.x0) if bb is not None else ext.x0 - 4 * fig.dpi / 72
        y0 = ext.y1 + pad * fig.dpi / 72
        if ax.get_title():
            y0 = ax.title.get_window_extent(r).y0
        pos.append([x0, y0])
    if align:
        for p in pos: p[1] = max(q[1] for q in pos)
    for (x0, y0), s in zip(pos, labels):
        fig.text(*inv.transform((x0, y0)), s, fontsize=9, fontweight="bold", ha="left", va="bottom")


BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)   # backing of in-bar numbers


C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#555555", "#999999"]
S = json.load(open(os.path.join(HERE, "exp9_summary.json")))


fig = plt.figure(figsize=(7.3, 4.7))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 1.1], hspace=0.62)
gt = gs0[0].subgridspec(1, 1)
gb = gs0[1].subgridspec(1, 2, width_ratios=[0.85, 2.0], wspace=0.32)
# (a) measured trimmed-part height range of the concave orders, spec limits and punch temperature
ax = fig.add_subplot(gt[0])
d = E.D0[E.D0.geometry == "concave"].reset_index(drop=True); LO, HI = E.spec(d)
cols = ["#1b9e77", "#d95f02", "#7570b3"]
for o in range(9):
    m = d.order.values == o; x = np.where(m)[0]
    lab = "%d kN, %s" % (d.blankholder_force.values[m][0], d.oil_type.values[m][0])
    ax.plot(x, d.H20.values[m], ".", ms=1.3, color=cols[o % 3], alpha=0.6, rasterized=True)
    # production-order labels in a band above the axes, clear of the data and the temperature curve
    ax.text(x.mean(), 1.025, lab.replace(", ", "\n"), ha="center", va="bottom", fontsize=5.8, color="#444444",
            transform=ax.get_xaxis_transform(), linespacing=1.1)
    if o: ax.axvline(x[0], color="#bbbbbb", lw=0.5)
ax.axhline(LO[1], color="#c0392b", ls="--", lw=0.8); ax.axhline(HI[1], color="#c0392b", ls="--", lw=0.8)
ax.text(len(d) + 250, HI[1] + 0.3, "USL", fontsize=6.3, color="#c0392b", va="bottom", ha="right")
ax.text(len(d) + 250, LO[1] - 0.3, "LSL", fontsize=6.3, color="#c0392b", va="top", ha="right")
ax.set_xlim(-20, len(d) + 260)
_lo, _hi = np.nanpercentile(d.H20.values, [0.5, 99.5]); _pad = 0.12 * (max(_hi, HI[1]) - min(_lo, LO[1]))
ax.set_ylim(min(_lo, LO[1]) - _pad, max(_hi, HI[1]) + _pad)
ax.set_xlabel("part in record order (concave geometry)"); ax.set_ylabel("height range after OP20\n(scanner units)")
a2 = ax.twinx(); a2.plot(np.arange(len(d)), d.mean_punch_temp.rolling(25, min_periods=1).mean(), color="#333333", lw=0.8)
a2.set_ylabel("punch temp. (°C)", fontsize=7); a2.set_ylim(10, 34); a2.grid(False); a2.spines["top"].set_visible(False)
a2.tick_params(labelsize=6.5)
AXA = ax
# (b) miscoverage per run: static vs adaptive
ax = fig.add_subplot(gb[0])
runs = S["runs"]
for k, (nm, c, mk) in enumerate((("Static RO gate", "#999999", "o"), ("RO + ACI", C[0], "s"), ("RO + ACI + contextual filter", C[2], "^"))):
    v = runs[nm]
    for g, off in (("concave", -0.12), ("convex", 0.12)):
        y = [r["miscov"] for r in v if r["geom"] == g]; n0 = [r["n0"] for r in v if r["geom"] == g]
        ax.plot(np.array(n0) + 2.2 * (k - 1), y, mk, ms=3.3, color=c, mfc=c if g == "concave" else "white", mew=0.8,
                label=None)
ax.axhline(5, color="#c0392b", ls="--", lw=0.8); ax.text(35, 5.2, "target", fontsize=6.3, color="#c0392b", ha="center", va="bottom")
ax.set_xlabel("first-article parts per order $n_0$"); ax.set_ylabel("RO miscoverage (%)"); ax.set_xticks([20, 30, 40, 50])
from matplotlib.lines import Line2D
h = [Line2D([], [], color="#999999", marker="o", ls="none", ms=3.3, label="static split conformal"),
     Line2D([], [], color=C[0], marker="s", ls="none", ms=3.3, label="ACI"),
     Line2D([], [], color=C[2], marker="^", ls="none", ms=3.3, label="ACI + filter"),
     Line2D([], [], color="#555555", marker="o", ls="none", ms=3.3, mfc="white", label="open: convex")]
ax.legend(handles=h, fontsize=6.0, loc="upper right", handlelength=1.0, borderaxespad=0.1, labelspacing=0.35)
ax.set_ylim(3.5, 14.5)
AXB = ax
# (c) policies
ax = fig.add_subplot(gb[1])
names = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "RO + ACI + contextual filter", "Random escalation",
         "Hold-only VoI", "Full framework (VoI-R)", "Escalate all ambiguous"]
lab = ["static RO", "RO + ACI", "+ residual filter", "+ context filter", "random", "VoI (hold)", "VoI-R", "all (no cap)"]
sm = S["summary"]
cost = [sm[n]["J"] for n in names]; sd = [sm[n]["Jsd"] for n in names]; hold = [sm[n]["hold"] for n in names]
esc = [sm[n]["esc"] for n in names]; fa = [sm[n]["FA"] for n in names]
cols = ["#bbbbbb", "#9ecae1", "#6baed6", "#2171b5", C[4], C[3], C[0], "#888888"]
x = np.arange(len(names))
ax.bar(x, cost, yerr=sd, color=cols, width=0.66, error_kw=dict(lw=0.6, capsize=1.5))
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6, rotation=30, ha="right", rotation_mode="anchor")
ax.set_ylabel("expected cost per part"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 1.3)
ax.set_yticks(np.arange(0, 1.01, 0.2))
for xi, e_, f_, c_, s_ in zip(x, esc, fa, cost, sd):
    if e_ > 0: ax.text(xi, 0.03, "%.1f%%" % e_, ha="center", va="bottom", fontsize=5.4, color="#111111", bbox=BOX)
    ax.annotate("FA %d" % f_, (xi, c_ + s_), xytext=(0, 3.5), textcoords="offset points", ha="center", va="bottom",
                fontsize=5.8, color="#333333")
a2 = ax.twinx(); a2.plot(x, hold, color="#333333", marker="D", ms=3.2, mec="white", mew=0.5, lw=0.8, label="hold rate")
# right-axis range chosen so that the hold-rate curve runs above all error bars and FA labels
a2.set_ylabel("hold rate (%)", fontsize=7); a2.set_ylim(-28.0, 57.9); a2.set_yticks(np.arange(0, 41, 20)); a2.spines["right"].set_bounds(0, 40)
a2.grid(False); a2.tick_params(labelsize=6.5)
a2.spines["top"].set_visible(False); a2.legend(fontsize=6.3, loc="upper right", borderaxespad=0.1)
label_panels(fig, [AXA], ["(a)"], pad=21)
label_panels(fig, [AXB, ax], ["(b)", "(c)"], align=True)
fig.savefig(os.path.join(OUT, "fig11_rddac.pdf"), bbox_inches="tight", dpi=300)
print("ok")
