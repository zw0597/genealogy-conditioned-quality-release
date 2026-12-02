"""Fig. 9: real-data validation on the TubeBEND rotary draw bending data."""
import numpy as np, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
HERE = os.path.dirname(os.path.abspath(__file__))
_LATEX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "latex", "figs"))
OUT = os.environ.get("FIG_OUT", _LATEX if os.path.isdir(_LATEX) else os.path.join(HERE, "figs"))
os.makedirs(OUT, exist_ok=True)
os.chdir(HERE); sys.path.insert(0, HERE)
import exp7_real as E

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


n0 = 80
tr = np.arange(n0); te = np.arange(n0, E.N)
ro = E.ROChannel(E.Xs[tr], E.P[tr], E.Y[tr, 1], nmc=400)
hf = E.SensorChannel(E.Xl[tr], E.Y[tr])
Z = E.nrm(E.Xs[te], ro.Xref)
ms = [g(Z) for g in ro.g]; M = np.column_stack([m for m, s in ms]); S = np.column_stack([s for m, s in ms])
eps = ro.rng.standard_normal((400, len(te), ro.r))
F = ro.mean + (M[None] + S[None] * eps) @ ro.V
m1, s1 = ro.predict(E.Xs[te]); m2, s2 = hf.predict(E.Xl[te])
res = json.load(open(os.path.join(HERE, "exp7_real.json")))

fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.25), gridspec_kw=dict(wspace=0.45, width_ratios=[1.05, 1.0, 1.25]))
ang = np.arange(45)
# pick three test tubes spanning the range of ovality
order = np.argsort(E.Y[te, 0]); pick = [order[int(0.1 * len(order))], order[int(0.55 * len(order))], order[int(0.97 * len(order))]]
for c, j in enumerate(pick):
    lo, hi = np.percentile(F[:, j], [2.5, 97.5], axis=0)
    ax[0].fill_between(ang, 100 * lo, 100 * hi, color=C[c], alpha=0.18, lw=0)
    ax[0].plot(ang, 100 * F[:, j].mean(0), color=C[c], lw=1.2)
    ax[0].plot(ang[::3], 100 * E.P[te[j]][::3], ls="none", marker="o", ms=2.6, mfc="white", mec=C[c], mew=0.8)
ax[0].axhline(100 * E.HI[0], color="#999999", ls="--", lw=0.8)
ax[0].text(51.5, 100 * E.HI[0] + 0.12, "USL", fontsize=6.3, color="#666666", ha="right", va="bottom")
ax[0].set_xlabel("arc angle (deg)"); ax[0].set_ylabel("ovality (%)")
ax[0].plot([], [], color="#444444", lw=1.2, label="POD-GP mean, 95% band"); ax[0].plot([], [], ls="none", marker="o", ms=2.6, mfc="white", mec="#444444", label="measured")
ax[0].legend(fontsize=6.0, loc="upper right", handlelength=1.4)
ax[0].set_ylim(0.5, 8.4); ax[0].set_xlim(-2, 52); ax[0].set_xticks([0, 20, 40])
# bend angle: predicted vs measured
y = E.Y[te, 1]
ax[1].plot(y, m1[:, 1], "o", ms=2.4, color=C[0], alpha=0.55, mew=0, label="RO (settings):\nMAE %.3f°" % np.mean(np.abs(y - m1[:, 1])))
ax[1].plot(y, m2[:, 1], "s", ms=2.4, color=C[1], alpha=0.65, mew=0, label="sensor channel:\nMAE %.3f°" % np.mean(np.abs(y - m2[:, 1])))
lim = [44.35, 45.65]; ax[1].plot(lim, lim, color="#888888", lw=0.7, ls=":")
ax[1].set_xlim(lim); ax[1].set_ylim(lim); ax[1].set_xlabel("measured bend angle (deg)"); ax[1].set_ylabel("predicted (deg)")
ax[1].legend(fontsize=6.0, loc="upper left", handlelength=1.0)
# policies: cost (bars) and hold rate (markers)
names = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "Random escalation", "Hold-only VoI", "Escalate all ambiguous", "Full framework (VoI-R)"]
lab = ["static RO", "RO+ACI", "+filter", "random", "VoI (hold)", "all, no cap", "VoI-R (ours)"]
cost = [np.mean([r["cost"] for r in res[n]]) for n in names]; sd = [np.std([r["cost"] for r in res[n]]) for n in names]
hold = [np.mean([r["hold"] for r in res[n]]) for n in names]; esc = [np.mean([r["esc"] for r in res[n]]) for n in names]
cols = ["#bbbbbb", "#9ecae1", "#6baed6", C[4], C[3], "#888888", C[0]]
x = np.arange(len(names))
ax[2].bar(x, cost, yerr=sd, color=cols, width=0.68, error_kw=dict(lw=0.6, capsize=1.5))
ax[2].set_xticks(x); ax[2].set_xticklabels(lab, fontsize=6, rotation=38, ha="right", rotation_mode="anchor"); ax[2].set_ylabel("expected cost per tube")
ax[2].grid(axis="x", visible=False)
a2 = ax[2].twinx(); a2.plot(x, hold, color="#333333", marker="D", ms=3.2, mec="white", mew=0.5, lw=0.8, label="hold rate")
a2.set_ylabel("hold rate (%)", fontsize=7)
a2.legend(fontsize=6.3, loc="upper right", borderaxespad=0.1)
a2.spines["top"].set_visible(False); a2.grid(False); a2.tick_params(labelsize=6.5)
# right-axis range chosen so that the hold-rate curve runs above all error bars (no marker/bar overlap)
a2.set_ylim(-15.6, 28.7); a2.set_yticks(np.arange(0, 26, 5)); a2.spines["right"].set_bounds(0, 25)
for xi, e_ in zip(x, esc):
    if e_ > 0: ax[2].text(xi, 0.012, "%.0f%%" % e_, ha="center", va="bottom", fontsize=5.4, color="#111111", bbox=BOX)
ax[2].set_ylim(0, 0.62); ax[2].set_yticks(np.arange(0, 0.51, 0.1))
label_panels(fig, ax, ["(a)", "(b)", "(c)"])
fig.savefig(os.path.join(OUT, "fig9_realdata.pdf"), bbox_inches="tight")
json.dump(dict(mae_ro=np.abs(E.Y[te] - m1).mean(0).tolist(), mae_hf=np.abs(E.Y[te] - m2).mean(0).tolist(),
               cov95_ro=(np.abs(E.Y[te] - m1) <= 1.96 * s1).mean(0).tolist(), cov95_hf=(np.abs(E.Y[te] - m2) <= 1.96 * s2).mean(0).tolist(),
               rank=int(ro.r)), open(os.path.join(HERE, "fig9_stats.json"), "w"))
print("done")
