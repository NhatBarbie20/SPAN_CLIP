# Figure: unpredictable drift nu vs change of Last against c = 0.01 (data = Table udrift, full SPAN-CLIP, one order).
# Points of one setting are joined in order of c (0.01, 0.03, 0.1, 1). Run: python fig_udrift.py -> fig_udrift.pdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = [  # label, nu per c, dLast per c, colour (validated categorical slots), marker
    ("ImageNet-R, 10 tasks", [.001, .003, .007, .020], [0, .58, 1.30, 1.28], "#257de0", "o"),
    ("CIFAR-100, 10 tasks", [.007, .010, .020, .041], [0, -.24, -.46, -3.85], "#f47230", "s"),
    ("TinyImageNet, Inc 10", [.005, .010, .022, .046], [0, -.09, -.45, -6.11], "#00b894", "^"),
    ("CIFAR-100, 20 tasks", [.014, .027], [-1.04, -6.42], "#f2a600", "D"),
    ("CIFAR-100, 50 tasks", [.019], [-1.67], "#ee7fac", "v"),
]
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(3.3, 1.55))
ax.axhline(0, color="#9c9c9c", lw=0.5, zorder=0)
ax.axvline(0.01, color="#444444", lw=0.8, ls="--", zorder=0)
ax.text(0.0105, -6.3, r"budget $\nu = 0.01$", fontsize=6, color="#444444", ha="left", va="bottom")
for lab, x, y, col, mk in S:
    ax.plot(x, y, color=col, lw=1.0, zorder=1)
    ax.scatter(x, y, s=16, color=col, marker=mk, edgecolors="#333333", linewidths=0.4, label=lab, zorder=2)
ax.set_xscale("log")
ax.set_xlabel(r"unpredictable drift $\nu$ (mean over tasks)")
ax.set_ylabel(r"$\Delta$Last vs. $c = 0.01$")
ax.set_ylim(-6.8, 2.0)
ax.tick_params(width=0.5, length=2)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="lower left", fontsize=5.5, frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
fig.tight_layout(pad=0.2)
fig.savefig("fig_udrift.pdf")
fig.savefig("fig_udrift.png", dpi=200)
