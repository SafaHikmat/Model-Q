"""Paper 2 - Fig. 4: JPEG robustness of Model-Q (final, re-saved files) and Model-O (previous, original files).
Reads only saved summaries (no model, no GPU, no Test image):
  CASIA v2.0: 17_Q95_JPEG (Model-Q), 08_JPEG_FINAL test67 v2_test_jpeg (Model-O), 15_Q95_TEST (original files)
  IMD2020   : 19_IMD_JPEG new / old
Put this file in  IMD2020بري فاينل\\23_PAPER2_FIGURES\\fig4_jpeg_robustness.py  and run with F5.
Writes fig4_jpeg_robustness.png and jpeg_robustness_table.csv in the same folder.
"""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def J(rel):
    return json.loads((BASE / rel).read_text(encoding="utf-8-sig"))


s17 = J("17_Q95_JPEG/reports/jpeg17_FULL/summary.json")["results"]
s67 = J("08_JPEG_FINAL/reports/test67_FULL/v2_test_jpeg/summary.json")["results"]
s19n = J("19_IMD_JPEG/reports/jpeg19_FULL/new/summary.json")["results"]
s19o = J("19_IMD_JPEG/reports/jpeg19_FULL/old/summary.json")["results"]
s15 = J("15_Q95_TEST/reports/test15_FULL/summary.json")["parts"]
CONDS = ["Original", "Q95", "Q85", "Q75", "Q65"]


def triple(r):
    ci = r["macro_f1_primary_CI95"]
    return r["macro_f1_primary"], ci[0], ci[1]


data = {}
for ds, qsrc, osrc, q15, o15 in [("CASIA v2.0", s17, s67, "new_orig_casia", "old_orig_casia"),
                                 ("IMD2020", s19n, s19o, None, None)]:
    for model, src, p15 in [("Model-Q", qsrc, q15), ("Model-O", osrc, o15)]:
        vals = [triple(src["none"]) if "none" in src else triple(s15[p15])]
        vals += [triple(src[q]) for q in CONDS[1:]]
        data[(ds, model)] = np.array(vals)

with (HERE / "jpeg_robustness_table.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["dataset", "model", "condition", "macro_f1", "ci_low", "ci_high"])
    for (ds, model), arr in data.items():
        for c, (f, lo, hi) in zip(CONDS, arr):
            w.writerow([ds, model, c, round(f, 4), round(lo, 4), round(hi, 4)])

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
style = {"Model-Q": dict(color="#1F5AA6", marker="o", ls="-", lw=1.8, ms=5, z=3, label="Model-Q (re-saved training files)"),
         "Model-O": dict(color="#7A7A7A", marker="s", ls="--", lw=1.3, ms=4.5, z=2, label="Model-O (original training files)")}
ntp = {"CASIA v2.0": 906, "IMD2020": 398}
x = np.arange(len(CONDS))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
fig.subplots_adjust(wspace=0.14, top=0.80)
for ax, ds, let in zip(axes, ["CASIA v2.0", "IMD2020"], "ab"):
    for m in ["Model-Q", "Model-O"]:
        arr = data[(ds, m)]; s = style[m]
        ax.fill_between(x, arr[:, 1], arr[:, 2], color=s["color"], alpha=0.15, lw=0, zorder=1)
        ax.plot(x, arr[:, 0], color=s["color"], marker=s["marker"], ls=s["ls"], lw=s["lw"], ms=s["ms"], zorder=s["z"], label=s["label"])
    ax.set_xticks(x, ["Original", "95", "85", "75", "65"])
    ax.set_xlim(-0.25, len(x) - 0.75)
    ax.set_title(f"{ds} test (n = {ntp[ds]})")
    ax.set_xlabel("JPEG re-compression quality")
    ax.text(-0.18, 1.02, let, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
axes[0].set_ylabel("Macro pixel F1")
axes[0].set_ylim(0.2, 0.8)
axes[1].legend(loc="lower left", handlelength=2.6)
fig.suptitle("Model-Q is higher than Model-O at every JPEG quality", x=0.06, ha="left", fontsize=9)
fig.savefig(HERE / "fig4_jpeg_robustness.png")
print("Saved in", HERE)
