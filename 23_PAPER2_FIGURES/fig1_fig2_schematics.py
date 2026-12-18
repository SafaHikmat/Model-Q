"""Paper 2 - Fig. 1 (protocol) and Fig. 2 (architecture), drawn with matplotlib only.
Put this file in  IMD2020بري فاينل\\23_PAPER2_FIGURES\\fig1_fig2_schematics.py  and run with F5.
Writes fig1_protocol.png and fig2_architecture.png in the same folder. No data files are read.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY, DARK = "#1F5AA6", "#B35A00", "#7A7A7A", "#222222"


def make_helpers(ax, pad, rs):
    def box(x, y, w, h, text, fc="#F2F2F2", ec="#9A9A9A", tc=DARK, bold=False, fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size={rs}", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1, color="#555555", ls="-", lw=1.0, ms=8):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=ms))
    return box, arrow


# ---------------- Fig. 1: protocol
fig, ax = plt.subplots(figsize=(7.2, 3.3))
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
box, arrow = make_helpers(ax, 0.25, 0.8)
y1, h1 = 30, 11
ax.text(0.5, 44.3, "Data preparation (Section 3)", fontsize=8, color="#6B6B6B")
box(0.5, 36.5, 14, 6.5, "CASIA v2.0\n12,614 images")
box(0.5, 28, 14, 6.5, "IMD2020\n2,424 images")
box(19, y1, 17, h1, "Grouped split\n70/10/20, merged\n14,809 images")
box(40, y1, 16, h1, "Metadata check\n(original files)\nAUC 0.992")
box(60, y1, 16, h1, "Non-JPEG\n→ JPEG\nAUC 0.990")
box(80, y1, 19.5, h1, "Re-save all\nJPEG Q95, 4:4:4\nAUC 0.732", fc="#E3ECF7", ec=BLUE)
arrow(14.8, 39.7, 18.8, 37.5); arrow(14.8, 31.2, 18.8, 33.5)
for a, b in [(36.3, 39.8), (56.3, 59.8), (76.3, 79.8)]:
    arrow(a, y1 + h1 / 2, b, y1 + h1 / 2)
ax.text(0.5, 21.6, "Models and tests (Sections 4 and 5)", fontsize=8, color="#6B6B6B")
box(10, 9, 26, 9.5, "Model-O and Control-O\ntrained on original files", ec=GREY)
box(66, 9, 26, 9.5, "Model-Q (proposed)\ntrained on re-saved files", fc="#E3ECF7", ec=BLUE, tc=BLUE, bold=True)
box(23, 0.3, 54, 6.5, "Test: CASIA v2.0 and IMD2020 (original and re-saved files),\nCASIA v1.0 (never used in training), JPEG re-compression")
arrow(27.5, 29.8, 24, 18.8, color=GREY, ls="--"); ax.text(27, 24, "original files", fontsize=7, color="#6B6B6B")
arrow(89.75, 29.8, 82, 18.8, color=BLUE); ax.text(87, 24, "re-saved files", fontsize=7, color=BLUE)
arrow(23, 8.8, 30, 7.0, color=GREY, ls="--"); arrow(79, 8.8, 70, 7.0, color=BLUE)
fig.savefig(HERE / "fig1_protocol.png"); plt.close(fig)

# ---------------- Fig. 2: architecture
fig, ax = plt.subplots(figsize=(7.2, 3.9))
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
box, arrow0 = make_helpers(ax, 0.2, 0.6)
arrow = lambda *a, **k: arrow0(*a, lw=0.9, ms=7, **k)
enc = ["Full-res conv\n16 ch, 1/1", "Stem\n64 ch, 1/2", "Layer 1\n64 ch, 1/4", "Layer 2\n128 ch, 1/8", "Layer 3\n256 ch, 1/16", "Layer 4\n512 ch, 1/32"]
dec = ["Up 0\n16 ch, 1/1", "Up 1\n16 ch, 1/2", "Up 2\n32 ch, 1/4", "Up 3\n64 ch, 1/8", "Up 4\n128 ch, 1/16"]
ys = [50, 42, 34, 26, 18, 10]; bh = 6.2
EX, EW, DX, DW, SX, SW = 33, 15, 62, 15, 9, 15
box(0.5, 50, 12, bh, "RGB image\n(native size)")
box(SX, 34, SW, 10, "SRM filters\n3 filters × RGB\n= 9 noise maps", fc="#FBEFE3", ec=ORANGE, tc=ORANGE)
box(SX, 18, SW, 10, "Noise pyramid\n6 scales", fc="#FBEFE3", ec=ORANGE, tc=ORANGE)
arrow(6.5, 49.8, 14, 44.3, color=ORANGE); arrow(16.5, 33.8, 16.5, 28.3, color=ORANGE)
for i, (t, y) in enumerate(zip(enc, ys)):
    box(EX, y, EW, bh, t, fc="#E3ECF7", ec=BLUE)
    if i < 5:
        arrow(EX + EW / 2, y - 0.2, EX + EW / 2, ys[i + 1] + bh + 0.2, color=BLUE)
    arrow(SX + SW + 0.3, 23, EX - 0.3, y + bh / 2, color=ORANGE, ls=(0, (3, 2)))
arrow(12.8, 53.1, EX - 0.2, 53.1)
ax.text(EX + EW / 2, 57.6, "Encoder (ResNet34, ImageNet)", ha="center", fontsize=8, color=BLUE)
ax.text(17, 5.5, "added through 1 × 1 conv\nstarting at zero", ha="center", fontsize=7, color=ORANGE)
for i, (t, y) in enumerate(zip(dec, ys[:5])):
    box(DX, y, DW, bh, t)
    arrow(EX + EW + 0.3, y + bh / 2, DX - 0.3, y + bh / 2, color=GREY)
    if i < 4:
        arrow(DX + DW / 2, ys[i + 1] + bh + 0.2, DX + DW / 2, y - 0.2)
arrow(EX + EW + 0.3, ys[5] + bh / 2, DX + DW / 2, ys[4] - 0.2)
ax.text(DX + DW / 2, 57.6, "Decoder (U-Net style)", ha="center", fontsize=8, color=DARK)
ax.text((EX + EW + DX) / 2, 46.8, "skip", ha="center", fontsize=7, color="#6B6B6B")
box(83, 50, 16.5, bh, "1 × 1 conv\n→ tampering mask")
arrow(DX + DW + 0.3, 53.1, 82.8, 53.1)
box(80, 4, 19.5, 9, "Avg + max pooling\n(valid area) → linear\n→ authentic / tampered")
arrow(EX + EW + 0.3, ys[5] + 1.0, 79.8, 8.5)
fig.savefig(HERE / "fig2_architecture.png"); plt.close(fig)
print("Saved in", HERE)
