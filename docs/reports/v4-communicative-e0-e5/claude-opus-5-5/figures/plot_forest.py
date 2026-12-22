"""Figure: every alpha-1 design with frozen translations minus its self twin, test accuracy
points, one dot per trial seed and a bar at their mean. From ../data/forest.json
(make_tables.py). Static PDF, so no hover layer; the numbers are in the designs and E5 tables.

  .venv/bin/python docs/reports/v4-communicative-e0-e5/claude-opus-5-5/figures/plot_forest.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
forest = json.loads((HERE.parent / "data" / "forest.json").read_text())
LABELS = [
  "E1  base design: affine write", "E2  bottleneck write", "E2  FiLM write",
  "E2  gated write", "E3  summary, T = 1", "E3  summary, T = 4", "E3  summary, T = 16",
  "E4  positional_attention",
  "E5  block 2 → 6", "E5  block 2 → 8", "E5  block 4 → 6", "E5  block 4 → 8", "E5  block 6 → 8",
  "E5  block 6 → 10", "E5  block 8 → 10", "E5  block 8 → 12", "E5  block 10 → 12",
]
GROUP = {"E1": 0, "E2": 0, "E3": 1, "E4": 1, "E5": 2}
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated: dataviz validate_palette.js, light
NAMES = ["E1–E2: the write (decoder)", "E3–E4: the message and mixer", "E5: the pair of blocks"]

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.7), sharey=True)
for ax, (arch, title) in zip(axes, (("vit", "ViT"), ("resnet", "ResNet"))):
  rows = forest[arch]
  assert len(rows) == len(LABELS)
  for y, row in enumerate(rows):
    c = COLOURS[GROUP[row["block"]]]
    xs = [100 * v for v in row["each"]]
    ax.scatter(xs, [y] * len(xs), s=16, color=c, alpha=0.75, linewidths=0.6, edgecolors="white", zorder=3)
    ax.vlines(100 * row["mean"], y - 0.36, y + 0.36, color=c, linewidth=2.2, zorder=4)
  ax.axvline(0, color="#555555", linewidth=0.8, zorder=1)
  for y in (3.5, 7.5):
    ax.axhline(y, color="#dddddd", linewidth=0.6, zorder=0)
  ax.set_title(title, fontsize=9)
  ax.set_xlim(-1.2, 0.8)
  ax.grid(axis="x", color="#eeeeee", linewidth=0.6, zorder=0)
  ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(LABELS)), LABELS)
axes[0].invert_yaxis()
handles = [Line2D([], [], marker="o", linestyle="", color=c, label=n) for c, n in zip(COLOURS, NAMES)]
fig.supxlabel("design − its self twin (test accuracy, points)", fontsize=8, x=0.62, y=0.075)
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(HERE / "forest.pdf")
print("wrote", HERE / "forest.pdf")
