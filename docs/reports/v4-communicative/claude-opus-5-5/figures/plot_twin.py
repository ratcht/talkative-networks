"""Figure: each communicating design minus its self twin, test accuracy, one dot per trial
seed, for every family and kind of group (E1). From ../data/strip.json (make_tables.py).

  .venv/bin/python docs/reports/v4-communicative/claude-opus-5-5/figures/plot_twin.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
strip = json.loads((HERE.parent / "data" / "strip.json").read_text())
DESIGNS = ["random-mean", "random-expert_attention", "fitted-mean", "fitted-expert_attention",
           "frozen-mean", "frozen-expert_attention"]
LABELS = ["random\nmean", "random\nattention", "fitted\nmean", "fitted\nattention", "frozen\nmean", "frozen\nattention"]
PANELS = [("vit", "alpha1", r"ViT, $\alpha=1$"), ("vit", "alpha0.1", r"ViT, $\alpha=0.1$"),
          ("resnet", "alpha1", r"ResNet, $\alpha=1$"), ("resnet", "alpha0.1", r"ResNet, $\alpha=0.1$")]
COLOURS = {"mean": "#2a78d6", "expert_attention": "#eb6834"}

fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
for ax, (arch, kind, title) in zip(axes.flat, PANELS):
  for x, d in enumerate(DESIGNS):
    ys = [100 * v for v in strip[f"{arch}|{kind}|{d}"]]
    c = COLOURS[d.split("-", 1)[1]]
    ax.scatter([x + (k - 2) * 0.06 for k in range(len(ys))], ys, s=14, color=c, alpha=0.8, linewidths=0)
    ax.hlines(sum(ys) / len(ys), x - 0.28, x + 0.28, color=c, linewidth=2)
  ax.axhline(0, color="#555555", linewidth=0.8)
  ax.set_title(title, fontsize=10)
  ax.set_xticks(range(len(DESIGNS)), LABELS, fontsize=8)
  ax.spines[["top", "right"]].set_visible(False)
for ax in axes[:, 0]:
  ax.set_ylabel("design $-$ its self twin\n(test accuracy, points)", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "twin.pdf")
print("wrote", HERE / "twin.pdf")
