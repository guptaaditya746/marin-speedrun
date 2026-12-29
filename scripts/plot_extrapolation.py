"""Chart of the extrapolation check: predicted minus observed final score per seed."""
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12})

data = json.loads(Path("results/extrapolation.json").read_text())
groups = [("128", "independent", TEAL), ("128", "shared", ORANGE), ("256", "independent", TEAL),
          ("256", "shared", ORANGE)]
fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
ax.axvline(0, color=INK, lw=0.8)
for y, (width, arm, colour) in enumerate(groups):
    errors = np.array([v[arm]["error"] for k, v in data.items() if k.startswith(f"width{width}-")])
    ax.scatter(errors, np.full(len(errors), y), s=55, color=colour, alpha=0.8, zorder=3)
    ax.text(0.052, y, f"mean {errors.mean():+.3f}", va="center", fontsize=9, color=MUTED)
ax.set_yticks(range(len(groups)), [f"width {w}, {a}" for w, a, _ in groups])
ax.invert_yaxis()
ax.set_xlim(-0.05, 0.05)
ax.set_xlabel("predicted minus observed bits per byte at the largest budget (0 = perfect)")
ax.grid(axis="x", color="#ECEDF1")
agree = sum(v["rank_agrees"] for v in data.values())
ax.set_title("A curve fitted to three budgets predicted the fourth closely")
fig.text(0.01, -0.06, f"Each dot is one seed. The fit uses the three smaller budgets only. It picked the better model "
         f"in {agree} of {len(data)} seed pairs, but at width 128 it was too optimistic for the shared model.",
         fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/extrapolation.png", dpi=200, bbox_inches="tight")
