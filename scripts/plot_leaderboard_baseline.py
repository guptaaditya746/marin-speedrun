"""Chart: Paloma c4_en bits per byte against model FLOPs.

Our PyTorch port of nano_arch_ablations/00_baseline (learning curve per seed) on top of the public
leaderboard points from runs.json. Reads results/leaderboard_baseline.json, writes
docs/figures/leaderboard_baseline.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, GREY = "#191919", "#666666", "#ECEDF1", "#B9BCC6"
SEEDS = ["#257de0", "#f47230", "#00b894"]  # fixed categorical order: seed 0, 1, 2
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 11})

res = json.loads(Path("results/leaderboard_baseline.json").read_text())
board = res["leaderboard_runs_json"]["runs"]
entry = res["leaderboard_entry"]
runs = res["runs"]

fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.25, 1]))
for a in (ax, zoom):
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
    nano = [r for r in board if r["run_name"].startswith("nano_arch_ablations/")]
    other = [r for r in board if not r["run_name"].startswith("nano_arch_ablations/")]
    a.scatter([r["model_flops"] for r in other], [r["bpb"] for r in other], s=14, color=GREY,
              label="other leaderboard runs", zorder=2)
    a.scatter([r["model_flops"] for r in nano], [r["bpb"] for r in nano], s=22, facecolor="white",
              edgecolor=MUTED, lw=1, label="nano ablation ladder (01-10)", zorder=3)
    a.scatter([entry["model_flops"]], [entry["bpb"]], s=110, marker="*", color=INK, zorder=6,
              label=f"00_baseline (Marin, JAX): {entry['bpb']:.4f}")
    for i, r in enumerate(runs):
        c = SEEDS[r["seed"] % 3]
        curve = r["learning_curve"]
        a.plot([p["model_flops"] for p in curve], [p["bpb"] for p in curve], color=c, lw=2, zorder=4,
               marker="o", ms=4, label=f"our PyTorch port, seed {r['seed']}" + ("" if r["steps"] == 1000 else
                                                                                   f" ({r['steps']} steps)"))
        f = curve[-1]
        a.scatter([f["model_flops"]], [f["bpb"]], s=70, color=c, edgecolor="white", lw=2, zorder=5)
ax.set_xscale("log")
ax.set_ylim(0.85, 2.1)
ax.set_xlabel("model FLOPs (3 x forward FLOPs x training tokens), log scale")
ax.set_ylabel("Paloma c4_en val bits per byte (lower is better)")
ax.set_title("Our learning curve against the public leaderboard")
ax.legend(fontsize=8, frameon=False, loc="upper right")

zoom.set_xlim(entry["model_flops"] * 0.55, entry["model_flops"] * 1.12)
zoom.set_ylim(1.26, 1.42)
zoom.axhspan(entry["bpb"] - 0.015, entry["bpb"] + 0.015, color="#cce3fd", alpha=0.6, zorder=1, lw=0)
zoom.text(entry["model_flops"] * 0.56, entry["bpb"] + 0.017, "target band: 1.3160 +/- 0.015", fontsize=8,
          color=MUTED)
for r in runs:
    f = r["learning_curve"][-1]
    if r["steps"] == 1000:
        zoom.annotate(f"seed {r['seed']}: {f['bpb']:.4f}", (f["model_flops"], f["bpb"]),
                      xytext=(-150, -40 - 14 * r["seed"]), textcoords="offset points", fontsize=8, color=INK,
                      arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
zoom.set_xlabel("model FLOPs (linear scale, zoomed)")
zoom.set_title("Zoom on the end of training")
s = res["summary"]
note = (f"Full 1,000-step runs: {s['n_full_seeds']}. " + s.get("decision", "").capitalize() +
        ". Our data: a different FineWeb-Edu sample from Marin's; same tokens, model, optimiser and FLOPs.")
fig.text(0.01, -0.04, note, fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/leaderboard_baseline.png", dpi=180, bbox_inches="tight")
print("saved docs/figures/leaderboard_baseline.png")
