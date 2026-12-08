"""Plot publication-quality Anytime MHPWL vs Wall-Clock Time convergence figures for 2D paper."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = Path(r"C:\Users\Lenovo\.gemini\antigravity\scratch\macro-proxy-analysis\wallclock_curves_2d.json")
OUT_DIR = DATA_PATH.parent
data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Determine which datasets have complete baselines
ready = [ds for ds in ("adaptec1", "adaptec2", "adaptec3")
         if data[ds].get("c2fplace") is not None and data[ds].get("egplace") is not None]
if not ready:
    ready = ["adaptec1", "adaptec2"]

fig, axes = plt.subplots(1, len(ready), figsize=(5.4 * len(ready), 4.1), dpi=220)
if len(ready) == 1:
    axes = [axes]

COLORS = {
    "ours_top12": "#1f4e79",   # deep navy
    "ours_top1": "#2e86ab",    # teal blue
    "c2fplace": "#d95f02",     # warm orange
    "egplace": "#7570b3",      # muted purple
}

for ax, ds in zip(axes, ready):
    d = data[ds]
    t_min = np.array(d["t_grid"]) / 60.0
    t_bo = d["t_bo_mean"] / 60.0

    def plot_band(key, label, ls="-", lw=2.0, alpha=0.14):
        obj = d.get(key)
        if not obj:
            return
        y = np.array([np.nan if v is None else v / 1e5 for v in obj["mean"]], dtype=float)
        ymin = np.array([np.nan if v is None else v / 1e5 for v in obj["min"]], dtype=float)
        ymax = np.array([np.nan if v is None else v / 1e5 for v in obj["max"]], dtype=float)
        mask = np.isfinite(y)
        ax.plot(t_min[mask], y[mask], label=label, color=COLORS[key], linestyle=ls, linewidth=lw)
        ax.fill_between(t_min[mask], ymin[mask], ymax[mask], color=COLORS[key], alpha=alpha, linewidth=0)

    plot_band("egplace", "EGPlace (accel., single-orient.)", ls=":", lw=1.8, alpha=0.12)
    plot_band("c2fplace", "C2FPlace (accel., single-orient.)", ls="--", lw=1.9, alpha=0.13)
    plot_band("ours_top1", "Ours (BO-Order, Top-1)", ls="-.", lw=1.8, alpha=0.10)
    plot_band("ours_top12", "Ours (BO-Order, Top-12)", ls="-", lw=2.3, alpha=0.15)

    ax.axvline(t_bo, color="#555555", linestyle=":", linewidth=1.0, alpha=0.75)
    y_lo, y_hi = ax.get_ylim()
    ax.text(t_bo - 0.25, y_lo + 0.04 * (y_hi - y_lo), f"BO→Long ({t_bo:.1f}m)",
            fontsize=8.2, color="#444444", va="bottom", ha="right")

    ax.set_title(f"{ds} (3-seed mean ± range)")
    ax.set_xlabel("Wall-Clock Time (minutes)")
    ax.set_ylabel("Best Legal MHPWL (×10⁵)")
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88)

fig.tight_layout()
tag = "_".join(ready)
png_path = OUT_DIR / f"fig_2d_wallclock_{tag}.png"
pdf_path = OUT_DIR / f"fig_2d_wallclock_{tag}.pdf"
fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print("SAVED", png_path)
print("SAVED", pdf_path)
