"""Builds the forecasting-section figures for the paper (PDF for LaTeX, PNG for slides)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = Path(__file__).resolve().parent.parent / "forecast" / "results"
OUT = Path(__file__).resolve().parent
ZONES = {"IN-EA": "East", "IN-NE": "North-East", "IN-NO": "North", "IN-SO": "South", "IN-WE": "West"}
COL = {"IN-EA": "#0072B2", "IN-NE": "#009E73", "IN-NO": "#D55E00", "IN-SO": "#CC79A7", "IN-WE": "#E69F00"}
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---- pipeline diagram ------------------------------------------------------
def box(ax, x, y, w, h, text, fc, ec="#333", fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(ax, p, q, text=None, dashed=False, ty=0.12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1,
                                 color="#333", linestyle="--" if dashed else "-"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + ty, text, ha="center", fontsize=7, color="#444")

fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.set_xlim(0, 12.4); ax.set_ylim(0, 6.6); ax.axis("off")
F, S, T = "#DCEBF7", "#FBE5CF", "#EEEEEE"
ax.add_patch(FancyBboxPatch((0.1, 3.55), 12.2, 2.95, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="none", ec="#0072B2", lw=1, ls="--"))
ax.text(0.3, 6.22, "Forecaster", color="#0072B2", fontsize=8, weight="bold", va="center")
ax.add_patch(FancyBboxPatch((0.1, 0.1), 12.2, 2.95, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="none", ec="#D55E00", lw=1, ls="--"))
ax.text(0.3, 2.77, "Scheduler / simulator", color="#D55E00", fontsize=8, weight="bold", va="center")
W, H, FS = 2.6, 1.5, 6.6
xs = [0.3, 3.4, 6.5, 9.6]
box(ax, xs[0], 4.0, W, H, "Electricity Maps\nhourly carbon intensity\n5 zones, 2021-2025", T, fs=FS)
box(ax, xs[1], 4.0, W, H, "Feature builder\n(issue hour t, horizon h)\nwith leakage check", F, fs=FS)
box(ax, xs[2], 4.0, W, H, "7-day same-hour mean\n+ LightGBM\ncorrection", F, fs=FS)
box(ax, xs[3], 4.0, W, H, "24-hour forecast\nissued every hour\nfor each zone", F, fs=FS)
for i in range(3):
    arrow(ax, (xs[i] + W, 4.75), (xs[i + 1], 4.75))
box(ax, xs[0], 0.5, W, H, "Policies:\nRun-Now, Threshold,\nForecast-Greedy, oracle", S, fs=FS)
box(ax, xs[1], 0.5, W, H, "Event-driven simulator\ndeadline k, GPU capacity,\nresume overhead", S, fs=FS)
box(ax, xs[2], 0.5, W, H, "Emissions scored\nwith actual carbon\nintensity", S, fs=FS)
box(ax, xs[3], 0.5, W, H, "Carbon saved vs\nRun-Now and gap\nto oracle", S, fs=FS)
for i in range(3):
    arrow(ax, (xs[i] + W, 1.25), (xs[i + 1], 1.25))
arrow(ax, (xs[3] + W / 2, 4.0), (xs[1] + W / 2 + 0.4, 2.0))
ax.text(8.9, 3.3, "forecast used 1 h after issue", ha="center", fontsize=6.3, color="#444",
        bbox=dict(fc="white", ec="none", pad=1))
arrow(ax, (xs[0] + W / 2, 4.0), (xs[2] + W / 2, 2.0), dashed=True)
ax.text(4.6, 3.15, "actual CI (scoring only)", ha="center", fontsize=6.3, color="#444",
        bbox=dict(fc="white", ec="none", pad=1))
save(fig, "fig_pipeline")

# ---- daily profile ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for z, name in ZONES.items():
    d = pd.read_csv(R / z / "grid_truth.csv", parse_dates=["time"])
    d["h"] = d["time"].dt.tz_convert("Asia/Kolkata").dt.hour
    p = d.groupby("h")["actual_ci"].mean()
    ax.plot(p.index, p - p.mean(), color=COL[z], label=name, lw=1.4)
ax.set_xlabel("Hour of day (IST)"); ax.set_ylabel("CI minus daily mean (g/kWh)")
ax.set_xticks(range(0, 24, 4)); ax.legend(fontsize=6.5, frameon=False, ncol=2)
save(fig, "fig_diurnal")

# ---- MAE by horizon --------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.0), sharex=True)
fig.subplots_adjust(wspace=0.5)
for ax, (z, name) in zip(axes, ZONES.items()):
    m = pd.read_csv(R / z / "mae_by_horizon.csv")
    for c, st, lab in [("naive_24h", "--", "naive-24h"), ("mean_7d_same_hour", ":", "7-day mean"),
                       ("lightgbm", "-", "LightGBM")]:
        ax.plot(m["horizon"], m[c], st, lw=1.4, color="#D55E00" if c == "lightgbm" else "#555", label=lab)
    ax.set_title(name, fontsize=8); ax.set_xticks([1, 8, 16, 24])
axes[0].set_ylabel("MAE (g/kWh)"); axes[2].set_xlabel("Forecast horizon (h)")
axes[0].legend(fontsize=6, frameon=False, loc="lower right")
save(fig, "fig_mae_horizon")
print("ok")
