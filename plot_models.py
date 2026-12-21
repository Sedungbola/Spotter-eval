"""Chart error and its variance by model from results/model_comparison.csv."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["Final model", "LightGBM", "XGBoost", "Random Forest"]
INK, MUTED, GRID = "#1F2A2E", "#5B686D", "#E3E8EA"

t = pd.read_csv("results/model_comparison.csv")
t = t[t.fold.str.startswith("future")]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5), dpi=180, sharey=True, width_ratios=[1.6, 1])
for i, name in enumerate(ORDER):
    e = t[t.model == name].mape_clean
    c = "#2a78d6" if name == "Final model" else "#8A979C"
    a.plot([e.min(), e.max()], [i, i], color=c, lw=2, alpha=0.45, zorder=1)
    a.scatter(e, [i] * len(e), s=60, color=c, edgecolor="white", linewidth=1.2, zorder=2)
    a.plot([e.mean()] * 2, [i - 0.24, i + 0.24], color=INK, lw=2, zorder=3)
    a.text(e.mean(), i - 0.3, f"{e.mean():.2f}%", ha="center", va="bottom", fontsize=9, color=INK)
    b.barh(i, e.var(), height=0.42, color=c)
    b.text(e.var() + 0.006, i, f"{e.var():.3f}", va="center", fontsize=9, color=INK)
a.set_yticks(range(len(ORDER)), ORDER, fontsize=10, color=INK)
a.set_ylim(len(ORDER) - 0.5, -0.7)
a.set_xlim(1, 3.6)
b.set_xlim(0, 0.32)
a.set_title("Error on five future test periods", loc="left", fontsize=10.5, color=INK, fontweight="bold")
b.set_title("Variance of that error", loc="left", fontsize=10.5, color=INK, fontweight="bold")
a.set_xlabel("Mean absolute % error (dot = one test period, line = average)", fontsize=8.5, color=MUTED)
b.set_xlabel("Variance across periods (percentage points squared)", fontsize=8.5, color=MUTED)
for ax in (a, b):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", labelsize=8.5, labelcolor=MUTED)
a.tick_params(axis="y", labelcolor=INK)
fig.tight_layout(w_pad=2)
fig.savefig("results/model_comparison.png")
