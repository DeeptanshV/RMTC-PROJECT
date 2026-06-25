"""
accuracy_improved.py
====================
Publication-quality evaluation script for the Solar Power Prediction Model.
Produces a 3-panel figure suitable for a research paper.

Usage:
    python accuracy_improved.py

Expects:
    predictions.csv  —  columns: actual_value, predicted_value
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv("predictions.csv")
actual    = df["actual_value"].values
predicted = df["predicted_value"].values
samples   = np.arange(1, len(actual) + 1)

# ─────────────────────────────────────────────
# 2.  METRICS
# ─────────────────────────────────────────────
mae  = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2   = r2_score(actual, predicted)
mape = np.mean(np.abs((actual - predicted) / actual)) * 100
residuals = actual - predicted

print("=" * 40)
print("  MODEL PERFORMANCE METRICS")
print("=" * 40)
print(f"  Samples : {len(actual)}")
print(f"  MAE     : {mae:.4f} W")
print(f"  RMSE    : {rmse:.4f} W")
print(f"  R²      : {r2:.6f}")
print(f"  MAPE    : {mape:.4f} %")
print("=" * 40)

# ─────────────────────────────────────────────
# 3.  FIGURE — 3-panel layout
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

# ── Panel A: Actual vs Predicted line ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])

ax1.plot(samples, actual,    color="#1a56db", linewidth=2,
         marker="o", markersize=7, label="Actual Power (W)", zorder=3)
ax1.plot(samples, predicted, color="#e3342f", linewidth=2,
         marker="s", markersize=7, linestyle="--",
         label="Predicted Power (W)", zorder=3)
ax1.fill_between(samples, actual, predicted, alpha=0.12, color="#e3342f")

ax1.set_xlabel("Sample Index", fontsize=12)
ax1.set_ylabel("Power Generation (W)", fontsize=12)
ax1.set_title("(a)  Actual vs. Predicted Solar Power Generation",
              fontsize=13, fontweight="bold", pad=10)
ax1.legend(fontsize=11, framealpha=0.9)
ax1.set_xticks(samples)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.set_facecolor("#f9fafb")

# Metric annotation box
metrics_text = (
    f"MAE  = {mae:.2f} W\n"
    f"RMSE = {rmse:.2f} W\n"
    f"R²   = {r2:.4f}\n"
    f"MAPE = {mape:.2f} %"
)
ax1.text(0.02, 0.97, metrics_text, transform=ax1.transAxes,
         fontsize=10, verticalalignment="top",
         bbox=dict(boxstyle="round,pad=0.5",
                   facecolor="white", edgecolor="#aaaaaa", alpha=0.9))

# ── Panel B: Scatter — Actual vs Predicted ─────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])

all_vals = np.concatenate([actual, predicted])
mn, mx   = all_vals.min() - 5, all_vals.max() + 5

ax2.scatter(actual, predicted, color="#1a56db",
            edgecolors="white", linewidth=0.8, s=80, zorder=3)
ax2.plot([mn, mx], [mn, mx], "k--", linewidth=1.2, label="Ideal (y = x)")

m, b   = np.polyfit(actual, predicted, 1)
x_fit  = np.linspace(mn, mx, 100)
ax2.plot(x_fit, m * x_fit + b, color="#e3342f",
         linewidth=1.5, label=f"Fit (slope = {m:.2f})")

ax2.set_xlim(mn, mx)
ax2.set_ylim(mn, mx)
ax2.set_xlabel("Actual Power (W)", fontsize=12)
ax2.set_ylabel("Predicted Power (W)", fontsize=12)
ax2.set_title("(b)  Predicted vs. Actual (Scatter)",
              fontsize=12, fontweight="bold", pad=8)
ax2.legend(fontsize=10)
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.set_facecolor("#f9fafb")

# ── Panel C: Residuals bar chart ────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])

bar_colors = ["#e3342f" if r < 0 else "#1a56db" for r in residuals]
ax3.bar(samples, residuals, color=bar_colors,
        edgecolor="white", linewidth=0.5, zorder=3)
ax3.axhline(0,    color="black",   linewidth=1.2)
ax3.axhline( mae, color="#1a56db", linewidth=1,
             linestyle=":", label=f"+MAE ({mae:.2f} W)")
ax3.axhline(-mae, color="#e3342f", linewidth=1,
             linestyle=":", label=f"−MAE ({mae:.2f} W)")

ax3.set_xlabel("Sample Index", fontsize=12)
ax3.set_ylabel("Residual  Actual − Predicted (W)", fontsize=12)
ax3.set_title("(c)  Residuals (Actual − Predicted)",
              fontsize=12, fontweight="bold", pad=8)
ax3.set_xticks(samples)
ax3.legend(fontsize=10)
ax3.grid(True, linestyle="--", alpha=0.5)
ax3.set_facecolor("#f9fafb")

# ─────────────────────────────────────────────
# 4.  SAVE
# ─────────────────────────────────────────────
fig.suptitle("Solar Power Prediction Model — Performance Analysis",
             fontsize=14, fontweight="bold", y=1.01)

OUTPUT = "solar_model_results.png"
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nFigure saved → {OUTPUT}")
plt.show()