"""
plot_training_curves.py
=======================
Reads  loss_history.csv  (produced by training_cv_improved.py)
and saves a publication-quality 2-panel figure.

Usage:
    python plot_training_curves.py

Output:
    cv_training_curves.png  (300 DPI)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# LOAD HISTORY
# ─────────────────────────────────────────────
df     = pd.read_csv("loss_history.csv")
epochs = df["epoch"].values
train_loss = df["train_loss"].values
val_loss   = df["val_loss"].values

best_epoch = int(df.loc[df["val_loss"].idxmin(), "epoch"])
best_val   = df["val_loss"].min()

print("=" * 45)
print("  CV MODEL — TRAINING SUMMARY")
print("=" * 45)
print(f"  Epochs trained    : {len(df)}")
print(f"  Final Train MSE   : {train_loss[-1]:.5f}")
print(f"  Final Val   MSE   : {val_loss[-1]:.5f}")
print(f"  Best  Val   MSE   : {best_val:.5f}  (epoch {best_epoch})")
print(f"  Best  Val   RMSE  : {np.sqrt(best_val):.5f}")
print("=" * 45)

# ─────────────────────────────────────────────
# FIGURE — 2 panels
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(14, 5))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(1, 1, figure=fig, wspace=0.35)

# ── Panel A: Linear scale ──────────────────────────────────
ax1 = fig.add_subplot(gs[0])

ax1.plot(epochs, train_loss,
         color="#1a56db", linewidth=2.2, marker="o", markersize=6,
         label="Training Loss (MSE)")
ax1.plot(epochs, val_loss,
         color="#e3342f", linewidth=2.2, marker="s", markersize=6,
         linestyle="--", label="Validation Loss (MSE)")
ax1.axvline(best_epoch, color="#6b7280", linewidth=1.2,
            linestyle=":", label=f"Best val epoch ({best_epoch})")
ax1.fill_between(epochs, train_loss, val_loss,
                 alpha=0.08, color="#e3342f")

info = (f"Final Train MSE : {train_loss[-1]:.4f}\n"
        f"Final Val   MSE : {val_loss[-1]:.4f}\n"
        f"Best  Val   MSE : {best_val:.4f}  (ep. {best_epoch})")
ax1.text(0.97, 0.97, info, transform=ax1.transAxes,
         fontsize=9, va="top", ha="right",
         bbox=dict(boxstyle="round,pad=0.5",
                   facecolor="white", edgecolor="#aaaaaa", alpha=0.9))

ax1.set_xlabel("Epoch", fontsize=13)
ax1.set_ylabel("MSE Loss", fontsize=13)
ax1.set_title("(a)  Training vs. Validation Loss",
              fontsize=13, fontweight="bold", pad=10)
ax1.set_xticks(epochs)
ax1.legend(fontsize=10, framealpha=0.9)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.set_facecolor("#f9fafb")

# ── Panel B: Log scale ─────────────────────────────────────
# ax2 = fig.add_subplot(gs[1])
#
# ax2.semilogy(epochs, train_loss,
#              color="#1a56db", linewidth=2.2, marker="o", markersize=6,
#              label="Training Loss")
# ax2.semilogy(epochs, val_loss,
#              color="#e3342f", linewidth=2.2, marker="s", markersize=6,
#              linestyle="--", label="Validation Loss")
# ax2.axvline(best_epoch, color="#6b7280", linewidth=1.2, linestyle=":")
#
# ax2.set_xlabel("Epoch", fontsize=13)
# ax2.set_ylabel("MSE Loss  (log scale)", fontsize=13)
# ax2.set_title("(b)  Loss Convergence (Log Scale)",
#               fontsize=13, fontweight="bold", pad=10)
# ax2.set_xticks(epochs)
# ax2.legend(fontsize=10, framealpha=0.9)
# ax2.grid(True, linestyle="--", alpha=0.5, which="both")
# ax2.set_facecolor("#f9fafb")
#
# fig.suptitle("ResNet50 Solar Panel Cleanliness Model — Training Curves",
#              fontsize=14, fontweight="bold", y=1.02)

OUTPUT = "cv_training_curves.png"
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nFigure saved → {OUTPUT}")
plt.show()