"""
training_cv_improved.py
=======================
ResNet50 solar panel cleanliness regression model.
Improvements over original:
  - 80/20 train/val split
  - Saves loss history to  loss_history.csv
  - Saves best model checkpoint (lowest val loss)
  - Prints RMSE and MAE alongside MSE each epoch
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CSV_PATH   = "final_dataset.csv"
MODEL_OUT  = "cleanliness_model.pth"
BEST_OUT   = "cleanliness_model_best.pth"
HISTORY_OUT = "loss_history.csv"
EPOCHS     = 15
BATCH_SIZE = 16
LR         = 1e-4
VAL_SPLIT  = 0.2
SEED       = 42

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["cleanliness", "image_path"]).reset_index(drop=True)

if df["cleanliness"].max() > 1:
    df["cleanliness"] = df["cleanliness"] / 100
df["cleanliness"] = df["cleanliness"].clip(0, 1)

print(f"Dataset size: {len(df)}")


class SolarDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row["cleanliness"], dtype=torch.float32)
        return image, label


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

full_dataset = SolarDataset(df, transform)

val_size   = int(len(full_dataset) * VAL_SPLIT)
train_size = len(full_dataset) - val_size
train_ds, val_ds = random_split(
    full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {train_size}  |  Val samples: {val_size}")

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Device: {device}")

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
history = []
best_val_loss = float("inf")

for epoch in range(1, EPOCHS + 1):

    # ── Train ──
    model.train()
    train_losses = []
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        preds  = model(images)
        loss   = criterion(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    # ── Validate ──
    model.eval()
    val_losses = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            preds  = model(images)
            val_losses.append(criterion(preds, labels).item())

    train_mse = np.mean(train_losses)
    val_mse   = np.mean(val_losses)
    train_rmse = np.sqrt(train_mse)
    val_rmse   = np.sqrt(val_mse)

    history.append({
        "epoch":      epoch,
        "train_loss": train_mse,
        "val_loss":   val_mse,
        "train_rmse": train_rmse,
        "val_rmse":   val_rmse,
    })

    print(f"Epoch {epoch:2d}/{EPOCHS} | "
          f"Train MSE: {train_mse:.5f}  RMSE: {train_rmse:.4f} | "
          f"Val MSE: {val_mse:.5f}  RMSE: {val_rmse:.4f}")

    # Save best checkpoint
    if val_mse < best_val_loss:
        best_val_loss = val_mse
        torch.save(model.state_dict(), BEST_OUT)
        print(f"  ✅ Best model saved (val MSE: {best_val_loss:.5f})")

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
torch.save(model.state_dict(), MODEL_OUT)
pd.DataFrame(history).to_csv(HISTORY_OUT, index=False)

print(f"\nFinal model  → {MODEL_OUT}")
print(f"Best model   → {BEST_OUT}")
print(f"Loss history → {HISTORY_OUT}")