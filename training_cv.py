import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("final_dataset.csv")

df = df.dropna(subset=['cleanliness', 'image_path']).reset_index(drop=True)

if df['cleanliness'].max() > 1:
    df['cleanliness'] = df['cleanliness'] / 100

df['cleanliness'] = df['cleanliness'].clip(0, 1)
print("Dataset size after cleaning:", len(df))
# Normalize labels if needed
if df['cleanliness'].max() > 1:
    df['cleanliness'] = df['cleanliness'] / 100

# Clamp just in case
df['cleanliness'] = df['cleanliness'].clip(0, 1)

# ======================
# DATASET
# ======================
class SolarDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label = row['cleanliness']

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

# ======================
# TRANSFORMS
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# DATALOADER
# ======================
dataset = SolarDataset(df, transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# ======================
# MODEL
# ======================
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# 🔥 DO NOT FREEZE (important)
# train full model

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()   # 🔥 critical
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ======================
# LOSS & OPTIMIZER
# ======================
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),   # 🔥 full model
    lr=1e-4               # 🔥 safer LR
)

# ======================
# TRAINING
# ======================
EPOCHS = 15

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        preds = model(images)

        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        print("Pred:", preds[:3].detach().cpu().numpy())
        print("GT  :", labels[:3].cpu().numpy())
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ======================
# SAVE MODEL
# ======================
torch.save(model.state_dict(), "cleanliness_model.pth")
print("Model saved ✅")