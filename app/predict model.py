import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ======================
# MODEL LOAD
# ======================
MODEL_PATH = "cleanliness_model.pth"

model = models.resnet50(weights=None)

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()   # 🔥 IMPORTANT

# ======================
# TRANSFORM (same as training)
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
# PREDICT FUNCTION
# ======================
def predict(image_path):
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)

    with torch.no_grad():   # 🔥 IMPORTANT
        output = model(image)

    return output.item()


# ======================
# TEST
# ======================
if __name__ == "__main__":
    path = "D:/dataset/string_1/2026-03-13_17.png"
    print("Prediction:", predict(path))