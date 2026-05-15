import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np

# ======================
# LOAD TRAINED MODEL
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
model.eval()

# ======================
# IMAGE TRANSFORMS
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
# PREDICT CLEANLINESS
# ======================
def predict_crop(crop):
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        pred = model(image)

    return pred.item()

# ======================
# PROCESS VIDEO
# ======================
def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    string_scores = {
        1: [],
        2: [],
        3: [],
        4: [],
        5: []
    }

    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # ======================
        # SPEED OPTIMIZATION
        # ======================
        frame = cv2.resize(frame, (960, 540))

        frame_count += 1

        # Skip frames for speed
        if frame_count % 10 != 0:
            continue

        h, w, _ = frame.shape

        # ======================
        # SPLIT INTO 5 STRINGS
        # ======================
        step = w // 5

        for i in range(5):

            x1 = i * step
            x2 = (i + 1) * step

            crop = frame[:, x1:x2]

            score = predict_crop(crop)

            string_scores[i + 1].append(score)

            # ======================
            # DRAW VISUALIZATION
            # ======================
            cv2.rectangle(
                frame,
                (x1, 0),
                (x2, h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"S{i+1}: {score:.2f}",
                (x1 + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # ======================
        # DISPLAY
        # ======================
        cv2.imshow("AB4 Cleanliness Detection", frame)

        # ESC key to quit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # ======================
    # CLEANUP
    # ======================
    cap.release()
    cv2.destroyAllWindows()

    # ======================
    # FINAL AVERAGES
    # ======================
    final_scores = {}

    for k in string_scores:

        if len(string_scores[k]) > 0:
            final_scores[k] = np.mean(string_scores[k])
        else:
            final_scores[k] = 0

    overall_cleanliness = np.mean(list(final_scores.values()))

    return final_scores, overall_cleanliness

# ======================
# MAIN
# ======================
if __name__ == "__main__":

    video_path = "DJI_0036.MOV"

    string_scores, overall = process_video(video_path)

    print("\n========== FINAL RESULTS ==========\n")

    for string_id, score in string_scores.items():
        print(f"String {string_id}: {score:.3f}")

    print(f"\nOverall AB4 Cleanliness: {overall:.3f}")