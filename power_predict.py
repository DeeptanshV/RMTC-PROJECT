# ============================================
# SOLAR POWER GENERATION PREDICTION MODEL
# ============================================

# Install:
# pip install pandas scikit-learn xgboost joblib openpyxl

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
import joblib

# ============================================
# LOAD DATASET
# ============================================

# Dataset should contain:
#
# cleanliness
# irradiance
# temperature
# humidity
# hour_power
# full_day_power  <-- TARGET

df = pd.read_excel("solar_dataset (1).xlsx")

# ============================================
# FEATURES
# ============================================

X = df[
    [
        "cleanliness_score",
        "irradiance_ghi_wm2",
        "temperature",
        "humidity"
    ]
]

# ============================================
# TARGET
# ============================================

y = df["power_generation_at_that_hour"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# MODEL
# ============================================

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# ============================================
# TRAIN
# ============================================

model.fit(X_train, y_train)

# ============================================
# PREDICT
# ============================================

predictions = model.predict(X_test)

# ============================================
# EVALUATION
# ============================================

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")
print("MAE :", round(mae, 3))
print("R2  :", round(r2, 3))

# ============================================
# SAVE MODEL
# ============================================

joblib.dump(model, "power_prediction_model.pkl")

print("\nModel saved as:")
print("power_prediction_model.pkl")

# ============================================
# SAMPLE PREDICTION
# ============================================

sample = pd.DataFrame(
    [[
        0.91,   # cleanliness
        5.6,    # irradiance
        33,     # temperature
        71,     # humidity

    ]],
    columns=[
        "cleanliness_score",
        "irradiance_ghi_wm2",
        "temperature",
        "humidity"
    ]
)

predicted_power = model.predict(sample)

print("\n==============================")
print("PREDICTED FULL DAY POWER")
print("==============================")
print(predicted_power[0])