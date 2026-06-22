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

df = pd.read_excel("solar dataset 2.xlsx")

# ============================================
# FEATURES
# ============================================
# ============================================
# FEATURE ENGINEERING
# ============================================

# Convert weather codes into categories
df = pd.get_dummies(
    df,
    columns=["weather_status"],
    prefix="weather"
)

# Create effective irradiance feature
df["effective_irradiance"] = (
    df["cleanliness_score"]
    *
    df["irradiance_ghi_wm2"]
)
feature_columns = [

    "cleanliness_score",

    "irradiance_ghi_wm2",

    "temperature",

    "humidity",

    "cloud_coverage",

    "wind_speed",

    "effective_irradiance",

    # NEW FEATURES
    "shortwave_radiation_sum",

    "sunshine_duration_daily"
]

# Remove rows with missing target
df = df.dropna(subset=["power_generation_at_that_hour"])
# Automatically include weather one-hot columns
weather_cols = [
    col for col in df.columns
    if col.startswith("weather_")
]

feature_columns += weather_cols

X = df[feature_columns]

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
print("\nTRAINING FEATURES:")
print(X.columns.tolist())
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

sample_data = {

    "cleanliness_score": [1],
    "irradiance_ghi_wm2": [304],
    "temperature": [29.2],
    "humidity": [73.0],
    "cloud_coverage": [16],
    "wind_speed": [4.3],

    # engineered feature
    "effective_irradiance": [1*304],
"shortwave_radiation_sum": [22.5],

"sunshine_duration_daily": [32000],
    # weather one-hot columns
    "weather_0.0": [1],
    "weather_1.0": [0],
    "weather_2.0": [0],   # example: partly cloudy
    "weather_3.0": [0],
    "weather_53.0": [0]
}

sample = pd.DataFrame(sample_data)

predicted_power = model.predict(sample)


print("\n==============================")
print("PREDICTED FULL DAY POWER")
print("==============================")
print(predicted_power[0])