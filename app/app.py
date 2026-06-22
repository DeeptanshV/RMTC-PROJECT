# ============================================================
# app.py
# COMPLETE SOLAR POWER PREDICTION PIPELINE
# ============================================================
#
# FLOW:
#
# VIDEO
#   ↓
# Cleanliness Detection (opencv_model_video.py)
#   ↓
# Weather Fetcher (weather_fetcher_exact_date.py)
#   ↓
# Power Prediction Model
#   ↓
# FINAL POWER OUTPUT
#
# ============================================================

import pandas as pd
import joblib

# ============================================
# IMPORT YOUR MODULES
# ============================================

from opencv_model_video import process_video
from weather_fetcher_exact_date import fetch_weather_data

# ============================================
# CONFIGURATION
# ============================================

VIDEO_PATH = "2nd april.MOV"

# Udupi Coordinates
LATITUDE = 13.350553091722269
LONGITUDE = 74.79277357591697

# Example:
# "2026-02-26"
TARGET_DATE = "2026-04-03"

# 5 PM
HOUR = 17

# ============================================
# LOAD TRAINED POWER MODEL
# ============================================

MODEL_PATH = "power_prediction_model.pkl"

model = joblib.load(MODEL_PATH)

# ============================================
# STEP 1:
# CLEANLINESS DETECTION
# ============================================

print("\n====================================")
print("STEP 1 - CLEANLINESS DETECTION")
print("====================================")

string_scores, overall_cleanliness = process_video(VIDEO_PATH)

print("\nFINAL STRING SCORES:")

for string_id, score in string_scores.items():
    print(f"String {string_id}: {score:.3f}")

print(f"\nOverall Cleanliness: {overall_cleanliness:.3f}")

# ============================================
# STEP 2:
# FETCH WEATHER DATA
# ============================================

print("\n====================================")
print("STEP 2 - FETCHING WEATHER DATA")
print("====================================")

weather_data = fetch_weather_data(
    lat=LATITUDE,
    lon=LONGITUDE,
    hour=HOUR,
    target_date=TARGET_DATE
)

if weather_data is None:
    raise Exception("Weather data could not be fetched.")

# Extract required values
irradiance = float(weather_data["shortwave_radiation_W_m2"] or 0)
temperature = float(weather_data["temperature_celsius"] or 0)
humidity = float(weather_data["humidity_percent"] or 0)
cloud_cover_percent = float(weather_data["cloud_cover_percent"] or 0)
wind_speed = float(weather_data["wind_speed_kmh"] or 0)
overall_cleanliness = float(overall_cleanliness)
effective_irradiance = float(irradiance*overall_cleanliness)
radiation_sum = float(
    weather_data["shortwave_radiation_sum"] or 0
)

sunshine_duration = float(
    weather_data["sunshine_duration_daily"] or 0
)

print("\nWEATHER VALUES:")
print(f"Irradiance : {irradiance}")
print(f"Temperature: {temperature}")
print(f"Humidity   : {humidity}")
print(f"Cloud Coverage: {cloud_cover_percent}")
print(f"Wind Speed : {wind_speed}")
print(f"Radiation Sum : {radiation_sum}")
print(f"Sunshine Duration : {sunshine_duration}")


# ============================================
# STEP 3:
# PREPARE INPUT FOR POWER MODEL
# ============================================

print("\n====================================")
print("STEP 3 - PREPARING INPUT")
print("====================================")

input_data = pd.DataFrame({

    "cleanliness_score": [overall_cleanliness],

    "irradiance_ghi_wm2": [irradiance],

    "temperature": [temperature],

    "humidity": [humidity],

    "cloud_coverage": [cloud_cover_percent],

    "wind_speed": [wind_speed],

    "effective_irradiance":
        [overall_cleanliness * irradiance],

"shortwave_radiation_sum": [radiation_sum],

"sunshine_duration_daily": [sunshine_duration],
    # Weather one-hot columns
    "weather_0.0": [0],
    "weather_1.0": [0],
    "weather_2.0": [0],
    "weather_3.0": [0],
    "weather_53.0": [0]

})

# FORCE NUMERIC TYPES
input_data = input_data.astype(float)

print("\nINPUT DATA TYPES:")
print(input_data.dtypes)

print("\nINPUT DATA:")
print(input_data)

print(input_data)
# Activate correct weather one-hot column
weather_code = float(weather_data["weather_code"])

weather_column = f"weather_{weather_code}"

if weather_column in input_data.columns:
    input_data.at[0, weather_column] = 1

print("\nACTIVE WEATHER COLUMN:")
print(weather_column)
# ============================================
# STEP 4:
# PREDICT POWER GENERATION
# ============================================

print("\n====================================")
print("STEP 4 - POWER PREDICTION")
print("====================================")

predicted_power = model.predict(input_data)

final_power = predicted_power[0]

print(f"\nPREDICTED POWER GENERATION: {final_power:.3f}")

# ============================================
# OPTIONAL:
# SAVE RESULTS
# ============================================

results = {
    "cleanliness_score": overall_cleanliness,
    "irradiance": irradiance,
    "temperature": temperature,
    "humidity": humidity,
    "cloud_coverage": cloud_cover_percent,
    "wind_speed": wind_speed,
    "predicted_power": float(final_power)
}

results_df = pd.DataFrame([results])

results_df.to_csv("final_prediction_results.csv", index=False)

print("\nResults saved to:")
print("final_prediction_results.csv")

print("\n====================================")
print("PIPELINE COMPLETED SUCCESSFULLY")
print("====================================")