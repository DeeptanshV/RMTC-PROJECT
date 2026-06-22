# Solar Power Prediction Pipeline (Udupi, Karnataka)

## Overview

This repository contains an end-to-end pipeline for predicting solar power generation at a solar facility in Udupi, Karnataka (coordinates: ~13.35°N, 74.79°E). The system integrates real-time cleanliness detection from drone video footage, weather data fetching from Open-Meteo API, and an XGBoost regression model to predict power output.

## Repository Structure

```
api/
├── main.py                         # Simple weather fetcher for Udupi (Open-Meteo API, 5 PM IST)
├── test.py                         # Quick pandas test to check cleanliness column stats
├── training_cv.py                  # Trains a ResNet-50 model to predict panel cleanliness from images
├── numpy.py                        # Single-line import (likely scratch)
├── final_dataset.csv               # 751 records: image_path, date, hour, source, group, generation, cleanliness
├── app/
│   ├── app.py                      # Main orchestration pipeline: video → cleanliness → weather → power
│   ├── opencv_model_video.py       # Processes drone video, splits into 5 panel strings, predicts cleanliness per frame
│   ├── cleanliness_model.pth       # Trained ResNet-50 weights for cleanliness detection
│   ├── power_predict.py            # Trains XGBoost model on solar dataset (with feature engineering)
│   ├── power_predict - Copy.py     # Earlier version of power_predict.py (fewer features)
│   ├── power_prediction_model.pkl  # Trained XGBoost model (saved via joblib)
│   ├── predict model.py            # Standalone script to load cleanliness model and predict on single image
│   ├── chemical_engineering_weather_fetcher.py  # Enhanced weather fetcher with solar irradiance, wind direction, WMO codes
│   ├── weather_fetcher_exact_date.py            # Weather + solar fetcher using Open-Meteo archive API (hourly + daily)
│   ├── accuracy.py                 # Evaluates model predictions vs actual values (MAE, RMSE, R² + plot)
│   ├── final_prediction_results.csv # Output CSV with latest prediction results
│   ├── solar dataset 2.xlsx        # Training data for power prediction model
│   ├── solar_dataset (1).xlsx       # Alternate/copy of solar dataset
│   ├── AMD - *.pdf                 # AMD legal/consent documents
│   └── New folder/                 # Empty directory
├── left/
│   └── 2026-04-02/                 # Left-side panel images (l1.png - l7.png)
├── right/
│   └── 2026-04-02/                 # Right-side panel images (r1.png - r8.png)
├── .venv/                          # Python virtual environment (PyTorch, torchvision, XGBoost, OpenCV, etc.)
└── .idea/                          # PyCharm/IDE config
```

## Pipeline Flow

```
Drone Video (2nd april.MOV)
        │
        ▼
Step 1: Cleanliness Detection (opencv_model_video.py)
        │  - Uses ResNet-50 trained on panel images
        │  - Splits video frame into 5 string regions
        │  - Predicts cleanliness score (0-1) per string
        │  - Outputs: string_scores, overall_cleanliness
        │
        ▼
Step 2: Weather Data (weather_fetcher_exact_date.py)
        │  - Open-Meteo Archive API (https://archive-api.open-meteo.com/v1/archive)
        │  - Fetches hourly: temp, humidity, wind, cloud cover, pressure
        │  - Fetches solar: shortwave_radiation, direct_radiation, DNI, diffuse_radiation
        │  - Fetches daily: shortwave_radiation_sum, sunshine_duration
        │  - Location: Udupi, Karnataka (13.35°N, 74.79°E), 5 PM IST
        │
        ▼
Step 3: Feature Engineering
        │  effective_irradiance = irradiance × cleanliness_score
        │  weather one-hot encoding (weather_0.0, 1.0, 2.0, 3.0, 53.0)
        │
        ▼
Step 4: Power Prediction (XGBoost: power_prediction_model.pkl)
        │  - 9 numeric features + 5 weather one-hot columns
        │  - Output: predicted power generation (kW)
        │
        ▼
final_prediction_results.csv
```

## Detailed File Descriptions

### 1. Cleanliness Detection (Computer Vision)

**`app/opencv_model_video.py`**
- Loads a fine-tuned ResNet-50 model (`cleanliness_model.pth`)
- Reads drone video, resizes to 960×540
- Every 10th frame, splits horizontally into 5 panel strings
- Predicts a cleanliness score (0-1) per string per frame
- Averages scores across frames for final per-string and overall cleanliness

**`training_cv.py`**
- Trains ResNet-50 from PyTorch's `models.resnet50(weights=DEFAULT)`
- Custom head: Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→1) → Sigmoid
- Loss: MSELoss, Optimizer: Adam (lr=1e-4), Epochs: 15
- Input: 224×224 RGB images normalized with ImageNet stats
- Output: cleanliness score in [0, 1]
- Saves model to `cleanliness_model.pth`

**`app/predict model.py`**
- Standalone inference script: loads `cleanliness_model.pth`, runs prediction on a single image

### 2. Weather Data Fetching

**`app/weather_fetcher_exact_date.py`** (used in pipeline)
- Uses Open-Meteo Archive API for historical/current weather
- Hourly: temperature_2m, humidity, apparent_temperature, precipitation, rain, weather_code, wind_speed_10m, wind_direction_10m, wind_gusts_10m, cloud_cover, surface_pressure, shortwave_radiation, direct_radiation, diffuse_radiation, direct_normal_irradiance, terrestrial_radiation
- Daily: shortwave_radiation_sum, sunshine_duration
- Returns structured dict with all parameters

**`app/chemical_engineering_weather_fetcher.py`**
- Enhanced version with: wind direction as compass bearing, WMO weather code descriptions, solar interpretation notes
- GUI-friendly display with emoji indicators
- Uses standard forecast API (7-day range)

**`main.py`**
- Simple version for quick testing: fetches temperature, humidity, precipitation, wind speed, cloud cover at 5 PM for Udupi
- Saves JSON to `~/Documents/WeatherData/`

### 3. Power Prediction Model

**`app/power_predict.py`**
- Reads `solar dataset 2.xlsx` (features: cleanliness_score, irradiance_ghi_wm2, temperature, humidity, cloud_coverage, wind_speed + engineered features)
- Feature engineering: `effective_irradiance = cleanliness_score × irradiance_ghi_wm2`, weather one-hot encoding from `weather_status` column, includes shortwave_radiation_sum and sunshine_duration_daily
- Target: `power_generation_at_that_hour`
- Model: XGBoost `XGBRegressor` (n_estimators=300, lr=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8)
- Train/test split: 80/20, random_state=42
- Evaluation: MAE, R² score
- Saves model via `joblib.dump` to `power_prediction_model.pkl`

### 4. Pipeline Orchestration

**`app/app.py`**
- Main entry point that chains all three steps:
  1. `process_video("2nd april.MOV")` → cleanliness scores
  2. `fetch_weather_data(lat, lon, hour, date)` → weather + solar data
  3. Constructs feature DataFrame with all 14 features
  4. `model.predict(input_data)` → final power prediction
- Saves results to `final_prediction_results.csv`

### 5. Evaluation

**`app/accuracy.py`**
- Reads `predictions.csv` (columns: actual_value, predicted_value)
- Computes MAE, RMSE, R²
- Plots actual vs predicted line chart with matplotlib

## Dataset: `final_dataset.csv`

- **751 rows** of labeled panel data
- Columns: `image_path`, `date`, `hour`, `source`, `group` (string_1 to string_5), `generation` (power in kW), `cleanliness` (score 0-1)
- Images stored at `D:/dataset/string_X/YYYY-MM-DD_HH.jpg` or `.png`
- Date range: February to March 2026
- Source: "ab4" (solar array identifier)

## Dependencies

- Python 3.14
- PyTorch, torchvision
- OpenCV (cv2)
- XGBoost
- scikit-learn
- pandas, numpy
- Pillow (PIL)
- joblib
- requests
- matplotlib
- openpyxl (for Excel reading)

## Usage

### Full Pipeline
```bash
python app/app.py
```

### Train Cleanliness Model
```bash
python training_cv.py
```

### Train Power Prediction Model
```bash
python app/power_predict.py
```

### Fetch Weather Only
```bash
python app/weather_fetcher_exact_date.py
```

### Evaluate Predictions
```bash
python app/accuracy.py
```

## Location Details

- **City**: Udupi, Karnataka, India
- **Coordinates**: 13.3506°N, 74.7928°E
- **Timezone**: Asia/Kolkata (IST, UTC+5:30)
- **Target Hour**: 17:00 (5 PM IST)
- **Solar Array**: AB4 with 5 strings

## Notes

- Historical weather data is available for the past ~92 days from Open-Meteo
- Future forecasts are available for up to 16 days
- Cleanliness model uses ImageNet-pretrained ResNet-50 fine-tuned on solar panel images
- The `power_predict - Copy.py` is an earlier version without the daily solar features (shortwave_radiation_sum, sunshine_duration_daily)
