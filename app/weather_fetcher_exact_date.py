import requests
from datetime import datetime
import json
import os


def fetch_weather_data(lat, lon, hour=17, target_date=None):

    """
    Fetch weather + solar data from Open-Meteo
    """

    if target_date is None:
        target_date = datetime.now().strftime('%Y-%m-%d')

    # Historical archive API
    base_url = "https://archive-api.open-meteo.com/v1/archive"

    # ============================================================
    # API PARAMETERS
    # ============================================================

    params = {

        'latitude': lat,
        'longitude': lon,

        # --------------------------------
        # HOURLY DATA
        # --------------------------------
        'hourly': [

            # Temperature
            'temperature_2m',
            'relative_humidity_2m',
            'apparent_temperature',

            # Rain
            'precipitation',
            'rain',

            # Weather condition
            'weather_code',

            # Wind
            'wind_speed_10m',
            'wind_direction_10m',
            'wind_gusts_10m',

            # Clouds
            'cloud_cover',

            # Pressure
            'surface_pressure',

            # Solar radiation
            'shortwave_radiation',
            'direct_radiation',
            'diffuse_radiation',
            'direct_normal_irradiance',
            'terrestrial_radiation'
        ],

        # --------------------------------
        # DAILY DATA
        # --------------------------------
        'daily': [
            'shortwave_radiation_sum',
            'sunshine_duration'
        ],

        'start_date': target_date,
        'end_date': target_date,
        'timezone': 'Asia/Kolkata'
    }

    try:

        print(f"\nConnecting to Open-Meteo...")
        print(f"Target date: {target_date}")

        response = requests.get(
            base_url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        # ============================================================
        # EXTRACT DATA
        # ============================================================

        hourly_data = data['hourly']
        daily_data = data['daily']

        times = hourly_data['time']

        # Find required hour index
        target_hour_index = None

        for i, time_str in enumerate(times):

            dt = datetime.fromisoformat(time_str)

            if dt.hour == hour:
                target_hour_index = i
                break

        if target_hour_index is None:
            print(f"Could not find hour {hour}")
            return None

        # ============================================================
        # WEATHER CODE MAPPING
        # ============================================================

        weather_codes = {

            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",

            45: "Foggy",
            48: "Depositing rime fog",

            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",

            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",

            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",

            77: "Snow grains",

            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",

            85: "Slight snow showers",
            86: "Heavy snow showers",

            95: "Thunderstorm",
            96: "Thunderstorm with slight hail",
            99: "Thunderstorm with heavy hail"
        }

        weather_code = hourly_data['weather_code'][target_hour_index]

        weather_description = weather_codes.get(
            weather_code,
            "Unknown"
        )

        # ============================================================
        # FINAL WEATHER DATA
        # ============================================================

        weather_data = {

            # Timestamp
            'timestamp':
                times[target_hour_index],

            # Coordinates
            'location': {
                'latitude': lat,
                'longitude': lon
            },

            # Temperature
            'temperature_celsius':
                hourly_data['temperature_2m'][target_hour_index],

            'feels_like_celsius':
                hourly_data['apparent_temperature'][target_hour_index],

            # Humidity / rain
            'humidity_percent':
                hourly_data['relative_humidity_2m'][target_hour_index],

            'precipitation_mm':
                hourly_data['precipitation'][target_hour_index],

            'rain_mm':
                hourly_data['rain'][target_hour_index],

            # Wind
            'wind_speed_kmh':
                hourly_data['wind_speed_10m'][target_hour_index],

            # Clouds
            'cloud_cover_percent':
                hourly_data['cloud_cover'][target_hour_index],

            # Pressure
            'surface_pressure_hPa':
                hourly_data['surface_pressure'][target_hour_index],

            # ------------------------------------------------
            # HOURLY SOLAR FEATURES
            # ------------------------------------------------

            'shortwave_radiation_W_m2':
                hourly_data['shortwave_radiation'][target_hour_index],

            'direct_radiation_W_m2':
                hourly_data['direct_radiation'][target_hour_index],

            'diffuse_radiation_W_m2':
                hourly_data['diffuse_radiation'][target_hour_index],

            'direct_normal_irradiance_W_m2':
                hourly_data['direct_normal_irradiance'][target_hour_index],

            'terrestrial_radiation_W_m2':
                hourly_data['terrestrial_radiation'][target_hour_index],

            # ------------------------------------------------
            # DAILY SOLAR FEATURES
            # ------------------------------------------------

            'shortwave_radiation_sum':
                daily_data['shortwave_radiation_sum'][0],

            'sunshine_duration_daily':
                daily_data['sunshine_duration'][0],

            # Weather code
            'weather_code':
                weather_code,

            'weather_description':
                weather_description,

            # Fetch time
            'fetched_at':
                datetime.now().isoformat()
        }

        return weather_data

    except requests.exceptions.RequestException as e:

        print(f"Error fetching weather data: {e}")
        return None


# ============================================================
# DISPLAY FUNCTION
# ============================================================

def display_weather_data(weather_data):

    if weather_data is None:
        print("No weather data available")
        return

    print("\n" + "=" * 70)
    print("WEATHER + SOLAR DATA")
    print("=" * 70)

    print(f"\nTimestamp:")
    print(weather_data['timestamp'])

    print(f"\nWeather:")
    print(weather_data['weather_description'])

    print(f"\nTemperature:")
    print(f"{weather_data['temperature_celsius']} °C")

    print(f"\nHumidity:")
    print(f"{weather_data['humidity_percent']} %")

    print(f"\nCloud Cover:")
    print(f"{weather_data['cloud_cover_percent']} %")

    print(f"\nWind Speed:")
    print(f"{weather_data['wind_speed_kmh']} km/h")

    print("\n================================")
    print("SOLAR FEATURES")
    print("================================")

    print(f"\n5 PM GHI:")
    print(f"{weather_data['shortwave_radiation_W_m2']} W/m²")

    print(f"\nDaily Radiation Sum:")
    print(f"{weather_data['shortwave_radiation_sum']} MJ/m²")

    print(f"\nSunshine Duration:")
    print(f"{weather_data['sunshine_duration_daily']} seconds")

    print(f"\nDirect Radiation:")
    print(f"{weather_data['direct_radiation_W_m2']} W/m²")

    print(f"\nDiffuse Radiation:")
    print(f"{weather_data['diffuse_radiation_W_m2']} W/m²")

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    latitude = 13.3524
    longitude = 74.7868

    target_date = '2026-02-02'

    hour = 17

    weather_data = fetch_weather_data(
        latitude,
        longitude,
        hour,
        target_date
    )

    if weather_data:

        display_weather_data(weather_data)

        print("\nSUCCESS")

    else:

        print("\nFAILED")


if __name__ == "__main__":

    main()