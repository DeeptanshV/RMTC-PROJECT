#13.350553091722269, 74.79277357591697


import requests
from datetime import datetime, timedelta
import json
import os
import sys


def fetch_weather_data(lat, lon, hour=17, target_date=None):
    """
    Fetch comprehensive weather data for specified coordinates at a specific hour.

    Parameters:
    - lat: Latitude
    - lon: Longitude
    - hour: Hour of the day (0-23), default is 17 (5 PM)
    - target_date: Specific date in 'YYYY-MM-DD' format (e.g., '2026-01-25')
                   If None, uses today's date

    Returns:
    - Dictionary with weather data
    """

    # If no date specified, use today
    if target_date is None:
        target_date = datetime.now().strftime('%Y-%m-%d')

    # Using Open-Meteo API (free, no API key required)
    base_url = "https://api.open-meteo.com/v1/forecast"

    params = {
        'latitude': lat,
        'longitude': lon,
        'hourly': [
            # Basic parameters
            'temperature_2m',
            'relative_humidity_2m',
            'apparent_temperature',  # Feels like temperature
            'precipitation',
            'rain',
            'weather_code',  # WMO weather code

            # Wind parameters
            'wind_speed_10m',
            'wind_direction_10m',
            'wind_gusts_10m',

            # Cloud coverage
            'cloud_cover',

            # Pressure
            'surface_pressure',

            # Solar radiation / Irradiance
            'shortwave_radiation',  # Solar irradiance (W/m²)
            'direct_radiation',  # Direct solar radiation (W/m²)
            'diffuse_radiation',  # Diffuse solar radiation (W/m²)
            'direct_normal_irradiance',  # DNI (W/m²)

            # Additional solar parameters
            'terrestrial_radiation',  # Longwave radiation
            'sunshine_duration'  # Sunshine duration
        ],
        'start_date': target_date,
        'end_date': target_date,
        'timezone': 'Asia/Kolkata'
    }

    try:
        print(f"Connecting to weather API for date: {target_date}...")
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Extract data for the specified hour
        hourly_data = data['hourly']
        times = hourly_data['time']

        # Find the index for the specified hour on the target date
        target_hour_index = None
        for i, time_str in enumerate(times):
            dt = datetime.fromisoformat(time_str)
            if dt.hour == hour:
                target_hour_index = i
                break

        if target_hour_index is None:
            print(f"Could not find data for hour {hour} on {target_date}")
            return None

        # Weather code descriptions (WMO codes)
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
        weather_description = weather_codes.get(weather_code, "Unknown")

        # Wind direction conversion
        wind_dir = hourly_data['wind_direction_10m'][target_hour_index]
        directions = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                      'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
        wind_direction = directions[int((wind_dir + 11.25) / 22.5) % 16]

        weather_data = {
            'timestamp': times[target_hour_index],
            'location': {
                'latitude': lat,
                'longitude': lon
            },

            # Temperature data
            'temperature_celsius': hourly_data['temperature_2m'][target_hour_index],
            'feels_like_celsius': hourly_data['apparent_temperature'][target_hour_index],

            # Humidity and precipitation
            'humidity_percent': hourly_data['relative_humidity_2m'][target_hour_index],
            'precipitation_mm': hourly_data['precipitation'][target_hour_index],
            'rain_mm': hourly_data['rain'][target_hour_index],

            # Wind data
            'wind_speed_kmh': hourly_data['wind_speed_10m'][target_hour_index],
            'wind_direction_degrees': wind_dir,
            'wind_direction': wind_direction,
            'wind_gusts_kmh': hourly_data['wind_gusts_10m'][target_hour_index],

            # Cloud coverage
            'cloud_cover_percent': hourly_data['cloud_cover'][target_hour_index],

            # Pressure
            'surface_pressure_hPa': hourly_data['surface_pressure'][target_hour_index],

            # Solar Irradiance Data (W/m²)
            'shortwave_radiation_W_m2': hourly_data['shortwave_radiation'][target_hour_index],
            'direct_radiation_W_m2': hourly_data['direct_radiation'][target_hour_index],
            'diffuse_radiation_W_m2': hourly_data['diffuse_radiation'][target_hour_index],
            'direct_normal_irradiance_W_m2': hourly_data['direct_normal_irradiance'][target_hour_index],
            'terrestrial_radiation_W_m2': hourly_data['terrestrial_radiation'][target_hour_index],
            'sunshine_duration_seconds': hourly_data['sunshine_duration'][target_hour_index],

            # Weather condition
            'weather_code': weather_code,
            'weather_description': weather_description,

            'fetched_at': datetime.now().isoformat()
        }

        return weather_data

    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
        return None


def display_weather_data(weather_data):
    """Display weather data in a formatted way."""
    if weather_data is None:
        print("No weather data available")
        return

    print("\n" + "=" * 70)
    print(f"  WEATHER DATA WITH SOLAR IRRADIANCE - {weather_data['timestamp']}")
    print("=" * 70)

    print(f"\n  📍 LOCATION")
    print(f"     Coordinates: {weather_data['location']['latitude']}°N, {weather_data['location']['longitude']}°E")

    print(f"\n  🌤️  WEATHER CONDITION")
    print(f"     Status: {weather_data['weather_description']}")
    print(f"     Code: {weather_data['weather_code']}")

    print(f"\n  🌡️  TEMPERATURE")
    print(f"     Temperature:       {weather_data['temperature_celsius']}°C")
    #print(f"     Feels Like:        {weather_data['feels_like_celsius']}°C")

    print(f"\n  💧 HUMIDITY & PRECIPITATION")
    print(f"     Humidity:          {weather_data['humidity_percent']}%")
    print(f"     Precipitation:     {weather_data['precipitation_mm']} mm")
    print(f"     Rain:              {weather_data['rain_mm']} mm")

    print(f"\n  💨 WIND")
    wind_speed=weather_data['wind_speed_kmh']/3.6
    print(wind_speed)
    print(f"     Speed:             {weather_data['wind_speed_kmh']} km/h")
    print(f"     Direction:         {weather_data['wind_direction']} ({weather_data['wind_direction_degrees']}°)")
    #print(f"     Gusts:             {weather_data['wind_gusts_kmh']} km/h")

    print(f"\n  ☁️  CLOUD COVERAGE")
    print(f"     Cloud Cover:       {weather_data['cloud_cover_percent']}%")

    print(f"\n  🌍 ATMOSPHERIC PRESSURE")
    print(f"     Surface Pressure:  {weather_data['surface_pressure_hPa']} hPa")

    print(f"\n  ☀️  SOLAR IRRADIANCE (at 5 PM)")
    print(f"     Global Horizontal Irradiance (GHI): {weather_data['shortwave_radiation_W_m2']:.2f} W/m²")
    #print(f"     Direct Radiation:                    {weather_data['direct_radiation_W_m2']:.2f} W/m²")
    #print(f"     Diffuse Radiation:                   {weather_data['diffuse_radiation_W_m2']:.2f} W/m²")
    #print(f"     Direct Normal Irradiance (DNI):      {weather_data['direct_normal_irradiance_W_m2']:.2f} W/m²")
    #print(f"     Terrestrial Radiation:               {weather_data['terrestrial_radiation_W_m2']:.2f} W/m²")
    #print(f"     Sunshine Duration:                   {weather_data['sunshine_duration_seconds']:.0f} seconds")

    print("=" * 70 + "\n")

    # Solar irradiance interpretation
    ghi = weather_data['shortwave_radiation_W_m2']
    print("  💡 Solar Power Note:")
    if ghi > 800:
        print("     ⚡ Excellent solar conditions - High power generation expected")
    elif ghi > 500:
        print("     ✓ Good solar conditions - Moderate power generation")
    elif ghi > 200:
        print("     ○ Fair solar conditions - Limited power generation")
    else:
        print("     ● Poor solar conditions - Minimal power generation")
    print()


def save_weather_data(weather_data):
    """Save weather data to JSON file in user's Documents folder."""
    if weather_data is None:
        return None

    try:
        # Use Documents folder for Windows compatibility
        documents_path = os.path.join(os.path.expanduser("~"), "Documents")
        weather_folder = os.path.join(documents_path, "WeatherData")

        # Create folder if it doesn't exist
        os.makedirs(weather_folder, exist_ok=True)

        # Create filename with date
        date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(weather_folder, f"weather_{date_str}.json")

        # Save to file
        with open(filename, 'w') as f:
            json.dump(weather_data, f, indent=4)

        print(f"Weather data saved to: {filename}")
        return filename

    except Exception as e:
        print(f"Error saving file: {e}")
        print("Data will be displayed but not saved.")
        return None


def main():
    print("\n" + "=" * 70)
    print("  WEATHER DATA FETCHER FOR UDUPI, KARNATAKA")
    print("  (Including Solar Irradiance at 5 PM)")
    print("=" * 70)

    # ============================================================
    # CONFIGURATION - CHANGE THESE VALUES
    # ============================================================

    latitude = 13.350553091722269
    longitude = 74.79277357591697
    hour = 17  # 5 PM (24-hour format: 0-23)

    # *** CHANGE THIS LINE TO GET SPECIFIC DATE ***
    target_date = '2026-02-01'  # Examples:
    # None = today
    # '2026-01-29' = January 29, 2026
    # '2026-01-25' = January 25, 2026
    # '2025-12-31' = December 31, 2025
    # '2025-01-01' = January 1, 2025
    # Format: 'YYYY-MM-DD' (must be in quotes)

    # ============================================================

    # Display target date
    if target_date is None:
        date_display = datetime.now().strftime('%Y-%m-%d') + " (today)"
    else:
        date_display = target_date

    print(f"\nTarget Date: {date_display}")
    print(f"Fetching weather data for {latitude}°N, {longitude}°E at {hour}:00 IST...")

    weather_data = fetch_weather_data(latitude, longitude, hour, target_date)

    if weather_data:
        display_weather_data(weather_data)
        save_weather_data(weather_data)
        print("\n✓ Success! Weather data with solar irradiance fetched and saved.")
    else:
        print("\n✗ Failed to fetch weather data.")
        print("Note: Historical data is available for the past 92 days only.")
        print("      Future forecast is available for up to 16 days.")

    # Wait for user input before closing
    input("\nPress Enter to exit...")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        input("\nPress Enter to exit...")