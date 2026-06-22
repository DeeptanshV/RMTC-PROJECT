import requests
from datetime import datetime
import json
import os
import sys


def fetch_weather_data(lat, lon, hour=17):
    """
    Fetch weather data for specified coordinates at a specific hour.

    Parameters:
    - lat: Latitude
    - lon: Longitude
    - hour: Hour of the day (0-23), default is 17 (5 PM)

    Returns:
    - Dictionary with weather data
    """

    # Using Open-Meteo API (free, no API key required)
    base_url = "https://api.open-meteo.com/v1/forecast"

    params = {
        'latitude': lat,
        'longitude': lon,
        'hourly': [
            'temperature_2m',
            'relative_humidity_2m',
            'precipitation',
            'wind_speed_10m',
            'cloud_cover'
        ],
        'timezone': 'Asia/Kolkata',
        'forecast_days': 1
    }

    try:
        print("Connecting to weather API...")
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Extract data for 5 PM (hour 17)
        hourly_data = data['hourly']
        times = hourly_data['time']

        # Find the index for 5 PM today
        target_hour_index = None
        for i, time_str in enumerate(times):
            dt = datetime.fromisoformat(time_str)
            if dt.hour == hour:
                target_hour_index = i
                break

        if target_hour_index is None:
            print(f"Could not find data for hour {hour}")
            return None

        weather_data = {
            'timestamp': times[target_hour_index],
            'location': {
                'latitude': lat,
                'longitude': lon
            },
            'temperature_celsius': hourly_data['temperature_2m'][target_hour_index],
            'humidity_percent': hourly_data['relative_humidity_2m'][target_hour_index],
            'precipitation_mm': hourly_data['precipitation'][target_hour_index],
            'wind_speed_kmh': hourly_data['wind_speed_10m'][target_hour_index],
            'cloud_cover_percent': hourly_data['cloud_cover'][target_hour_index],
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

    print("\n" + "=" * 60)
    print(f"  WEATHER DATA - {weather_data['timestamp']}")
    print("=" * 60)
    print(f"  Location:     {weather_data['location']['latitude']}N, "
          f"{weather_data['location']['longitude']}E")
    print(f"  Temperature:   {weather_data['temperature_celsius']}°C")
    print(f"  Humidity:      {weather_data['humidity_percent']}%")
    print(f"  Wind Speed:    {weather_data['wind_speed_kmh']} km/h")
    print(f"  Precipitation: {weather_data['precipitation_mm']} mm")
    print(f"  Cloud Cover:   {weather_data['cloud_cover_percent']}%")
    print("=" * 60 + "\n")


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
    print("\n" + "=" * 60)
    print("  WEATHER DATA FETCHER FOR UDUPI, KARNATAKA")
    print("=" * 60)

    # Coordinates for Udupi, Karnataka
    latitude = 13.3524
    longitude = 74.7868
    hour = 17  # 5 PM

    print(f"\nFetching weather data for {latitude}N, {longitude}E at {hour}:00 IST...")

    weather_data = fetch_weather_data(latitude, longitude, hour)

    if weather_data:
        display_weather_data(weather_data)
        save_weather_data(weather_data)
        print("\nSuccess! Weather data fetched and saved.")
    else:
        print("\nFailed to fetch weather data. Please check your internet connection.")

    # Wait for user input before closing (so window doesn't close immediately)
    input("\nPress Enter to exit...")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        input("\nPress Enter to exit...")