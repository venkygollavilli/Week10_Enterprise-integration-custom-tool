# python_wrapper.py (fixed)
import os
import requests

class WeatherAPIClient:
    def __init__(self):
        api_key = os.getenv("WEATHER_API_KEY")
        if not api_key:
            raise ValueError("WEATHER_API_KEY not found in environment variables.")
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"

    def get_current_weather(self, city: str):
        params = {
            "q": city,
            "appid": self.api_key,
            "units": "metric",
        }
        resp = requests.get(self.base_url, params=params, timeout=10)
        if resp.status_code != 200:
            raise Exception(f"Weather API request failed: {resp.status_code} - {resp.text}")

        data = resp.json()
        city_name = data.get("name", city)
        main = data.get("main", {})
        weather = data.get("weather", [{}])

        clean_data = {
            "city": city_name,
            "temperature": main.get("temp"),
            "humidity": main.get("humidity"),
            "description": (weather[0].get("description") if weather else None),
        }
        return clean_data


if __name__ == "__main__":
    client = WeatherAPIClient()
    print(client.get_current_weather("London"))