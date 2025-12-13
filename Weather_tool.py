# Weather_tool.py (fixed — safe description, plain string input)
from langchain_core.tools import Tool
from python_wrapper import WeatherAPIClient

# create client lazily to raise clear error when imported if key missing
try:
    weather_client = WeatherAPIClient()
except Exception as e:
    # postpone failure until tool called; create a placeholder that returns error text
    weather_client = None
    _weather_init_error = e


def get_current_weather(city: str) -> str:
    """
    Accepts a plain string city (for example: Bangalore). Returns a concise human-friendly text summary.
    """
    if not city or not city.strip():
        return "Error: city name is empty."

    if weather_client is None:
        return f"Weather API client not initialized: {_weather_init_error}"

    try:
        data = weather_client.get_current_weather(city.strip())
    except Exception as e:
        return f"Weather API request failed: {e}"

    return f"{data['city']} | {data['temperature']}°C | humidity {data['humidity']}% | {data['description']}"


weather_tool = Tool(
    name="get_current_weather",
    func=get_current_weather,
    description=(
        "Fetch the current weather for a city. Action Input must be a plain city name such as Bangalore. "
        "Returns a short text summary like: City | 23°C | humidity 60% | clear sky."
    ),
)