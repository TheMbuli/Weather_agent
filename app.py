from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel, load_tool, tool
import datetime
import requests
import pytz
import yaml
from tools.final_answer import FinalAnswerTool
import os

from Gradio_UI import GradioUI

MODEL_ID = os.environ.get("MODEL_ID")
MODEL_ENDPOINT = os.environ.get("MODEL_ENDPOINT")

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"The current local time in {timezone} is: {local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city using Open-Meteo.
    Args:
        city: City name, for example "London", "Paris", or "Lubumbashi".
    """
    try:
        geocoding_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "fr", "format": "json"},
            timeout=15,
        )
        geocoding_response.raise_for_status()
        locations = geocoding_response.json().get("results", [])
        if not locations:
            return f"Ville introuvable : {city}"

        location = locations[0]
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "timezone": "auto",
            },
            timeout=15,
        )
        weather_response.raise_for_status()
        current = weather_response.json()["current"]
        descriptions = {
            0: "ciel dégagé", 1: "plutôt dégagé", 2: "partiellement nuageux",
            3: "couvert", 45: "brouillard", 48: "brouillard givrant",
            51: "bruine légère", 53: "bruine", 55: "forte bruine",
            61: "pluie légère", 63: "pluie", 65: "forte pluie",
            71: "neige légère", 73: "neige", 75: "forte neige",
            80: "averses légères", 81: "averses", 82: "fortes averses",
            95: "orage", 96: "orage avec grêle", 99: "fort orage avec grêle",
        }
        place = f"{location['name']}, {location.get('country', '')}".rstrip(", ")
        condition = descriptions.get(current["weather_code"], "conditions variables")
        return (
            f"Météo actuelle à {place} ({current['time']}) : {condition}, "
            f"{current['temperature_2m']} °C (ressenti {current['apparent_temperature']} °C), "
            f"humidité {current['relative_humidity_2m']} %, "
            f"précipitations {current['precipitation']} mm, "
            f"vent {current['wind_speed_10m']} km/h."
        )
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return f"Impossible de récupérer la météo pour {city} : {error}"


final_answer = FinalAnswerTool()

model = LiteLLMModel(
    model_id=MODEL_ID,
    api_base=MODEL_ENDPOINT,
    num_ctx=8192,
    max_tokens=2096,
    temperature=0.5,
)


# Import tool from Hub
image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)
    
agent = CodeAgent(
    model=model,
    tools=[final_answer, DuckDuckGoSearchTool(), get_current_time_in_timezone, get_weather],
    max_steps=6,
    verbosity_level=1,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)


if __name__ == "__main__":
    GradioUI(agent).launch()
