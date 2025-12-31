import os
import anyio
import requests
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

model_client = OpenAIChatCompletionClient(
    model="gpt-4o",
    api_key=OPENAI_API_KEY,
)

async def get_weather(city: str) -> str:
    """
    Fetch the current weather from OpenWeatherMap API.
    """

    try:
        url = os.getenv("WEATHER_API_URL")
        params = {
            "q": city,
            "appid": WEATHER_API_KEY,
            "units": "metric"
        }

        response = requests.get(url, params=params)
        data = response.json()

        if response.status_code != 200 or "weather" not in data:
            return f"Could not retrieve weather data for {city}. Please check the city name."

        description = data["weather"][0]["description"].capitalize()
        temperature = data["main"]["temp"]
        location = data["name"]
        return f"{location}: {description}, {temperature}"

    except Exception as e:
        return f"An error occurred while fetching weather data: {str(e)}"

agent = AssistantAgent(
    name="Weather_agent",
    model_client=model_client,
    tools=[get_weather],
    system_message= ("you are a helpful weather assistant. if the user asks about the weather "
                     "use the 'get_weather' tool to fetch the current weather information."),
    reflect_on_tool_use=True,
    model_client_stream=True
)

async def main():
    await Console(agent.run_stream(task="what is the weather in New York City?"))
    await model_client.close()

if __name__ == "__main__":
    anyio.run(main)
