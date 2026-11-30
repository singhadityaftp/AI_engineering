import json
import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not configured")

client = Groq(api_key=api_key)


TEMPERATURES = {
    "mumbai": 28,
    "bengaluru": 20,
    "delhi": 33,
}

WIND_SPEEDS = {
    "mumbai": 50,
    "bengaluru": 60,
    "delhi": 20,
}


def get_weather_update(city):
    """Return the temperature in Celsius for a supported city."""
    temperature = TEMPERATURES.get(city.strip().lower())

    if temperature is None:
        return {"error": f"Weather data is unavailable for {city}"}

    return {
        "city": city,
        "temperature_celsius": temperature,
    }


def get_wind_speed(city):
    """Return the wind speed for a supported city."""
    wind_speed = WIND_SPEEDS.get(city.strip().lower())

    if wind_speed is None:
        return {"error": f"Wind-speed data is unavailable for {city}"}

    return {
        "city": city,
        "wind_speed_kmh": wind_speed,
    }


def celsius_to_fahrenheit(temperature_celsius):
    """Convert Celsius to Fahrenheit."""
    return {
        "temperature_celsius": temperature_celsius,
        "temperature_fahrenheit": round(
            (temperature_celsius * 9 / 5) + 32,
            1,
        ),
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather_update",
            "description": (
                "Get the current temperature in Celsius for a supported city."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, such as Delhi or Bengaluru.",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_wind_speed",
            "description": "Get the wind speed in km/h for a supported city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, such as Delhi or Bengaluru.",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "celsius_to_fahrenheit",
            "description": "Convert a temperature from Celsius to Fahrenheit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "temperature_celsius": {
                        "type": "number",
                        "description": "Temperature in degrees Celsius.",
                    }
                },
                "required": ["temperature_celsius"],
            },
        },
    },
]


AVAILABLE_FUNCTIONS = {
    "get_weather_update": get_weather_update,
    "get_wind_speed": get_wind_speed,
    "celsius_to_fahrenheit": celsius_to_fahrenheit,
}


def send_query(user_query):
    messages = [
        {
            "role": "system",
            "content": ("""
                #Role
        you're a a weather update agent in a company



        #Task
        you've to give the update related to weather including wind speed



        In order to answer queeries you can use existing API



        * getWeatherUpdate --> To answer the current temp in respective city
        * getWindSpeed --> To answer wind speed in respective location
        * celsius_to_fahrenheit --> if User ask give the value in farenheit then use this api



        #Constraints
        * Give the answer only using api
        * Don't overlook or assume anything extra strictly use the api
        * Don't halosinate anything on your own
        * Unitll you did not get the Final answer Iterate it by using existing api



        #Example
        * if user ask tell me temp for Mumbai then return "temp : 28" only.
        * if user ask tell me the weather update for Mumbai then return "temp : 28" and "wind speed : 50"
        * if user ask tell me the temp in farenheit then call  calculateCelciusToFarenheit this api and return the respective value




        #Output Format
        return Final answer =  temp : 29



        #Fallback
        If querries are unrelated like not related to weather then return OTHER as final answer"""
            ),
        },
        {
            "role": "user",
            "content": user_query,
        },
    ]

    max_iterations = 5
    step = 0

    for _ in range(max_iterations):
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message
        messages.append(assistant_message)

        if not assistant_message.tool_calls:
            return assistant_message.content

        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            function_arguments = json.loads(
                tool_call.function.arguments
            )

            function = AVAILABLE_FUNCTIONS.get(function_name)

            if function is None:
                tool_result = {
                    "error": f"Unknown function: {function_name}"
                }
            else:
                try:
                    tool_result = function(**function_arguments)
                    step += 1
                    print(f"Steps : {step} \n")
                    print(tool_result)
                except (TypeError, ValueError) as error:
                    tool_result = {"error": str(error)}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result),
                }
            )

    return "Unable to complete the request within the allowed iterations."


print(
    send_query(
        "Tell me the weather update of Fatehpur in Fahrenheit."
    )
)