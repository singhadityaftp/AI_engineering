import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
clinet  = Groq(api_key = os.environ.get("GROQ_API_KEY"))

internalInformation  = {
    "Aditya" : "Aditya is Lead Engineer in Mercedes-benz",
    "Age" : "Aditya age is 31",
    "Address" : "AECS Layout"
}

user_prompt = "Who is Aditya"

messages = [
    {
        "role" : "system",
        "content" : f"""Give answer in one line, take refrence from internalInformation {internalInformation} in order to provide answer"""
    },
    
    {
        "role" : "user",
        "content" : user_prompt
    }]

response  = clinet.chat.completions.create(
    model = "openai/gpt-oss-20b",
    messages = messages
)


print(response.choices[0].message.content)
