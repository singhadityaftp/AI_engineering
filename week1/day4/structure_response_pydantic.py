import os
import json
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel

load_dotenv()
client = Groq(api_key = os.environ.get("GROQ_API_KEY"))

class JSONSchema(BaseModel):
    name: str
    email: str
    issue: str


schema = JSONSchema.model_json_schema()

user_content="""Hi My name is aditya and my address is fatehpur, i have a beautiful daughter but i have some complaint regarding your digital service. my email "abc@gmail.com"""
system_content=f"""
Extract the user information from the text and return a JSON output strictly matching this schema:{schema}
"""
system_role = {"role" : "system", "content" : system_content}
message = {"role" : "user", "content" : user_content}

response = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[system_role , message], response_format={"type": "json_object"})
print(response.choices[0].message.content)

raw_json = response.choices[0].message.content
data = json.loads(raw_json)
ticket = JSONSchema(**data)
print(ticket.issue)
print(ticket.email)
print(ticket.name)