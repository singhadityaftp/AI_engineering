import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key = os.environ.get("GROQ_API_KEY"))

message = {"role" : "user", "content" : "who is virat kohli"}

#print(client.models.list())

response = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[message])

print(response)