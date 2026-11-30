import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key = os.environ.get("GROQ_API_KEY"))

system_role = {"role" : "system", "content" : "you are my buisness manager"}
message = {"role" : "user", "content" : "I have created a ai agent give me some name my friend has ai name agent name dark hourse give me a name in sinle word"}

response = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[system_role , message], temperature = 2)
print(response.choices[0].message.content)