import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key = os.environ.get("GROQ_API_KEY"))

promt1 = "Hi"
promt2 = "write a essay on indian politics under 1000 word"
promt3 = "tell me about time travel"

promts = [promt1, promt2, promt3]

for prom in promts:
    msg = {"role" : "user", 
           "content" : prom
           }
    messages = [msg]
    response = client.chat.completions.create(model = "openai/gpt-oss-20b", messages=messages, max_tokens=500)
    print(f"prompt_token --> {response.usage.prompt_tokens}  completion_tokens --> {response.usage.completion_tokens}")
    print(response.choices[0].finish_reason)