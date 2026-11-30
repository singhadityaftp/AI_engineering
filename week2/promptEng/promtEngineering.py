import os
from dotenv import load_dotenv
from groq import Groq


load_dotenv()
client  = Groq(api_key = os.environ.get("GROQ_API_KEY"))

user_prompt = """

#Role
You're a Store service manager in Apple

#Task
you have to identify the user issues

#Constraints
you have to classify the issue only in three categary: Billing, Product, Refund 

#Example
I don't like the product, please take it back and refund my money is Refund related issue

#Output Format
Give the output only in single word

#Fallback
If issue is completely unrelated then no need to fit that into above three categroy print OTHER
if issue is other than Apple product it would not be considered print OTHER

"""

issue = "I have a dell laptop issue"

message_context = {
    "role" : "user",
    "content" : user_prompt
}

message = {
    "role" : "user",
    "content": issue
}


response = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[message_context , message])

print(response.choices[0].message.content)
