import os
import math
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
clinet  = Groq(api_key = os.environ.get("GROQ_API_KEY"))
embedding_model = SentenceTransformer("all-MiniLM-L6-V2")

internalInformation = [

    "Full-time employees accrue 1.75 days of Paid Time Off (PTO) per month, totaling 21 days per calendar year.",

    "A maximum of 8 unused PTO days can be carried forward to the next year; any excess days expire on December 31st.",

    "Leave requests lasting 3 or more consecutive business days must be submitted in the HR portal at least 10 working days in advance.",

    "Employees receive 12 days of Paid Sick Leave annually, which cannot be carried over or encashed upon resignation.",

    "Sick leave exceeding 2 consecutive days requires a valid medical certificate uploaded to the portal within 48 hours of returning to work.",

    "Bereavement leave provides up to 5 paid days for immediate family members (spouse, parents, children, or siblings) and 2 paid days for extended family.",

    "Primary caregivers are eligible for 26 weeks of paid parental leave, while secondary caregivers receive 4 weeks within the first 6 months of birth or adoption.",

    "Employees who work on a designated national holiday receive 1.5x overtime pay plus one compensatory off (comp-off) day to be used within 60 days.",

    "Sabbatical leave of up to 6 weeks (unpaid) is available only to employees who have completed 4 continuous years of service.",

    "Probationary employees (first 90 days) are not eligible for PTO or sabbatical leave, though they may use up to 3 days of accrued sick leave.",
]

documents = embedding_model.encode(internalInformation)


def askLLm(user_prompt):
    try:                                                                                                                                                                             
       context = getContext(user_prompt)                                                                                                                      
    except ValueError as error:
        context = "NA"

    messages = [
        {
            "role" : "system",
            "content" : f"""Give answer in one line, base on the give context {context} in order to provide answer 
            do not halucinate any information

            #Fallback
            if context {context} is NA then print Sorry I don't have info
            """
        },

        {
            "role" : "user",
            "content" : context
        }]

    response  = clinet.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages = messages
    )

    return response.choices[0].message.content


def cosine_similarity(vector_a, vector_b):                                                                                                                                       
     return np.dot(vector_a, vector_b) / (
          np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
          )

def getContext(user_prompt):
     vector_user_prompt = embedding_model.encode(user_prompt)
     scores = []
     for i, document in enumerate(documents):
          score = cosine_similarity(vector_user_prompt, document)
          scores.append((score,internalInformation[i]))
     scores.sort(reverse=True)
     cal,context = scores[0]
     print(cal)
     print(context)
     if cal < 0.7:
           raise ValueError("No sufficiently matching context was found.")
     return context


user_prompt = "I am in my second month of probation and got sick for 2 days. Can I take paid leave without a doctor's note?"
user_prompt_false = "I love cricket"
print(askLLm(user_prompt_false))



