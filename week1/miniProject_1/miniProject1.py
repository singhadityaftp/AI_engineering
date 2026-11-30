import os
import json
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from pathlib import Path 

load_dotenv()
client = Groq(api_key = os.environ.get("GROQ_API_KEY"))

folder_path = Path(r"C:\Users\SINADIT\Desktop\profiles")
#print(user_content)

class Ticket(BaseModel):
    Name:str
    skills: str
    email: str
    contact: str
    experiance: float


schema = Ticket.model_json_schema()

system_content = f""" Extract the user information from the text and return a JSON output strictly matching this schema:{schema} """

system_role = {
    "role" : "system",
    "content" : system_content
}


#read the pdf 
for pdf_path in folder_path.glob("*.pdf"):
    with open(pdf_path, "rb") as pdf_file:                                                                                                                                           
       reader = PdfReader(pdf_file)                                                                                                                                                 
                                                                                                                                                                                    
       user_content = "\n\n".join(                                                                                                                                                  
           page.extract_text() or ""                                                                                                                                                
           for page in reader.pages                                                                                                                                                 
       )                                                                                                                                                                            
                                                                                                                                                                                    
    if not user_content.strip():                                                                                                                                                     
        raise ValueError("No text extracted. The PDF may require OCR.")

    response  = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[system_role , {
    "role" : "user",
    "content": user_content
}], response_format={"type": "json_object"})

    raw_json = response.choices[0].message.content
    if not raw_json:                                                                                                                                                                 
       raise ValueError("The model returned an empty response.")                                                                                                                    
                                                                                                                                                                                    
    ticket = Ticket.model_validate_json(raw_json)                                                                                                                                    

    # print(ticket.Name)                                                                                                                                                                                    
    # print(ticket.skills)                                                                                                                                                             
    # print(ticket.experiance)

    if ticket.experiance.real > 5 and  "android" in ticket.skills.lower():
        print(f"selected profile {ticket.Name}")


                                                                                                                                                                                    
    # Check locally that extraction worked before calling the model.                                                                                                                 
    print(f"Extracted {len(user_content)} characters")



#print(response.choices[0].message.content)

