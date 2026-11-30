import os
import math
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


def cosine_similarity(vector_a, vector_b):                                                                                                                                       
       if len(vector_a) != len(vector_b):                                                                                                                                           
           raise ValueError("Vectors must have the same length.")                                                                                                                   
                                                                                                                                                                                    
       if len(vector_a) == 0:                                                                                                                                                       
           raise ValueError("Vectors must not be empty.")                                                                                                                           
                                                                                                                                                                                    
       dot_product = sum(a * b for a, b in zip(vector_a, vector_b))                                                                                                                 
                                                                                                                                                                                    
       magnitude_a = math.sqrt(sum(a * a for a in vector_a))                                                                                                                        
       magnitude_b = math.sqrt(sum(b * b for b in vector_b))                                                                                                                        
                                                                                                                                                                                    
       if magnitude_a == 0 or magnitude_b == 0:                                                                                                                                     
           raise ValueError("Cosine similarity is undefined for zero vectors.")                                                                                                     
                                                                                                                                                                                    
       similarity = dot_product / (magnitude_a * magnitude_b)                                                                                                                       
                                                                                                                                                                                    
       # Keep floating-point rounding within the mathematical range.                                                                                                                
       return max(-1.0, min(1.0, similarity))



user_text_1 = "My name is aditya"
user_text_2 = "Aditya is my name"

model = SentenceTransformer("all-MiniLM-L6-V2") #384 length model
vector_1  = model.encode(user_text_1)
vector_2  = model.encode(user_text_2)
print(cosine_similarity(vector_1, vector_2))