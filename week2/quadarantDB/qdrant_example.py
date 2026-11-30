import os
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

#qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


#load variable from .env
load_dotenv()

QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

embedding_model = SentenceTransformer("all-MiniLM-L6-V2") #384

#Step 1: Conect to Qdrant
qdrant_client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
    )

print("Connected to Qdrant..")

#Step 2: Create Qdrant collection
COLLECTION_NAME = "Policy"
EMBEDDING_SIZE = 384

def createCollections():
#delete collection if already exists
    if qdrant_client.collection_exists(COLLECTION_NAME):
        print(f"Deleting existing collection : {COLLECTION_NAME}")
        qdrant_client.delete_collection(COLLECTION_NAME)


    qdrant_client.create_collection(
        collection_name = COLLECTION_NAME,
        vectors_config = VectorParams(
            size = EMBEDDING_SIZE,
            distance = Distance.COSINE
        ),
    )

    print(f"Created Collection: {COLLECTION_NAME}")
    print(f"VEctor size:  {EMBEDDING_SIZE}")
    print("Distance : COSINE")



#Step: 3 Load our knowledge
def loadData():
    with open("sample_company_leave_policy.txt" , "r", encoding="utf-8") as file:
        documents = [
            line.strip()
            for line in file
            if line.strip()
        ]

    print(f"Loaded {len(documents)} documents")

    #step : 4 Create Embedding
    print("Loading embedding model...")


    documents_vector = embedding_model.encode(documents)

    print(f"Generated {len(documents_vector)} embeddings")



    #Step: 5 Create Qdranrt Points
    points = []

    for i, document in enumerate(documents_vector):

        point = PointStruct(
            id= i + 1,
            vector = document.tolist(),
            payload = {
                "text" : documents[i]
            }
        )

        points.append(point)

    #step 6  Upload to Qdrant
    qdrant_client.upsert(
        collection_name = COLLECTION_NAME,
        points = points,
    )

    print("Uploaded {len(points)} documents to Qdrant")


#step 7 Search Qdrant
def search(querry, top_k = 3):
    querry_vector = embedding_model.encode(querry).tolist()

    #search
    result = qdrant_client.query_points(
        collection_name = COLLECTION_NAME,
        query = querry_vector,
        limit = top_k,
        with_payload = True,
    ).points

    return result

#Test Search
def getSearchResult(user_prompt):
    results = search(user_prompt)

    isContextValid = False
    context = ""
    for result in results:
        payload = result.payload or {}
        print(f"Score : {result.score: .3f}")
        print(f"Result : {payload.get('text', 'Text unavailable')}")
        print("===== \n")
        context += payload.get('text')
        if(result.score > 0.7):
            isContextValid = True


    if isContextValid:
        return context
    else:
        return "NA"


#step 6 Connected with Groq
groq_model = Groq(api_key = GROQ_API_KEY)

def callLLm(user_prompt):
    try:                                                                                                                                                                             
       context = getSearchResult(user_prompt)                                                                                                                     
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

    response  = groq_model.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages = messages
    )

    print("Final Answer : \n")
    print(response.choices[0].message.content)


user_prompt = "Is a medical certificate required for two sick days?"
user_false_prompt = "Hi my name is aditya"
callLLm(user_prompt)

