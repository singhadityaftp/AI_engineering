import os
import json
from dotenv import load_dotenv
from groq import Groq

from qdrant_client import QdrantClient 
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
from sentence_transformers import SentenceTransformer

load_dotenv()


QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

groqModel = Groq(api_key = GROQ_API_KEY)

qdrantModel = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

embedding_model = SentenceTransformer("all-MiniLM-L6-V2") #384

#Qdrant collection
COLLECTION_NAME = "PolicyJson"
EMBEDDING_SIZE = 384

def createCollection():
    if qdrantModel.collection_exists(COLLECTION_NAME):
        qdrantModel.delete_collection(COLLECTION_NAME)

    qdrantModel.create_collection(
        collection_name= COLLECTION_NAME,
        vectors_config = VectorParams(
            size = EMBEDDING_SIZE,
            distance = Distance.COSINE
        ),
    )

    #Create Payload Index for filtering
    qdrantModel.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD,
    )

    qdrantModel.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="is_active",
    field_schema=PayloadSchemaType.BOOL,
    )


#Load file
#Step: 3 Load our knowledge
def loadData():
    with open("knowledge.json" , "r", encoding="utf-8") as file:
        documents = json.load(file)


    texts = [document["text"] for document in documents]

    documents_vector = embedding_model.encode(texts)

    print(f"Generated {len(documents_vector)} embeddings")

    points = []

    for i, document in enumerate(documents_vector):
        point = PointStruct(
            id = i + 1,
            vector =document,
            payload =documents[i]
        )

        points.append(point)


    qdrantModel.upsert(
        collection_name = COLLECTION_NAME,
        points = points
    )



def search_query(user_query, top_k = 3, filter_value=None):
    user_vector = embedding_model.encode(user_query).tolist()

    results = qdrantModel.query_points(
        collection_name = COLLECTION_NAME,
        query = user_vector,
        limit = top_k,
        with_payload = True,
        query_filter = filter_value,
    ).points

    return results

#Test Search
def getSearchResult(user_prompt, filter_value=None):
    results = search_query(user_prompt, filter_value = filter_value)

    print("======== ")
    print(results)
    isContextValid = False
    context = ""
    for result in results:
        payload = result.payload or {}
        print(f"Score : {result.score: .3f}")
        print(f"Result : {payload.get('text', 'Text unavailable')}")
        print("===== \n")
        context += payload.get("text", "")
        if(result.score > 0.7):
            isContextValid = True

    if isContextValid:
        return context
    else:
        return "NA"



reimbursement_filter = Filter(
    must = [
        FieldCondition(
            key = "category",
            match = MatchValue(value = "reimbursement")
        ),
        FieldCondition(
            key="is_active",
            match=MatchValue(value=True)
        ),
    ]
)

#step 6 Connected with Groq
def callLLm(user_prompt):
    try:                                                                                                                                                                             
       context = getSearchResult(user_prompt, reimbursement_filter)                                                                                                                     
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

    response  = groqModel.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages = messages,
    )

    print("Final Answer : \n")
    print(response.choices[0].message.content)


user_prompt = "Employees receive Rs 3000 per month for gym reimbursement."
user_false_prompt = "Hi my name is aditya"
createCollection()
loadData()
callLLm(user_prompt)
