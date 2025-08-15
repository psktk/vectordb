# from sentence_transformers import SentenceTransformer
from openai import OpenAI
import dotenv
import os
import sqlite3
import sqlite_vec
import numpy

dotenv.load_dotenv()

texts = [
    "Vector Database",
    "I Love You",
    "Good Morning",
]

# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2") # source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
# embeddings = model.encode(texts)
# print(embeddings[0], len(embeddings[0]))  # Print the first embedding and its length

# Summary

# The error was caused by the "nomic-embed-text" model not being available locally in your Ollama instance. Here's what I did to fix it:

# 1. Identified the issue: The error message indicated that the model "nomic-embed-text" was not found and suggested to "try pulling it first"
# 2. Checked available models: Ran ollama list to confirm no models were installed
# 3. Pulled the required model: Executed ollama pull nomic-embed-text to download the model (274 MB)
# 4. Verified the fix: Confirmed the model was now available and ran the script successfully

ai_client = OpenAI(
    base_url=os.environ["OLLAMA_ENDPOINT"],
    api_key=os.environ["OLLAMA_API_KEY"],
)
model = "nomic-embed-text"
dimensions = 768

# ai_client = OpenAI(
#     base_url=os.environ["AZURE_OPENAI_ENDPOINT"] + "/openai/v1",
#     api_key=os.environ["AZURE_OPENAI_API_KEY"],
#     default_query={"api-version": "preview"},
#     # api_version=os.environ["AZURE_OPENAI_VERSION"],
# )
# model = "text-embedding-3-small"  # Azure OpenAI embedding model
# dimensions = 1536

# response = ai_client.embeddings.create(input=texts, model=model)
# print(response.data[0].embedding, len(response.data[0].embedding))  # Print the first embedding and its length


conn = sqlite3.connect(":memory:")
conn.enable_load_extension(True)
sqlite_vec.load(conn)

cursor = conn.cursor()
cursor.execute(f"""
create virtual table documents using vec0(
    vector float[{dimensions}]
)
""")

response = ai_client.embeddings.create(input=texts, model=model)
embeddings = [(numpy.array(data.embedding, dtype=numpy.float32).tobytes(),) for data in response.data]
cursor.executemany("insert into documents (vector) values (?)", embeddings)

# try input: greeting, feeling, embedding
query_response = ai_client.embeddings.create(input=["greeting"], model=model)
query_embedding = (numpy.array(query_response.data[0].embedding, dtype=numpy.float32).tobytes(),)

cursor.execute("""
select 
    rowid,
    distance,
    vector
from documents
where vector match ?
order by distance
limit 5
""", query_embedding)

rows = cursor.fetchall()

for id, distance, _ in rows:
    print(f"ID: {id}, Distance: {distance}")