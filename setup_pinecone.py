import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INDEX_NAME= "rag-validation-vectors"

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

existing_indexes = pc.list_indexes().names()

if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print(f"Index created: {INDEX_NAME}")
else:
    print(f"Index already exists: {INDEX_NAME}")


index = pc.describe_index(INDEX_NAME)

print(f"Name: {index.name}")
print(f"Dimension: {index.dimension}")
print(f"Metric: {index.metric}")
print(f"Ready: {index.status['ready']}")