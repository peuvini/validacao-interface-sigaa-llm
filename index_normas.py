import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.rag import RAG

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

model = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
    temperature=0
)

rag = RAG(model)

total = rag.index_documents(
    str(BASE_DIR / "data")
)

print(f"Indexing complete: {total} fragments.")