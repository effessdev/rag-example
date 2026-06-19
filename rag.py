import os
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

with open("docs.txt", "r") as f:
    docs = [line.strip() for line in f if line.strip()]

def embed(text):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return np.array(res.embeddings[0].values)

doc_embeddings = np.array([embed(d) for d in docs])

index = faiss.IndexFlatL2(len(doc_embeddings[0]))
index.add(doc_embeddings)

def search(query, k=2):
    q_emb = embed(query)
    distances, indices = index.search(np.array([q_emb]), k)
    return [docs[i] for i in indices[0]]

def ask_rag(question):
    context = "\n".join(search(question))

    prompt = f"""
Answer using the context.

Context:
{context}

Question: {question}
"""

    response = client.models.generate_content(
        model="gemma-4-26b-a4b-it",
        contents=prompt
    )

    return response.text


print(ask_rag("What is RAG?"))