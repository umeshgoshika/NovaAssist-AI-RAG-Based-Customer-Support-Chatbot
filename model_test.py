
from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import (
    OLLAMA_MODEL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_BASE_URL
)

# Initialize local LLM
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0
)

# Initialize embedding model
embeddings = OllamaEmbeddings(
    model=OLLAMA_EMBED_MODEL,
    base_url=OLLAMA_BASE_URL
)

# Test LLM
print("\n--- LLM TEST ---")

response = llm.invoke(
    "You are a customer support assistant. "
    "Explain what customer support means in two sentences."
)

print(response.content)

# Test Embeddings
print("\n--- EMBEDDING TEST ---")

vector = embeddings.embed_query(
    "What is the return policy?"
)

print("Embedding dimensions:", len(vector))
print("First five values:", vector[:5])

print("\nBoth models tested successfully!")
