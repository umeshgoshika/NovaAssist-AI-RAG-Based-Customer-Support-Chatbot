
import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Ollama configuration
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

# Pinecone configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")

PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "customer-support-rag"
)

# Nomic embedding dimension
EMBEDDING_DIMENSION = 768

# Pinecone namespace
NAMESPACE = "customer-support"

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "documents"

# Chunk settings for the next phase
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
