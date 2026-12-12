
# ---------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------------

from pathlib import Path
from uuid import uuid5, NAMESPACE_URL
import time

from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import *


# ---------------------------------------------------------
# INITIALIZE OLLAMA AND PINECONE
# ---------------------------------------------------------

# Initialize local Ollama embedding model
embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)

# Initialize Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)


# ---------------------------------------------------------
# 1. CREATE PINECONE INDEX
# ---------------------------------------------------------

if INDEX_NAME not in pc.list_indexes().names():

    print("Creating Pinecone index...")

    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=PINECONE_CLOUD,
            region=PINECONE_REGION
        )
    )

else:

    print("Pinecone index already exists!")


# Connect to the index
index = pc.Index(INDEX_NAME)

# Wait until the index is ready
while not pc.describe_index(INDEX_NAME).status["ready"]:

    print("Waiting for Pinecone index...")
    time.sleep(2)

print("Connected to Pinecone successfully!")


# ---------------------------------------------------------
# 2. READ PDF FILES
# ---------------------------------------------------------

chunks = []

PDF_FOLDER = DATA_DIR

print("\nReading PDF files...")

for pdf in PDF_FOLDER.glob("*.pdf"):

    print("\nReading:", pdf.name)

    reader = PdfReader(str(pdf))

    for page_no, page in enumerate(reader.pages, 1):

        text = page.extract_text()

        if text and text.strip():

            chunks.append({
                "text": text.strip(),
                "source": pdf.name,
                "page": page_no
            })


print("\nTotal PDF pages extracted:", len(chunks))


# ---------------------------------------------------------
# 3. SPLIT PDF TEXT INTO SMALLER CHUNKS
# ---------------------------------------------------------

print("\nSplitting PDF text into chunks...")

# Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " ", ""]
)

split_chunks = []

# Split each page separately
for page_data in chunks:

    page_text = page_data["text"]

    # Divide page text into smaller chunks
    text_parts = text_splitter.split_text(page_text)

    # Store every chunk with its original metadata
    for chunk_no, text in enumerate(text_parts, 1):

        split_chunks.append({
            "text": text,
            "source": page_data["source"],
            "page": page_data["page"],
            "chunk": chunk_no
        })


print("Total chunks created:", len(split_chunks))


# ---------------------------------------------------------
# 4. GENERATE EMBEDDINGS AND UPLOAD TO PINECONE
# ---------------------------------------------------------

print("\nGenerating embeddings and uploading to Pinecone...")

# IMPORTANT:
# Clear the old vectors in this project's namespace.
# This prevents the old page-level vectors from mixing
# with the new chunk-level vectors.
#
# Use this only if this namespace contains data belonging
# exclusively to this project.

index.delete(
    delete_all=True,
    namespace=NAMESPACE
)

print("Old vectors cleared from project namespace.")

# Prepare vectors for Pinecone
vectors = []

for chunk in split_chunks:

    # Generate embedding using Ollama
    embedding = embeddings.embed_query(
        chunk["text"]
    )

    # Check embedding dimensions
    if len(embedding) != EMBEDDING_DIMENSION:

        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"but received {len(embedding)}."
        )

    # Generate a repeatable ID for this chunk
    unique_text = (
        f"{chunk['source']}|"
        f"{chunk['page']}|"
        f"{chunk['chunk']}|"
        f"{chunk['text']}"
    )

    vector_id = str(
        uuid5(NAMESPACE_URL, unique_text)
    )

    # Prepare vector and metadata
    vectors.append({
        "id": vector_id,
        "values": embedding,
        "metadata": {
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk": chunk["chunk"]
        }
    })

    print(
        "Embedded:",
        chunk["source"],
        "| Page:",
        chunk["page"],
        "| Chunk:",
        chunk["chunk"]
    )


# Upload vectors in batches of 100
BATCH_SIZE = 100

for i in range(0, len(vectors), BATCH_SIZE):

    batch = vectors[i:i + BATCH_SIZE]

    index.upsert(
        vectors=batch,
        namespace=NAMESPACE
    )

    print(f"Uploaded {len(batch)} vectors.")


# ---------------------------------------------------------
# 5. DISPLAY FINAL RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 50)

print("PDF INGESTION COMPLETED SUCCESSFULLY!")

print("Total PDF pages:", len(chunks))
print("Total text chunks:", len(split_chunks))
print("Total vectors uploaded:", len(vectors))

print("Embedding model:", EMBEDDING_MODEL)
print("Pinecone index:", INDEX_NAME)
print("Namespace:", NAMESPACE)

print("=" * 50)
