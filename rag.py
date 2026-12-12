
# ---------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------------

from pinecone import Pinecone

from langchain_ollama import OllamaEmbeddings, ChatOllama

from langchain_core.messages import SystemMessage, HumanMessage

from config import *


# ---------------------------------------------------------
# INITIALIZE OLLAMA EMBEDDING MODEL
# ---------------------------------------------------------

# This model converts customer questions into vectors.
# It must be the same embedding model used during ingestion.

embedding_model = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)


# ---------------------------------------------------------
# INITIALIZE OLLAMA CHAT MODEL
# ---------------------------------------------------------

# This model generates answers using the retrieved context.

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0
)


# ---------------------------------------------------------
# INITIALIZE PINECONE
# ---------------------------------------------------------

# Connect to Pinecone using API key.

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

# Connect to the existing vector index.

index = pc.Index(INDEX_NAME)

print("Ollama and Pinecone initialized successfully!")


# ---------------------------------------------------------
# RAG QUESTION-ANSWERING FUNCTION
# ---------------------------------------------------------

def ask_question(question):

    """
    Answer customer questions using the RAG architecture.

    Steps:
        1. Generate question embedding.
        2. Search similar vectors in Pinecone.
        3. Collect relevant PDF content.
        4. Check whether context is available.
        5. Generate an answer using Ollama.
    """

    # -----------------------------------------------------
    # 1. CONVERT QUESTION INTO EMBEDDING
    # -----------------------------------------------------

    embedding = embedding_model.embed_query(
        question
    )


    # -----------------------------------------------------
    # 2. SEARCH SIMILAR CONTENT IN PINECONE
    # -----------------------------------------------------

    results = index.query(
        vector=embedding,
        top_k=4,
        include_metadata=True,
        namespace=NAMESPACE
    )


    # -----------------------------------------------------
    # 3. COLLECT RELEVANT PDF CONTENT
    # -----------------------------------------------------

    context = ""

    for match in results.matches:

        if match.metadata and match.metadata.get("text"):

            source = match.metadata.get("source", "Unknown")
            page = match.metadata.get("page", "Unknown")

            context += (
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {match.metadata['text']}\n\n"
            )


    # -----------------------------------------------------
    # 4. CHECK WHETHER CONTEXT IS AVAILABLE
    # -----------------------------------------------------

    if not context.strip():

        return "Sorry, I couldn't find the answer in the documents."


    # -----------------------------------------------------
    # 5. SEND CONTEXT AND QUESTION TO OLLAMA
    # -----------------------------------------------------

    response = llm.invoke(

        [
            SystemMessage(
                content="""
                You are a helpful customer support assistant.

                Answer customer questions using only the
                information provided in the retrieved context.

                If the answer is not available in the context,
                clearly say that you don't know.

                Do not invent information.

                Give clear, accurate and concise answers.
                """
            ),

            HumanMessage(
                content=f"""
                Retrieved Context:

                {context}

                Customer Question:

                {question}

                Answer:
                """
            )
        ]

    )

    return response.content


# ---------------------------------------------------------
# TEST THE RAG CHATBOT
# ---------------------------------------------------------

if __name__ == "__main__":

    print("\n======================================")
    print(" NOVACART CUSTOMER SUPPORT CHATBOT")
    print(" Powered by Ollama + Pinecone")
    print("======================================")

    while True:

        question = input(
            "\nAsk your question (type exit to stop): "
        )

        if question.strip().lower() == "exit":

            print("\nThank you for using NovaCart Chatbot!")
            break

        if not question.strip():

            print("Please enter a question.")
            continue

        try:

            answer = ask_question(question)

            print("\nChatbot:", answer)

        except Exception as e:

            print("\nError:", str(e))
