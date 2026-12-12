
# ---------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------------

import streamlit as st

from rag import ask_question


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="NovaCart AI Support",
    page_icon="🛍️",
    layout="centered"
)


# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #f5f7fb;
    }

    /* Main heading */
    .main-title {
        text-align: center;
        font-size: 36px;
        font-weight: bold;
        color: #1f2937;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 16px;
        color: #64748b;
        margin-bottom: 25px;
    }

    /* Chatbot information box */
    .info-box {
        background-color: #e0f2fe;
        padding: 15px;
        border-radius: 10px;
        color: #075985;
        text-align: center;
        margin-bottom: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# APPLICATION HEADER
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">🛍️ NovaCart AI Support</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your intelligent shopping assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="info-box">
        Ask questions about products, shipping, returns,
        refunds and warranty policies.
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.title("🛍️ NovaCart")

    st.write("AI Customer Support Assistant")

    st.divider()

    st.subheader("About this chatbot")

    st.write(
        """
        This chatbot uses Retrieval-Augmented Generation (RAG)
        to answer customer questions using NovaCart PDF documents.
        """
    )

    st.write("**Technologies used:**")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- Ollama")
    st.write("- Llama 3.2")
    st.write("- Nomic Embeddings")
    st.write("- Pinecone")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.caption("Powered by Ollama + Pinecone")


# ---------------------------------------------------------
# INITIALIZE CHAT HISTORY
# ---------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# ---------------------------------------------------------
# DISPLAY WELCOME MESSAGE
# ---------------------------------------------------------

if not st.session_state.messages:

    with st.chat_message("assistant"):

        st.markdown(
            """
            Hello! 👋 Welcome to NovaCart Customer Support.

            I'm your AI shopping assistant.

            You can ask me about:

            - Product details
            - Shipping information
            - Return policies
            - Refunds
            - Warranty information

            How can I help you today?
            """
        )


# ---------------------------------------------------------
# DISPLAY PREVIOUS CHAT MESSAGES
# ---------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ---------------------------------------------------------
# CUSTOMER QUESTION INPUT
# ---------------------------------------------------------

question = st.chat_input(
    "Ask me anything about NovaCart..."
)


# ---------------------------------------------------------
# GENERATE CHATBOT RESPONSE
# ---------------------------------------------------------

if question:

    # Display customer question
    with st.chat_message("user"):

        st.markdown(question)

    # Save customer question in chat history
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Generate chatbot answer
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer = ask_question(question)

                st.markdown(answer)

            except Exception as e:

                answer = (
                    "Sorry, something went wrong while "
                    "processing your question."
                )

                st.error(answer)

                # Show technical error during development
                st.caption(f"Error details: {e}")

    # Save chatbot answer
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
