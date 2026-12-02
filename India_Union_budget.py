
import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


# --------------------------------
# 1. STREAMLIT CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="GST Product RAG Chatbot",
    page_icon="📊",
    layout="wide"
)

st.title("📊 India Union Budget - GST Product Assistant")

st.write("Find GST rates and identify products with the highest GST.")


# --------------------------------
# 2. CONFIGURATION
# --------------------------------

PDF_PATH = "India_Union_Budget_2026-27_GST_Product_Guide.pdf"

MODEL_NAME = "qwen2.5:0.5b"


# --------------------------------
# 3. LOAD PDF AND RAG
# --------------------------------

@st.cache_resource
def load_rag():

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0,
        base_url="http://localhost:11434",
        timeout=120
    )

    return vector_db, llm, len(chunks)


# --------------------------------
# 4. INITIALIZE RAG
# --------------------------------

try:

    with st.spinner("Loading PDF and AI model..."):

        vector_db, llm, total_chunks = load_rag()

    st.success("PDF RAG loaded successfully!")

except Exception as e:

    st.error(f"Loading error: {e}")
    st.info("Check that Ollama is running and your PDF exists.")
    st.stop()


# --------------------------------
# 5. ASK QUESTION
# --------------------------------

def ask_question(question):

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 5}
    )

    docs = retriever.invoke(question)

    if not docs:
        return "No relevant information found in the PDF.", []

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    system_prompt = f"""
    You are an expert GST product assistant.

    Answer using only the PDF information below.

    Instructions:
    1. Identify product names and GST percentages.
    2. Identify the highest GST rate mentioned in the context.
    3. List products and their GST rates clearly.
    4. Never invent product names or GST percentages.
    5. If information is unavailable, say so.
    6. Distinguish current GST rates from historical
       or proposed rates.

    PDF CONTEXT:
    {context}
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    response = llm.invoke(messages)

    pages = sorted(set(
        doc.metadata.get("page", 0) + 1
        for doc in docs
    ))

    return response.content, pages


# --------------------------------
# 6. SIDEBAR
# --------------------------------

with st.sidebar:

    st.header("📚 RAG Information")

    st.write("PDF: India Union Budget 2026-27")
    st.write("LLM: Qwen 2.5 0.5B")
    st.write("Embeddings: Hugging Face")
    st.write("Vector DB: FAISS")

    st.write(f"PDF chunks: {total_chunks}")

    st.divider()

    st.subheader("Sample Questions")

    if st.button("Highest GST products"):
        st.session_state.question = (
            "Which products have the highest GST rates?"
        )

    if st.button("Products with 28% GST"):
        st.session_state.question = (
            "List products with 28% GST."
        )

    if st.button("Products with 18% GST"):
        st.session_state.question = (
            "List products with 18% GST."
        )

    if st.button("GST rate comparison"):
        st.session_state.question = (
            "Compare the GST rates of products in the PDF."
        )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.question = ""
        st.rerun()


# --------------------------------
# 7. CHAT HISTORY
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "question" not in st.session_state:
    st.session_state.question = ""


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------
# 8. STREAMLIT CHAT INPUT
# --------------------------------

question = st.chat_input(
    "Ask about GST products..."
)

if question:
    st.session_state.question = question

if st.session_state.question:

    current_question = st.session_state.question
    st.session_state.question = ""

    st.session_state.messages.append({
        "role": "user",
        "content": current_question
    })

    with st.chat_message("user"):
        st.markdown(current_question)

    with st.chat_message("assistant"):

        with st.spinner("Searching PDF..."):

            try:

                answer, pages = ask_question(current_question)

                st.markdown(answer)

                st.caption(
                    "Source PDF pages: "
                    + ", ".join(map(str, pages))
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Answer error: {e}")
