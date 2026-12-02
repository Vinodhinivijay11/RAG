
import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama


# ---------------------------------
# 1. STREAMLIT PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="LLM RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 LLM RAG Chatbot")
st.write("Ask questions about Large Language Models.")

st.divider()


# ---------------------------------
# 2. LOAD DOCUMENT AND CREATE FAISS
# ---------------------------------

@st.cache_resource
def create_vector_database():

    loader = TextLoader(
        "llm_document.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore


# ---------------------------------
# 3. LOAD OLLAMA MODEL
# ---------------------------------

llm = ChatOllama(
    model="qwen2.5:0.5b",
    temperature=0,
    num_ctx=2048
)


# ---------------------------------
# 4. RAG FUNCTION
# ---------------------------------

def rag_answer(question):

    vectorstore = create_vector_database()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    relevant_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content
        for doc in relevant_docs
    )

    prompt = f"""
    You are a helpful Large Language Model assistant.

    Answer the question using only the
    information provided in the context.

    If the answer is not available in the context,
    say: "Sorry, this information is not available
    in my document."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    return response.content, relevant_docs


# ---------------------------------
# 5. CHAT HISTORY
# ---------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ---------------------------------
# 6. USER QUESTION
# ---------------------------------

question = st.chat_input(
    "what is a token?"
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    with st.chat_message("assistant"):

        with st.spinner("Searching your document..."):

            try:

                answer, sources = rag_answer(question)

                st.markdown(answer)

                # Show retrieved document content
                with st.expander("📄 View retrieved documents"):

                    for i, doc in enumerate(sources):

                        st.write(f"Document {i + 1}")

                        st.write(doc.page_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Error: {e}")


# ---------------------------------
# 7. SIDEBAR
# ---------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.write("Model: llama3.2")

    st.write("Vector Database: FAISS")

    st.write("Embeddings: HuggingFace")

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()
