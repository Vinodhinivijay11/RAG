import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# The question we want to answer
question = "What is the dbms?"


# Step 1: LOAD the text file
loader = TextLoader("sql_note.txt", encoding="utf-8")
documents = loader.load()

print("1. Document loaded successfully")


# Step 2: SPLIT the text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"2. Created {len(chunks)} chunks")


# Step 3: EMBED
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

print("3. Embeddings created")


# Step 4: STORE in FAISS
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

print("4. FAISS vector store created")


# Step 5: RETRIEVE relevant chunks
results = vector_store.similarity_search(
    question,
    k=3
)

context = "\n\n".join(
    r.page_content for r in results
)

print("5. Relevant documents retrieved")


# Step 6: ASK OpenAI
print("\nQUESTION:")
print(question)


if not os.environ.get("OPENAI_API_KEY"):
    print("\nERROR: OPENAI_API_KEY was not found in .env")
else:

    from openai import OpenAI
    from langsmith.wrappers import wrap_openai

    # OpenAI client with LangSmith tracing
    client = wrap_openai(OpenAI())

    prompt = f"""
Use ONLY the following context to answer the question.

Context:
{context}

Question:
{question}

If the answer is not contained in the context, say:
"I don't know based on the provided document."
"""

    try:

        response = client.responses.create(
            model="gpt-4o-mini",
            input=prompt
        )

        print("\nANSWER:")
        print(response.output_text)

        print("\nRAG completed successfully.")
        print("LangSmith tracing is enabled.")

    except Exception as e:

        print("\nOPENAI ERROR:")
        print(type(e).__name__)
        print(e)