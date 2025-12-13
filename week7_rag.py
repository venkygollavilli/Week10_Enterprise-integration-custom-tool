# week7_rag.py — FINAL WORKING VERSION (fixed)
import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
PDF_PATHS = ["/home/nineleaps/Downloads/RAG_practice_database.pdf"]
CHROMA_DB_PATH = "./rag_chroma_db"
# MUST BE 768-DIMENSION MODEL
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
GROQ_MODEL = "llama-3.1-8b-instant"

# ------------------------------------------------------------
# LOAD PDF DOCUMENTS
# ------------------------------------------------------------

def load_pdfs(paths: List[str]):
    docs = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[ERROR] Missing PDF: {p}")
            continue

        loader = PyPDFLoader(p)
        pages = loader.load()
        print(f"[INFO] Loaded {len(pages)} pages from {p}")
        docs.extend(pages)

    return docs

# ------------------------------------------------------------
# BUILD VECTOR STORE
# ------------------------------------------------------------

def build_vectorstore():
    docs = load_pdfs(PDF_PATHS)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Created {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectordb = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DB_PATH
    )

    vectordb.persist()
    print(f"[INFO] Vector DB saved at {CHROMA_DB_PATH}")

    return vectordb

# ------------------------------------------------------------
# LOAD LLM (GROQ)
# ------------------------------------------------------------

def load_llm():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Missing GROQ_API_KEY in environment variables!")

    return ChatGroq(
        groq_api_key=key,
        model=GROQ_MODEL,
        temperature=0
    )

# ------------------------------------------------------------
# BUILD RAG CHAIN (FIXED CONTEXT VARIABLE)
# ------------------------------------------------------------

def build_rag_chain():
    vectordb = build_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    llm = load_llm()

    # *** MUST include {context} ***
    system_prompt = """
You are a strict RAG answering system.

RULES:
1. Only answer using the provided context below.
2. If the answer cannot be found in the context, respond EXACTLY:
   "I Don't Know. The information is not available in the provided documents."

CONTEXT:
{context}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain

# ------------------------------------------------------------
# INTERACTIVE LOOP
# ------------------------------------------------------------

def main():
    rag = build_rag_chain()

    print("\n📘 RAG READY. Ask questions about your PDF.\n")

    while True:
        q = input("Ask: ").strip()
        if q.lower() in ("exit", "quit"):
            break

        try:
            out = rag.invoke({"input": q})
            # attempt common fields
            answer = None
            if isinstance(out, dict):
                answer = out.get("answer") or out.get("result") or out.get("output")
            else:
                answer = str(out)

            if not answer:
                answer = "I Don't Know. The information is not available in the provided documents."

            print("\nANSWER:", answer, "\n")
        except Exception as e:
            print("❌ ERROR:", type(e).__name__, e)


if __name__ == "__main__":
    # IMPORTANT: delete old DB once to avoid dimension mismatch
    # rm -rf rag_chroma_db
    main()