"""
RAG Chatbot — Full Pipeline
Phases: Ingestion → Tokenization → Embedding → VectorDB → Search → Top-K → Answer Generation
LLM: Groq (llama-3.1-8b-instant)
Embedding: sentence-transformers (local, free)
VectorDB: ChromaDB (local, no server needed)
UI: Streamlit
"""

import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pdfplumber
import hashlib
import time

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EMBEDDING_MODEL    = "all-MiniLM-L6-v2"   # 384-dim, runs locally
GROQ_MODEL         = "llama-3.1-8b-instant"
CHUNK_SIZE         = 500                   # characters per chunk
CHUNK_OVERLAP      = 50                    # overlap to preserve context
TOP_K              = 4                     # chunks to retrieve
COLLECTION_NAME    = "pdf_rag"
CHROMA_PATH        = "./chroma_store"

# ─────────────────────────────────────────────
# PHASE 1 — TOKENIZATION / CHUNKING
# ─────────────────────────────────────────────
def load_and_chunk(file) -> list[dict]:
    """
    Load a PDF or TXT file and split into overlapping chunks.
    Returns list of dicts: {text, source, chunk_id}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]   # tries these in order
    )

    raw_text = ""

    if file.name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    raw_text += page_text + "\n"
    else:
        raw_text = file.read().decode("utf-8")

    chunks = splitter.split_text(raw_text)

    return [
        {
            "text": chunk,
            "source": file.name,
            "chunk_id": hashlib.md5(f"{file.name}_{i}_{chunk[:30]}".encode()).hexdigest()
        }
        for i, chunk in enumerate(chunks)
    ]


# ─────────────────────────────────────────────
# PHASE 2 — EMBEDDING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    """Load sentence-transformer model once and cache it."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str], model: SentenceTransformer) -> list[list[float]]:
    """
    Convert a list of text strings into dense vectors.
    Returns list of float lists (embeddings).
    """
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return embeddings.tolist()


# ─────────────────────────────────────────────
# PHASE 3 — VECTOR DATABASE (ChromaDB)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing vector store...")
def get_chroma_collection():
    """Initialize ChromaDB client and get/create collection."""
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}   # cosine similarity
    )
    return collection


def store_chunks(chunks: list[dict], embeddings: list[list[float]], collection):
    """
    Store chunks + embeddings in ChromaDB.
    Skips duplicates using chunk_id as the unique ID.
    """
    existing_ids = set(collection.get()["ids"])

    new_ids, new_embeddings, new_docs, new_metas = [], [], [], []

    for chunk, embedding in zip(chunks, embeddings):
        if chunk["chunk_id"] not in existing_ids:
            new_ids.append(chunk["chunk_id"])
            new_embeddings.append(embedding)
            new_docs.append(chunk["text"])
            new_metas.append({"source": chunk["source"]})

    if new_ids:
        collection.add(
            ids=new_ids,
            embeddings=new_embeddings,
            documents=new_docs,
            metadatas=new_metas
        )

    return len(new_ids)


# ─────────────────────────────────────────────
# PHASE 4 & 5 — SEARCH + TOP-K RETRIEVAL
# ─────────────────────────────────────────────
def retrieve_top_k(query: str, model: SentenceTransformer, collection, k: int = TOP_K) -> list[dict]:
    """
    Embed the query → search ChromaDB → return top-K chunks with scores.
    """
    # Embed the query (same model as indexing — critical!)
    query_embedding = embed_texts([query], model)[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count()),  # can't ask for more than exists
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        similarity = 1 - dist   # ChromaDB cosine distance → similarity
        retrieved.append({
            "text": doc,
            "source": meta["source"],
            "similarity": round(similarity, 4)
        })

    return retrieved


# ─────────────────────────────────────────────
# PHASE 6 — ANSWER GENERATION (Groq LLM)
# ─────────────────────────────────────────────
def build_prompt(query: str, chunks: list[dict]) -> str:
    """Build the RAG prompt with retrieved context."""
    context = "\n\n".join([c["text"] for c in chunks])
    return f"""You are a helpful, conversational assistant.
Answer the question naturally and clearly using the context below.
Do not mention chunks, sources, or similarity scores.
If the answer is not in the context, say "I don't have that information in the uploaded documents."
Do not make up information.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""


def generate_answer(query: str, chunks: list[dict], groq_client: Groq) -> str:
    """Send prompt to Groq and stream the response."""
    if not chunks:
        return "No documents uploaded yet. Please upload a file first."

    prompt = build_prompt(query, chunks)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,        # low temp → more factual, less creative
        max_tokens=1024,
        stream=False
    )

    return response.choices[0].message.content


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="RAG Placement Chatbot",
        page_icon="🎯",
        layout="wide"
    )
    st.title("📄 PDF RAG Chatbot")
    st.caption("Upload any PDF → Ask questions → Get grounded answers")
    # ── Groq client from .env ──
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    # ── Sidebar: Upload ──
    with st.sidebar:
        st.header("⚙️ Setup")
        st.header("📁 Upload Documents")

        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True
        )

        top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=10, value=TOP_K)

        st.divider()
        st.caption(f"**Embedding model:** {EMBEDDING_MODEL}")
        st.caption(f"**LLM:** {GROQ_MODEL} via Groq")
        st.caption(f"**Vector DB:** ChromaDB (local)")

    # ── Load models ──
    embed_model = load_embedding_model()
    collection  = get_chroma_collection()

    # ── Process uploaded files ──
    if uploaded_files:
        for file in uploaded_files:
            file_key = f"indexed_{file.name}"
            if file_key not in st.session_state:
                with st.spinner(f"Processing {file.name}..."):

                    # Phase 1: Tokenize / Chunk
                    chunks = load_and_chunk(file)

                    # Phase 2: Embed
                    texts = [c["text"] for c in chunks]
                    embeddings = embed_texts(texts, embed_model)

                    # Phase 3: Store in VectorDB
                    added = store_chunks(chunks, embeddings, collection)

                    st.session_state[file_key] = True
                    st.sidebar.success(f"✅ {file.name}: {len(chunks)} chunks, {added} new stored")

    # ── Chat ──
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    if query := st.chat_input("Ask anything from your uploaded documents..."):

        # Show user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Pipeline
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                # Phase 4+5: Retrieve Top-K
                retrieved = retrieve_top_k(query, embed_model, collection, k=top_k)

                if not retrieved:
                    st.warning("No documents indexed yet. Upload files first.")
                    return

                # Phase 6: Generate answer
                answer = generate_answer(query, retrieved, client)

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


if __name__ == "__main__":
    main()
