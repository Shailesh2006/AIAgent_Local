import os
import ollama
from pypdf import PdfReader
from chromadb import PersistentClient

# -----------------------------
# 1. Load and chunk documents
# -----------------------------
def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


def chunk_text(text: str, max_tokens: int = 300):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if len(current) >= max_tokens:
            chunk = " ".join(current)
            if len(chunk) > 4000:
                chunk = chunk[:4000]
            chunks.append(chunk)
            current = []

    if current:
        chunk = " ".join(current)
        if len(chunk) > 4000:
            chunk = chunk[:4000]
        chunks.append(chunk)

    return chunks


# -----------------------------
# 2. Embeddings via Ollama
# -----------------------------
def embed(text: str):
    if not text or len(text.strip()) < 20:
        return None

    try:
        resp = ollama.embeddings(
            model="nomic-embed-text",
            prompt=text,
        )
        return resp["embedding"]
    except Exception as e:
        print("Embedding failed, skipping chunk:", e)
        return None


# -----------------------------
# 3. Vector DB (Chroma)
# -----------------------------
client = PersistentClient(path="./gita_db")

collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"},
)


def add_document(path: str):
    print(f"Loading: {path}")
    text = load_pdf(path)
    chunks = chunk_text(text, max_tokens=300)

    ids = []
    docs = []
    embs = []

    for i, chunk in enumerate(chunks):
        vec = embed(chunk)
        if vec is None:
            continue

        ids.append(f"{os.path.basename(path)}_{i}")
        docs.append(chunk)
        embs.append(vec)

    if ids:
        collection.add(
            ids=ids,
            documents=docs,
            embeddings=embs,
        )
        print(f"Indexed {len(ids)} chunks from {path}")
    else:
        print(f"No valid chunks indexed from {path}")


def add_documents_from_folder(folder_path: str):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            print(f"Indexing: {full_path}")
            add_document(full_path)


# -----------------------------
# 4. RAG query
# -----------------------------
def rag_query(question: str, k: int = 3) -> str:
    q_emb = embed(question)
    if q_emb is None:
        return "Could not embed question."

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant context found in the indexed documents."

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a helpful assistant. Answer the question using ONLY the context below.

Context:
{context}

Question: {question}

Answer:
"""

    resp = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
    )

    return resp["message"]["content"]


# -----------------------------
# 5. Main
# -----------------------------
if __name__ == "__main__":
    # First run: index all PDFs
    #add_documents_from_folder("./gita")

    # Then comment out indexing and ask questions
    while True:
        q = input("Ask (or 'exit'): ").strip()
        if q.lower() in ("exit", "quit"):
            break
        answer = rag_query(q)
        print("\n--- Answer ---")
        print(answer)
        print("--------------\n")
