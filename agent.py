import os
import re
import json
import ollama
from pypdf import PdfReader
from chromadb import PersistentClient

# ============================================================
# 1. RAG SYSTEM (embeddings + vector DB)
# ============================================================

def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text.append(page_text)
    return "\n".join(text)


def chunk_text(text: str, max_words: int = 200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def embed(text: str):
    text = (text or "").strip()
    if len(text) < 20:
        return None
    try:
        resp = ollama.embeddings(
            model="nomic-embed-text",
            prompt=text,
        )
        return resp["embedding"]
    except Exception as e:
        print("Embedding failed:", e)
        return None


# Initialize vector DB
client = PersistentClient(path="./rag_db")

collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"},
)


def add_document(path: str):
    print(f"Indexing: {path}")
    text = load_pdf(path)
    if not text.strip():
        print(f"Warning: no text extracted from {path}")
        return

    chunks = chunk_text(text)
    ids, docs, embs = [], [], []

    for i, chunk in enumerate(chunks):
        vec = embed(chunk)
        if vec is None:
            continue
        ids.append(f"{os.path.basename(path)}_{i}")
        docs.append(chunk)
        embs.append(vec)

    if ids:
        collection.add(ids=ids, documents=docs, embeddings=embs)
        print(f"Indexed {len(ids)} chunks from {path}")
    else:
        print(f"No valid chunks indexed from {path}")


def add_documents_from_folder(folder_path="./docs"):
    if not os.path.isdir(folder_path):
        print(f"Docs folder not found: {folder_path}")
        return

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            add_document(os.path.join(folder_path, filename))

    print("Collection count:", collection.count())


def rag_query(question: str, k: int = 3) -> str:
    q_emb = embed(question)
    if q_emb is None:
        return "Could not embed question."

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
    )

    docs = results.get("documents") or []
    if not docs or not docs[0]:
        return "No relevant context found in the documents."

    context = "\n\n---\n\n".join(docs[0])

    prompt = f"""
You are a retrieval-augmented assistant.

You MUST follow these rules:
- Use ONLY the information in the provided context to answer.
- If the answer is not clearly contained in the context, say:
  "The document does not contain that information."

Context:
{context}

Question: {question}

Answer:
"""

    resp = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
    )

    return resp["message"]["content"].strip()


# ============================================================
# 2. TOOLS
# ============================================================

def list_files(path: str):
    try:
        files = os.listdir(path)
        return "\n".join(files)
    except Exception as e:
        return f"Error listing files: {e}"


TOOLS = {
    "list_files": list_files,
    "rag_query": rag_query,
}


# ============================================================
# 3. AGENT (tool calling + chat + RAG)
# ============================================================

def extract_json(s: str):
    """
    Extract the first JSON object from a string.
    """
    match = re.search(r"\{.*\}", s, re.DOTALL)
    if not match:
        return None
    return match.group(0)


def run_agent(user_input: str) -> str:
    system_prompt = """
You are an AI agent that can call tools.

You MUST respond ONLY with a single JSON object and nothing else.

Rules:
1. If the user asks ANY question that could be answered using documents
   (PDFs, files, content, manuals, reports, etc.), respond with:
   {"action": "rag_query", "query": "<user question>"}

2. If the user asks for a system action like listing files, respond with:
   {"action": "list_files", "path": "<exact path the user asked for>"}

3. For all other questions, respond with:
   {"action": "none", "response": "<your normal answer>"}
"""

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    content = response["message"]["content"]
    # print("RAW MODEL OUTPUT:", content)  # uncomment for debugging

    json_str = extract_json(content)
    if not json_str:
        # Fallback: just return the model's raw answer
        return content.strip()

    try:
        data = json.loads(json_str)
    except Exception as e:
        # Fallback if JSON is malformed
        print("JSON parse error:", e)
        return content.strip()

    action = data.get("action")

    if action == "rag_query":
        query = data.get("query") or user_input
        return TOOLS["rag_query"](query)

    if action == "list_files":
        path = data.get("path") or "."
        return TOOLS["list_files"](path)

    if action == "none":
        return (data.get("response") or "").strip() or content.strip()

    # Unknown action → just return raw content
    return content.strip()


# ============================================================
# 4. MAIN LOOP
# ============================================================

if __name__ == "__main__":
    # First run: index your PDFs
    #add_documents_from_folder("./docs")

    print("\nAI Agent with RAG is running. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("exit", "quit"):
            break

        result = run_agent(user_input)
        print("\nAgent:", result, "\n")
