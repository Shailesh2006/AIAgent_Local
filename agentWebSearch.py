import os
import re
import json
import requests
import ollama
from pypdf import PdfReader
from chromadb import PersistentClient

# ============================================================
# 1. PDF LOADING + CHUNKING + EMBEDDING
# ============================================================


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def chunk_text(text: str, max_words: int = 200):
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def embed(text: str):
    text = (text or "").strip()
    # Allow short questions; only reject extremely tiny strings
    if len(text) < 5:
        return None
    try:
        resp = ollama.embeddings(model="nomic-embed-text", prompt=text)
        return resp["embedding"]
    except Exception as e:
        print("Embedding failed:", e)
        return None


# ============================================================
# 2. VECTOR DB (Chroma)
# ============================================================

client = PersistentClient(path="./rag_db")

collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"},
)


def add_document(path: str):
    print(f"Indexing: {path}")
    text = load_pdf(path)
    if not text.strip():
        print("No text extracted.")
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
        print(f"Indexed {len(ids)} chunks.")
    else:
        print("No chunks indexed.")


def add_documents_from_folder(folder="./docs"):
    if not os.path.isdir(folder):
        print("Docs folder missing:", folder)
        return

    for f in os.listdir(folder):
        if f.lower().endswith(".pdf"):
            add_document(os.path.join(folder, f))

    print("Total chunks in DB:", collection.count())


# ============================================================
# 3. REAL WEB SEARCH (Bing API)
# ============================================================

BING_KEY = os.getenv("BING_KEY")
BING_ENDPOINT = "https://api.bing.microsoft.com/v7.0/search"


def web_search(query: str) -> str:
    if not BING_KEY:
        return "Error: Bing API key (BING_KEY) is not set."

    headers = {"Ocp-Apim-Subscription-Key": BING_KEY}
    params = {"q": query, "mkt": "en-US"}

    try:
        resp = requests.get(BING_ENDPOINT, headers=headers, params=params, timeout=10)
        data = resp.json()
    except Exception as e:
        return f"Web search failed: {e}"

    results = data.get("webPages", {}).get("value", [])
    if not results:
        return "No search results found."

    snippets = []
    for r in results[:5]:
        snippets.append(f"{r['name']}: {r['snippet']}")
    return "\n".join(snippets)


# ============================================================
# 4. RAG QUERY (with fallback to web search)
# ============================================================


def rag_query(question: str, k: int = 3) -> str:
    q_emb = embed(question)
    if q_emb is None:
        # If we can't embed, fall back to web search
        return web_search(question)

    results = collection.query(query_embeddings=[q_emb], n_results=k)
    docs = results.get("documents", [[]])[0]

    if not docs:
        # No relevant context → fall back to web search
        return web_search(question)

    context = "\n\n---\n\n".join(docs)

    prompt = f"""
You are a retrieval-augmented assistant.

Rules:
- Use ONLY the context below.
- If the answer is not clearly in the context, say:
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
# 5. FILE TOOL
# ============================================================


def list_files(path: str) -> str:
    try:
        return "\n".join(os.listdir(path))
    except Exception as e:
        return f"Error listing files: {e}"


TOOLS = {
    "rag_query": rag_query,
    "web_search": web_search,
    "list_files": list_files,
}


# ============================================================
# 6. AGENT (Tool Calling)
# ============================================================


def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else None


def run_agent(user_input: str) -> str:
    system_prompt = """
You are an AI agent. You MUST respond ONLY with a single JSON object.

Decide which tool to use based on the user's request:

1. If the user explicitly asks about the content of the PDFs, documents, manuals,
   reports, or "the document", respond with:
   {"action": "rag_query", "query": "<user question>"}

2. If the user asks about products, companies, features, technologies, general facts,
   news, or anything that is likely from the outside world (internet), respond with:
   {"action": "web_search", "query": "<user question>"}

3. If the user asks to list files in a directory, respond with:
   {"action": "list_files", "path": "<exact path the user mentioned>"}

4. If none of the above clearly applies, respond with:
   {"action": "none", "response": "<your normal answer>"}
"""

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    raw = response["message"]["content"]
    json_str = extract_json(raw)
    if not json_str:
        return raw.strip()

    try:
        data = json.loads(json_str)
    except Exception:
        return raw.strip()

    action = data.get("action")

    if action == "rag_query":
        query = data.get("query") or user_input
        return TOOLS["rag_query"](query)

    if action == "web_search":
        query = data.get("query") or user_input
        return TOOLS["web_search"](query)

    if action == "list_files":
        path = data.get("path") or "."
        return TOOLS["list_files"](path)

    if action == "none":
        return (data.get("response") or "").strip() or raw.strip()

    return raw.strip()


# ============================================================
# 7. MAIN LOOP
# ============================================================

if __name__ == "__main__":
    add_documents_from_folder("./docs")

    print("\nAI Agent with RAG + Web Search is running. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("exit", "quit"):
            break

        answer = run_agent(user_input)
        print("\nAgent:", answer, "\n")
