import os
import json
import ollama
from pypdf import PdfReader
from chromadb import PersistentClient
from datetime import datetime

# ============================================================
# 1. RAG SYSTEM (embeddings + vector DB)
# ============================================================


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


def add_documents_from_folder(folder_path="./docs"):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            add_document(os.path.join(folder_path, filename))


def rag_query(question: str, k: int = 3) -> str:
    q_emb = embed(question)
    if q_emb is None:
        return "Could not embed question."

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant context found."

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
Use ONLY the context below to answer the question.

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


# ============================================================
# 2. AGENT SYSTEM (tool calling + chat + RAG)
# ============================================================
def generate_ticket(issue_text):
    prompt = f"""
You are a customer support ticket generator.

Generate a ticket in JSON format with the following fields:
- title
- description
- priority (low, medium, high)
- next_action

Priority rules:
- HIGH: outages, security issues, payment failures, data loss.
- MEDIUM: repeated errors, degraded performance, broken features.
- LOW: general questions, cosmetic issues, minor inconveniences.

User issue:
"{issue_text}"

Return ONLY valid JSON.
"""

    resp = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
    )

    return resp["message"]["content"]


def list_files(path):
    try:
        return "\n".join(os.listdir(path))
    except Exception as e:
        return f"Error: {e}"


def generate_ticket2(issue_text):
    time_stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prompt = f"""
You are a customer support ticket generator.

Generate a ticket using this exact format:

Customer Support Ticket
-----------------------
TimeStamp: {time_stamp}
Title: <TITLE HERE>
Description: <DESCRIPTION HERE>
Priority: <LOW | MEDIUM | HIGH>
Next Action: <NEXT ACTION HERE>

Priority rules:
- HIGH: outages, security issues, payment failures, data loss.
- MEDIUM: repeated errors, degraded performance, broken features.
- LOW: general questions, cosmetic issues, minor inconveniences.

User issue:
"{issue_text}"

Fill in the placeholders with appropriate content.
"""

    resp = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
    )

    return resp["message"]["content"]


def run_agent(user_input):
    system_prompt = """
You are an AI agent with tool abilities.

If the user asks a question about documents, respond with:
{"action": "rag_query", "query": "<user question>"}

If the user asks for a system action, respond with:
{"action": "list_files", "path": "C:/Users"}

If the user ask to generate a customer support ticket
Otherwise, answer normally.
"""

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    content = response["message"]["content"]

    # Try to parse JSON tool call
    try:
        data = json.loads(content)

        action = data.get("action")
        if action in TOOLS:
            if action == "rag_query":
                return TOOLS[action](data["query"])
            elif action == "list_files":
                return TOOLS[action](data["path"])

        return content

    except Exception:
        return content


def run_agent2(user_input):
    system_prompt = """
You are an AI agent with tool abilities.

Your job is to decide which action to take. 
You MUST respond ONLY with a single JSON object.

Rules:

1. If the user asks a question about documents, respond with:
   {"action": "rag_query", "query": "<user question>"}

2. If the user asks for a system action (like listing files), respond with:
   {"action": "list_files", "path": "C:/Users"}

3. If the user asks to generate a customer support ticket, respond with:
   {
     "action": "generate_ticket",
     "issue": "<user issue text>"
   }

4. Otherwise, answer normally using:
   {"action": "none", "response": "<your answer>"}

Ticket generation rules:
- A ticket must include: title, description, priority, next_action.
- Priority must be one of: low, medium, high.
- Priority rules:
    - HIGH: outages, security issues, payment failures, data loss.
    - MEDIUM: repeated errors, degraded performance, broken features.
    - LOW: general questions, cosmetic issues, minor inconveniences.
"""

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    content = response["message"]["content"]

    # Try to parse JSON tool call
    try:
        data = json.loads(content)

        action = data.get("action")
        if action in TOOLS:
            if action == "rag_query":
                return TOOLS[action](data["query"])
            elif action == "list_files":
                return TOOLS[action](data["path"])
            elif action == "generate_ticket":
                return generate_ticket(data["issue"])

        return content

    except Exception:
        return content


def run_agent3(user_input):

    system_prompt = """
You are an AI agent with tool abilities.

Your job is to decide which action to take.
You MUST respond ONLY with a single JSON object.

Rules:

1. If the user asks a question about documents, respond with:
   {"action": "rag_query", "query": "<user question>"}

2. If the user asks for a system action (like listing files), respond with:
   {"action": "list_files", "path": "C:/Users"}

3. If the user asks to generate a customer support ticket, respond with:
   {
     "action": "generate_ticket",
     "issue": "<user issue text>"
   }

4. Otherwise, answer normally using:
   {"action": "none", "response": "<your answer>"}

Ticket generation rules:
- Produce a human-readable ticket with placeholders.
- Ticket format:

Customer Support Ticket
-----------------------
Title: <TITLE HERE>
Description: <DESCRIPTION HERE>
Priority: <LOW | MEDIUM | HIGH>
Next Action: <NEXT ACTION HERE>

Priority rules:
- HIGH: outages, security issues, payment failures, data loss.
- MEDIUM: repeated errors, degraded performance, broken features.
- LOW: general questions, cosmetic issues, minor inconveniences.
"""

    response = ollama.chat(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    content = response["message"]["content"]

    try:
        data = json.loads(content)

        action = data.get("action")
        if action in TOOLS:
            if action == "rag_query":
                return TOOLS[action](data["query"])
            elif action == "list_files":
                return TOOLS[action](data["path"])
            elif action == "generate_ticket":
                return generate_ticket2(data["issue"])

        return content

    except Exception:
        return content


TOOLS = {
    "list_files": list_files,
    "rag_query": rag_query,
    "generate_ticket": generate_ticket2,
}
# ============================================================
# 3. MAIN LOOP
# ============================================================

if __name__ == "__main__":
    # First run: index your PDFs
    # add_documents_from_folder("./docs")

    print("AI Agent with RAG is running. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break

        result = run_agent3(user_input)
        print("\nAgent:", result, "\n")
