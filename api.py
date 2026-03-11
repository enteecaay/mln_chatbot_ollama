from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import chromadb
import ollama
import json

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware

from sentence_transformers import CrossEncoder
from fastapi.middleware.cors import CORSMiddleware

from duckduckgo_search import DDGS


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# RATE LIMIT
# =========================

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

# =========================
# CHROMA DB
# =========================

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="mac_lenin")

# =========================
# RERANK MODEL
# =========================

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# =========================
# SESSION MEMORY
# =========================

chat_histories = {}

def get_history(session_id: str):
    if session_id not in chat_histories:
        chat_histories[session_id] = []
    return chat_histories[session_id]

# =========================
# REQUEST MODEL
# =========================

class ChatRequest(BaseModel):
    question: str
    session_id: str

# =========================
# EMBEDDING
# =========================

def embed_text(text):

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )

    return response["embedding"]

# =========================
# RETRIEVAL
# =========================

def retrieve_docs(question):

    emb = embed_text(question)

    results = collection.query(
        query_embeddings=[emb],
        n_results=10
    )

    docs = results["documents"][0]

    return docs

# =========================
# RERANK
# =========================

def rerank(question, docs):

    pairs = [(question, doc) for doc in docs]

    scores = reranker.predict(pairs)

    scored = list(zip(docs, scores))

    scored.sort(key=lambda x: x[1], reverse=True)

    top_docs = [doc for doc, score in scored[:3]]
    best_score = scored[0][1] if scored else 0

    return top_docs, best_score

# =========================
# INTERNET SEARCH
# =========================

def web_search(query):

    texts = []

    with DDGS() as ddgs:

        results = ddgs.text(query, max_results=5)

        for r in results:
            texts.append(r["body"])

    return "\n".join(texts)

# =========================
# PROMPT BUILDER
# =========================

SYSTEM_PROMPT = """
Bạn là MLN-Chatbot, trợ lý AI về chủ nghĩa Mác-Lênin.

Quy tắc:
- Ưu tiên trả lời từ tài liệu được cung cấp.
- Nếu sử dụng thông tin từ Internet, hãy nói rõ.
- Trả lời rõ ràng, ngắn gọn.
"""

def build_prompt(question, context, history):

    history_text = "\n".join(history[-6:])

    prompt = f"""
{SYSTEM_PROMPT}

Lịch sử hội thoại:
{history_text}

Tài liệu / Nguồn:
{context}

Câu hỏi:
{question}
"""

    return prompt

# =========================
# STREAM GENERATION
# =========================

def generate_stream(question, session_id):

    history = get_history(session_id)

    docs = retrieve_docs(question)

    top_docs, score = rerank(question, docs)

    using_internet = False

    # nếu score thấp → search internet
    if score < 0.3 or len(top_docs) == 0:

        using_internet = True

        context = web_search(question)

    else:

        context = "\n\n".join(top_docs)

    prompt = build_prompt(question, context, history)

    # thông báo UI nếu đang research
    if using_internet:
        yield f"data: {json.dumps({'research': True})}\n\n"

    stream = ollama.generate(
        model="qwen2.5:14b",
        prompt=prompt,
        stream=True
    )

    response = ""

    for chunk in stream:

        token = chunk.get("response", "")

        response += token

        yield f"data: {json.dumps({'token': token})}\n\n"

    history.append(f"User: {question}")
    history.append(f"Assistant: {response}")

    yield f"data: {json.dumps({'done': True})}\n\n"

# =========================
# CHAT API
# =========================

@app.post("/chat")
@limiter.limit("20/minute")
async def chat(req: ChatRequest, request: Request):

    return StreamingResponse(
        generate_stream(req.question, req.session_id),
        media_type="text/event-stream"
    )