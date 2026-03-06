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
# RERANKING
# =========================

def rerank(question, docs):

    pairs = [(question, doc) for doc in docs]

    scores = reranker.predict(pairs)

    scored = list(zip(docs, scores))

    scored.sort(key=lambda x: x[1], reverse=True)

    top_docs = [doc for doc, score in scored[:3]]

    return top_docs


# =========================
# BUILD PROMPT
# =========================

def build_prompt(question, context, history):

    history_text = "\n".join(history[-6:])

    prompt = f"""
Bạn là trợ lý AI trả lời câu hỏi về chủ nghĩa Mác-Lênin.

Chỉ sử dụng thông tin trong tài liệu.
Nếu không tìm thấy câu trả lời, hãy nói rằng không có trong tài liệu.

Lịch sử hội thoại:
{history_text}

Tài liệu:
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

    top_docs = rerank(question, docs)

    context = "\n\n".join(top_docs)

    prompt = build_prompt(question, context, history)

    stream = ollama.generate(
        model="qwen2.5:14b",
        prompt=prompt,
        stream=True
    )

    response = ""

    for chunk in stream:

        token = chunk["response"]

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