import chromadb
import ollama

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="mac_lenin")

def embed_text(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]

def ask(question):

    query_embedding = embed_text(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=10
    )

    context = "\n\n".join(results["documents"][0])
    print("\n=== CONTEXT ===")
    print(context[:1000])

    prompt = f"""
Bạn là trợ lý học tập môn Chủ nghĩa Mác - Lênin.

QUY TẮC:
- Chỉ được sử dụng thông tin từ tài liệu được cung cấp.
- Không tự bổ sung kiến thức ngoài tài liệu.
- Nếu tài liệu không chứa câu trả lời thì trả lời:
  "Tài liệu không đề cập đến nội dung này."

TÀI LIỆU:
{context}

CÂU HỎI:
{question}

Hãy trả lời rõ ràng và có cấu trúc.
"""

    response = ollama.chat(
        model="qwen2.5:14b",
        messages=[{
            "role": "user",
            "content": prompt
        }]
    )

    return response["message"]["content"]

while True:
    q = input("\nCâu hỏi: ")
    print("\nTrả lời:")
    print(ask(q))