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

query = "Trình bày khái niệm phương thức sản xuất"

query_embedding = embed_text(query)

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print("=== TOP 3 DOCUMENTS ===")
for doc in results["documents"][0]:
    print(doc[:500])
    print("------")