import chromadb
import ollama
import uuid
from tqdm import tqdm

def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def embed_text(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]

def main():
    with open("chienkhurungsac.txt", "r", encoding="utf-8") as f:
        text = f.read()

    print("Total characters:", len(text))
    chunks = chunk_text(text)

    # ✅ QUAN TRỌNG
    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_or_create_collection(name="mac_lenin")

    for i, chunk in enumerate(tqdm(chunks)):
        embedding = embed_text(chunk)
        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[f"id_{uuid.uuid4()}"]
        )

    print("Done!")

if __name__ == "__main__":
    main()