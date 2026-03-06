# MLN RAG Chatbot with Ollama

A Vietnamese chatbot using Retrieval-Augmented Generation (RAG) to answer questions about Marxism-Leninism using Ollama local models.

## Features

- 🤖 **Local AI Models**: Uses Ollama for text generation and embeddings
- 📚 **RAG Implementation**: ChromaDB for document storage and retrieval
- 🔍 **Semantic Search**: Document retrieval with reranking using CrossEncoder
- 💬 **Session Memory**: Maintains conversation history per session
- ⚡ **Streaming Responses**: Real-time response streaming via Server-Sent Events
- 🚦 **Rate Limiting**: Built-in API rate limiting with SlowAPI
- 🌐 **CORS Enabled**: Cross-origin resource sharing support

## Technology Stack

- **FastAPI** - Modern web framework for building APIs
- **Ollama** - Local LLM inference
- **ChromaDB** - Vector database for document storage
- **sentence-transformers** - Document reranking
- **Uvicorn** - ASGI server

## Prerequisites

- Python 3.11+
- Ollama installed with these models:
  - `nomic-embed-text` (for embeddings)
  - `qwen2.5:14b` (for text generation)

## Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/enteecaay/mln_chatbot_ollama.git
   cd mln_chatbot_ollama
   ```

2. **Create virtual environment**:

   ```bash
   python -m venv rag-env
   source rag-env/bin/activate  # On Windows: rag-env\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install fastapi uvicorn chromadb ollama sentence-transformers slowapi
   ```

4. **Install Ollama models**:

   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen2.5:14b
   ```

5. **Initialize the database** (run the ingestion script):
   ```bash
   python ingest.py
   ```

## Usage

1. **Start the API server**:

   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

2. **Test the API**:
   ```bash
   curl -N -X POST http://localhost:8000/chat \
   -H "Content-Type: application/json" \
   -d '{"question":"Chủ nghĩa Mác là gì?","session_id":"test"}'
   ```

## API Endpoints

### POST `/chat`

- **Description**: Chat with the RAG system
- **Request Body**:
  ```json
  {
    "question": "Your question in Vietnamese",
    "session_id": "unique_session_identifier"
  }
  ```
- **Response**: Server-Sent Events stream with AI response
- **Rate Limit**: 20 requests per minute

## Project Structure

```
├── api.py              # Main FastAPI application
├── ingest.py           # Document ingestion script
├── rag_chat.py         # Interactive chat interface
├── ocr_extract.py      # OCR text extraction
├── check_db.py         # Database verification
├── query_test.py       # Query testing utilities
├── *.txt               # Source documents
├── *.pdf               # Source PDFs
└── chroma_db/          # ChromaDB storage (gitignored)
```

## Document Sources

The chatbot is trained on Vietnamese texts about Marxism-Leninism including:

- MLN131.txt - Core ML 131 materials
- giaotrinh.txt - Educational curriculum
- kien_quyet_kien_tri_dau_tranh_phong_chong_tham_nhung_tieu_cuc.txt - Anti-corruption materials

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Ollama team for local LLM inference
- ChromaDB for vector database solution
- FastAPI for the excellent web framework
