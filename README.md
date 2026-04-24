# RAG App

A Retrieval-Augmented Generation (RAG) API that lets you upload a PDF and ask questions about its content. Built with FastAPI, LangChain, FAISS, and Claude.

## How it works

1. Upload a PDF via the `/upload` endpoint
2. The PDF is split into chunks, embedded using HuggingFace (`all-MiniLM-L6-v2`), and stored in a FAISS vector store
3. Ask questions via the `/ask` endpoint — the top 3 relevant chunks are retrieved and passed to Claude (`claude-haiku-4-5`) to generate an answer

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/AkashJadhav-github/rag-app.git
   cd rag-app
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install fastapi uvicorn python-dotenv langchain langchain-community langchain-anthropic faiss-cpu sentence-transformers pypdf
   ```

4. **Set up environment variables**

   Create a `.env` file in the root directory:
   ```
   ANTHROPIC_API_KEY=your_api_key_here
   ```

## Running the app

```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`.

## API Endpoints

### `POST /upload`
Upload a PDF file to process.

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{ "message": "File processed successfully" }
```

### `GET /ask`
Ask a question about the uploaded document.

```bash
curl "http://localhost:8000/ask?q=What is this document about?"
```

**Response:**
```json
{
  "answer": "...",
  "sources": ["...chunk 1...", "...chunk 2...", "...chunk 3..."]
}
```

## Tech Stack

- **FastAPI** — API framework
- **LangChain** — RAG pipeline
- **FAISS** — vector store for similarity search
- **HuggingFace Embeddings** — `all-MiniLM-L6-v2` for text embeddings
- **Claude (Anthropic)** — LLM for answer generation
