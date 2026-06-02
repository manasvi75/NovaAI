# Nova AI — Multimodal RAG Assistant

Powered by Gemini 2.5 Flash | Streamlit | FAISS | Hybrid Search

## Features

| Feature | Status |
|---|---|
| PDF upload + indexing | ✅ |
| OCR fallback (scanned PDFs) | ✅ requires `pytesseract` + `poppler` |
| Multi-PDF knowledge base | ✅ |
| Image upload + Gemini Vision | ✅ |
| Image knowledge retrieval | ✅ |
| Voice input (Whisper) | ✅ requires `faster-whisper` |
| Cosine similarity search | ✅ |
| Hybrid search (BM25 + semantic) | ✅ |
| Source citations with page numbers | ✅ |
| Conversation memory | ✅ |
| Persistent knowledge base | ✅ |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. OCR support (for scanned PDFs)
```bash
# macOS
brew install tesseract poppler

# Ubuntu / Debian
sudo apt install tesseract-ocr poppler-utils

# Windows — install from:
# https://github.com/UB-Mannheim/tesseract/wiki
# https://github.com/oschwartz10612/poppler-windows
```

### 3. Voice input (optional)
```bash
pip install faster-whisper
```

### 4. Add your Gemini API key
Edit `.env`:
```
GEMINI_API_KEY=your_key_here
```
Get a key at: https://aistudio.google.com/app/apikey

### 5. Run
```bash
streamlit run app.py
```

## Project Structure

```
Nova_AI/
├── app.py                        # Main Streamlit app
├── requirements.txt
├── .env                          # Your API key (never commit)
├── database/
│   └── db.py                     # SQLite — sessions + messages + context window
├── services/
│   ├── embedding_service.py      # Gemini embeddings + cosine FAISS index builder
│   ├── storage_service.py        # Persistent knowledge base (index.faiss + metadata.json)
│   ├── pdf_service.py            # PDF extraction + OCR fallback + chunking
│   ├── image_service.py          # Gemini Vision analysis + image summarization
│   ├── voice_service.py          # Whisper speech-to-text
│   ├── rag_service.py            # Hybrid BM25+semantic search + citations
│   └── gemini_service.py         # Streaming responses + multimodal generation
└── storage/
    ├── index.faiss               # Persistent FAISS knowledge base
    └── metadata.json             # Chunk metadata (source, page, timestamp)
```

## RAG Pipeline

```
User Query
    ↓
Embed query (Gemini + L2 normalize)
    ↓
Hybrid Retrieval
  ├─ Cosine Semantic Search (FAISS IndexFlatIP)
  └─ BM25 Keyword Search
    ↓
Merge + Rerank (weighted score)
    ↓
Build context + citations
    ↓
Gemini 2.5 Flash (streaming)
    ↓
Answer + Sources (file + page)
```
