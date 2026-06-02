"""
embedding_service.py
Handles all embedding operations:
- Batch embedding with Gemini
- Cosine similarity via IndexFlatIP + L2 normalization
- Metadata-linked FAISS index building
"""

import uuid
import numpy as np
import faiss
from datetime import datetime

EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_BATCH_SIZE = 100


def _embed_batch(client, texts: list[str]) -> list[list[float]]:
    """Embed a single batch (≤100 items) using Gemini."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
    return [e.values for e in response.embeddings]


def embed_texts(client, texts: list[str]) -> np.ndarray:
    """
    Embed any number of texts, batching automatically.
    Returns float32 numpy array shape (N, D), L2-normalized for cosine similarity.
    """
    if not texts:
        raise ValueError("No texts provided for embedding.")

    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i: i + EMBED_BATCH_SIZE]
        try:
            all_embeddings.extend(_embed_batch(client, batch))
        except Exception as e:
            raise RuntimeError(
                f"Embedding failed at batch {i // EMBED_BATCH_SIZE + 1}: {e}"
            ) from e

    matrix = np.array(all_embeddings).astype("float32")
    # Normalize for cosine similarity (IndexFlatIP on normalized = cosine)
    faiss.normalize_L2(matrix)
    return matrix


def embed_query(client, query: str) -> np.ndarray:
    """
    Embed a single query string.
    Returns float32 numpy array shape (1, D), L2-normalized.
    """
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[query],
        )
    except Exception as e:
        raise RuntimeError(f"Query embedding failed: {e}") from e

    vector = np.array([response.embeddings[0].values]).astype("float32")
    faiss.normalize_L2(vector)
    return vector


def build_index_with_metadata(
    client,
    chunks: list[str],
    source_file: str,
    page_numbers: list[int],
) -> tuple[faiss.IndexFlatIP, list[dict]]:
    """
    Build a cosine-similarity FAISS index from text chunks.
    Also builds a metadata list aligned 1-to-1 with FAISS vectors.

    Returns:
        index    — faiss.IndexFlatIP (cosine similarity)
        metadata — list of dicts with chunk_id, text, source_file, page_number, created_at
    """
    if not chunks:
        raise ValueError("No chunks provided.")

    embeddings = embed_texts(client, chunks)

    # Build cosine index (Inner Product on normalized vectors = cosine)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    now = datetime.utcnow().isoformat()
    metadata = [
        {
            "chunk_id": str(uuid.uuid4()),
            "text": chunk,
            "source_file": source_file,
            "page_number": page_numbers[i] if i < len(page_numbers) else 0,
            "created_at": now,
        }
        for i, chunk in enumerate(chunks)
    ]

    return index, metadata
