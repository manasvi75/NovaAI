"""
storage_service.py
Handles all persistence for the knowledge base:
- FAISS index (binary)
- Metadata (JSON)
- Supports merging multiple documents into one index
"""

import os
import json
import faiss
import numpy as np

STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")
INDEX_PATH   = os.path.join(STORAGE_DIR, "index.faiss")
META_PATH    = os.path.join(STORAGE_DIR, "metadata.json")


def _ensure_dir():
    os.makedirs(STORAGE_DIR, exist_ok=True)


def save_knowledge_base(index: faiss.IndexFlatIP, metadata: list[dict]):
    """Persist the full knowledge base (index + metadata) to disk."""
    _ensure_dir()
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_knowledge_base() -> tuple[faiss.IndexFlatIP | None, list[dict]]:
    """
    Load knowledge base from disk.
    Returns (index, metadata) or (None, []) if nothing is saved yet.
    """
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        return None, []
    try:
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return index, metadata
    except Exception as e:
        print(f"[storage_service] Failed to load knowledge base: {e}")
        return None, []


def merge_into_knowledge_base(
    new_index: faiss.IndexFlatIP,
    new_metadata: list[dict],
):
    """
    Merge a new document's index+metadata into the existing knowledge base.
    If no knowledge base exists yet, creates one from the new data.
    Saves after merging.
    """
    existing_index, existing_metadata = load_knowledge_base()

    if existing_index is None or existing_index.ntotal == 0:
        # First document — just save as-is
        save_knowledge_base(new_index, new_metadata)
        return

    # Extract vectors from new index
    dim = new_index.d
    new_vectors = np.zeros((new_index.ntotal, dim), dtype="float32")
    new_index.reconstruct_n(0, new_index.ntotal, new_vectors)

    # Merge into existing
    existing_index.add(new_vectors)
    merged_metadata = existing_metadata + new_metadata
    save_knowledge_base(existing_index, merged_metadata)


def remove_document_from_knowledge_base(source_file: str):
    """
    Remove all chunks belonging to a specific source file.
    Rebuilds the index from remaining chunks (FAISS doesn't support deletion natively).
    """
    existing_index, existing_metadata = load_knowledge_base()
    if not existing_metadata:
        return

    # Filter out the document
    keep_indices = [
        i for i, m in enumerate(existing_metadata)
        if m.get("source_file") != source_file
    ]

    if not keep_indices:
        # Nothing left
        if os.path.exists(INDEX_PATH):
            os.remove(INDEX_PATH)
        if os.path.exists(META_PATH):
            os.remove(META_PATH)
        return

    # Reconstruct kept vectors
    dim = existing_index.d
    all_vectors = np.zeros((existing_index.ntotal, dim), dtype="float32")
    existing_index.reconstruct_n(0, existing_index.ntotal, all_vectors)

    kept_vectors = all_vectors[keep_indices]
    kept_metadata = [existing_metadata[i] for i in keep_indices]

    new_index = faiss.IndexFlatIP(dim)
    new_index.add(kept_vectors)
    save_knowledge_base(new_index, kept_metadata)


def list_indexed_files() -> list[str]:
    """Return list of unique source files currently in the knowledge base."""
    _, metadata = load_knowledge_base()
    seen = []
    for m in metadata:
        name = m.get("source_file", "")
        if name and name not in seen:
            seen.append(name)
    return seen
