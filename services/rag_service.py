"""
rag_service.py
Core RAG pipeline:
- Hybrid search: cosine semantic (FAISS) + keyword (BM25)
- Result merging and reranking
- Source citation extraction from metadata
- Final answer generation with Gemini

Fix: BM25 index is now cached per KB corpus fingerprint.
     It is only rebuilt when the knowledge base actually changes,
     not on every query.
"""

import math
import re
import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np
import faiss

from services.embedding_service import embed_query, EMBEDDING_MODEL

# ── BM25 keyword search ───────────────────────────────────────────────────────

class BM25:
    """Lightweight BM25 implementation — no external dependency."""

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.N = len(corpus)
        self.tokenized = [self._tokenize(doc) for doc in corpus]
        self.avgdl = sum(len(d) for d in self.tokenized) / max(self.N, 1)
        self.df: dict[str, int] = defaultdict(int)
        for doc in self.tokenized:
            for term in set(doc):
                self.df[term] += 1

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\b\w+\b', text.lower())

    def score(self, query: str, doc_idx: int) -> float:
        query_terms = self._tokenize(query)
        doc = self.tokenized[doc_idx]
        doc_len = len(doc)
        tf_map: dict[str, int] = defaultdict(int)
        for term in doc:
            tf_map[term] += 1

        score = 0.0
        for term in query_terms:
            if term not in self.df:
                continue
            tf = tf_map.get(term, 0)
            idf = math.log((self.N - self.df[term] + 0.5) / (self.df[term] + 0.5) + 1)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * numerator / denominator
        return score

    def get_top_k(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Returns [(doc_idx, score)] sorted descending."""
        scores = [(i, self.score(query, i)) for i in range(self.N)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# ── BM25 cache (rebuilt only when corpus changes) ────────────────────────────

_bm25_cache: dict[str, BM25] = {}   # fingerprint → BM25 instance

def _get_cached_bm25(texts: list[str]) -> BM25:
    """
    Return a cached BM25 for the given corpus.
    The cache key is a fast SHA-1 fingerprint of all text joined together.
    When the KB grows (new document indexed), the fingerprint changes and
    BM25 is rebuilt once; all subsequent queries reuse the cached object.
    """
    fingerprint = hashlib.sha1("\n".join(texts).encode()).hexdigest()
    if fingerprint not in _bm25_cache:
        _bm25_cache.clear()          # only keep the latest corpus
        _bm25_cache[fingerprint] = BM25(texts)
    return _bm25_cache[fingerprint]


# ── Hybrid search ─────────────────────────────────────────────────────────────

def hybrid_search(
    client,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
    query: str,
    k: int = 5,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> list[dict]:
    """
    Hybrid retrieval combining cosine semantic search + BM25 keyword search.
    Returns top-k metadata dicts (with added retrieval score), ranked by combined score.
    """
    if index is None or index.ntotal == 0 or not metadata:
        return []

    k = min(k, index.ntotal)
    texts = [m["text"] for m in metadata]

    # ── Semantic search (cosine via IndexFlatIP on normalized vectors) ──
    query_vec = embed_query(client, query)
    distances, indices = index.search(query_vec, k)

    semantic_scores: dict[int, float] = {}
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        if 0 <= idx < len(metadata):
            semantic_scores[idx] = float((dist + 1) / 2)

    # ── BM25 keyword search (cached — not rebuilt every query) ──
    bm25 = _get_cached_bm25(texts)
    bm25_results = bm25.get_top_k(query, k=k)

    # Normalize BM25 scores to [0, 1]
    max_bm25 = max((s for _, s in bm25_results), default=1.0) or 1.0
    keyword_scores: dict[int, float] = {
        idx: score / max_bm25 for idx, score in bm25_results
    }

    # ── Merge scores ──
    all_indices = set(semantic_scores) | set(keyword_scores)
    combined: list[tuple[int, float]] = []
    for idx in all_indices:
        sem = semantic_scores.get(idx, 0.0)
        kw  = keyword_scores.get(idx, 0.0)
        combined_score = semantic_weight * sem + keyword_weight * kw
        combined.append((idx, combined_score))

    combined.sort(key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in combined[:k]:
        entry = dict(metadata[idx])
        entry["retrieval_score"] = round(score, 4)
        results.append(entry)

    return results


# ── Context builder ───────────────────────────────────────────────────────────

def build_context_and_citations(retrieved: list[dict]) -> tuple[str, str]:
    """
    Build the context string and citation string from retrieved chunks.
    Returns:
        context   — text to inject into the system prompt
        citations — formatted source list for the answer footer
    """
    if not retrieved:
        return "", ""

    context_parts = []
    seen_sources: dict[str, list[int]] = defaultdict(list)

    for chunk in retrieved:
        text = chunk.get("text", "")
        source = chunk.get("source_file", "Unknown")
        page = chunk.get("page_number", 0)

        context_parts.append(
            f"[Source: {source}, Page {page}]\n{text}"
        )
        seen_sources[source].append(page)

    citation_lines = []
    for source, pages in seen_sources.items():
        unique_pages = sorted(set(pages))
        page_str = ", ".join(f"Page {p}" for p in unique_pages)
        citation_lines.append(f"- {source} ({page_str})")

    context = "\n\n---\n\n".join(context_parts)
    citations = "\n".join(citation_lines)
    return context, citations


# ── System prompt builder ─────────────────────────────────────────────────────

def build_rag_system_prompt(context: str, citations: str) -> str:
    """Build the full system instruction for Gemini with RAG context."""
    if not context.strip():
        return (
            "You are Nova, a friendly and capable multimodal AI assistant. "
            "You can answer from uploaded documents, images, and voice input. "
            "Provide clear, accurate, and helpful responses."
        )

    return f"""You are Nova, a knowledgeable multimodal AI assistant.

The user has uploaded documents/images. Below are the most relevant retrieved excerpts.

INSTRUCTIONS:
1. Answer based primarily on the retrieved excerpts below.
2. Each excerpt shows its source file and page number — use these for citations.
3. At the end of your answer, list sources under a "**Sources:**" heading.
4. If the excerpts don't contain the answer, say so and answer from general knowledge.
5. For comparison questions, synthesize information across multiple sources.
6. Be thorough, accurate, and cite page numbers when quoting or paraphrasing.

--- Retrieved Excerpts ---
{context}
--- End Excerpts ---

Citation reference (use these in your Sources section):
{citations}"""


# ── Query the full pipeline ───────────────────────────────────────────────────

def query_knowledge_base(
    client,
    index,
    metadata: list[dict],
    query: str,
    k: int = 5,
) -> tuple[str, str]:
    """
    Full RAG retrieval pipeline.
    Returns:
        system_prompt — ready to pass to Gemini
        citations     — formatted citations string for display
    """
    retrieved = hybrid_search(client, index, metadata, query, k=k)
    context, citations = build_context_and_citations(retrieved)
    system_prompt = build_rag_system_prompt(context, citations)
    return system_prompt, citations
