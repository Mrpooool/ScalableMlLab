"""Embeddings, Chroma vector indexing, dense retrieval, and neighbour expansion (Tasks 2-3)."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable


EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "e5-small": "intfloat/e5-small-v2",
}


class Embedder:
    """Sentence-transformers wrapper with model-specific query/passage prefixes."""

    QUERY_PREFIX = {
        "intfloat/e5-small-v2": "query: ",
        "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    }
    DOC_PREFIX = {
        "intfloat/e5-small-v2": "passage: ",
    }

    def __init__(self, name: str, device: str | None = None, use_prefix: bool = True):
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.use_prefix = use_prefix
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(name, device=self.device)

    def _encode(self, texts: list[str], prefix: str, batch_size: int = 128):
        prefixed = [prefix + t for t in texts] if prefix else texts
        return self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 5000,
        )

    def embed_docs(self, texts: list[str]):
        prefix = self.DOC_PREFIX.get(self.name, "") if self.use_prefix else ""
        return self._encode(texts, prefix)

    def embed_queries(self, texts: list[str]):
        prefix = self.QUERY_PREFIX.get(self.name, "") if self.use_prefix else ""
        return self._encode(texts, prefix)


_EMBEDDERS: dict[tuple[str, bool], Embedder] = {}


def get_embedder(key: str, device: str | None = None, use_prefix: bool = True) -> Embedder:
    """Return a cached `Embedder` for model `key` and prefix mode."""
    cache_key = (key, use_prefix)
    if cache_key not in _EMBEDDERS:
        _EMBEDDERS[cache_key] = Embedder(EMBEDDING_MODELS[key], device=device, use_prefix=use_prefix)
    return _EMBEDDERS[cache_key]


def release_embedders(keep_keys: set[str] | None = None) -> None:
    """Drop unused cached embedders and free CUDA memory (important on Colab T4 before vLLM)."""
    keep = keep_keys or set()
    to_drop = [k for k in _EMBEDDERS if k[0] not in keep or not k[1]]
    for k in to_drop:
        del _EMBEDDERS[k]
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@dataclass
class Index:
    name: str
    collection: Any
    chunks: list[dict[str, Any]]
    by_id: dict[str, dict[str, Any]]
    embedder: Any
    docs: dict[str, Any]
    build_seconds: float = 0.0
    _chunks_by_doc: dict[str, list[dict[str, Any]]] = field(default_factory=dict, repr=False)

    def chunks_for_doc(self, doc_id: str) -> list[dict[str, Any]]:
        """Return chunks belonging to `doc_id`, ordered by `chunk_idx`."""
        if not self._chunks_by_doc:
            grouped: dict[str, list[dict[str, Any]]] = {}
            for chunk in self.chunks:
                grouped.setdefault(chunk["doc_id"], []).append(chunk)
            for doc_chunks in grouped.values():
                doc_chunks.sort(key=lambda c: c["chunk_idx"])
            self._chunks_by_doc = grouped
        return self._chunks_by_doc.get(doc_id, [])


def _to_embedding_list(arr: Any) -> list[list[float]]:
    if hasattr(arr, "tolist"):
        return arr.tolist()
    return [list(row) for row in arr]


def build_index(
    name: str,
    docs: list[Any],
    chunker: Callable[[str], list[tuple[int, int]]],
    embedder: Any,
    add_title: bool = True,
    chroma_client: Any = None,
    batch_size: int = 2000,
) -> Index:
    """Chunk `docs`, embed chunks, and store them in a fresh cosine Chroma collection."""
    if chroma_client is None:
        raise ValueError("chroma_client must be provided (e.g., chromadb.PersistentClient(path=CHROMA_DIR))")

    t0 = time.perf_counter()

    chunks: list[dict[str, Any]] = []
    embed_texts: list[str] = []
    docs_by_id: dict[str, Any] = {}

    for doc in docs:
        docs_by_id[doc.doc_id] = doc
        spans = chunker(doc.text)
        for chunk_idx, (s, e) in enumerate(spans):
            chunk_text = doc.text[s:e]
            chunk = {
                "id": f"{doc.doc_id}::{chunk_idx}",
                "doc_id": doc.doc_id,
                "title": doc.title,
                "chunk_idx": chunk_idx,
                "start": int(s),
                "end": int(e),
                "text": chunk_text,
            }
            chunks.append(chunk)
            embed_texts.append(f"{doc.title}\n{chunk_text}" if add_title else chunk_text)

    embeddings = embedder.embed_docs(embed_texts) if chunks else []

    try:
        chroma_client.delete_collection(name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_embs = _to_embedding_list(embeddings[i : i + batch_size])
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=batch_embs,
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "chunk_idx": c["chunk_idx"],
                    "start": c["start"],
                    "end": c["end"],
                }
                for c in batch
            ],
        )

    by_id = {c["id"]: c for c in chunks}
    build_seconds = time.perf_counter() - t0
    return Index(
        name=name,
        collection=collection,
        chunks=chunks,
        by_id=by_id,
        embedder=embedder,
        docs=docs_by_id,
        build_seconds=build_seconds,
    )


def dense_retrieve(
    index: Index,
    queries: list[str],
    k: int,
) -> list[list[dict[str, Any]]]:
    """Retrieve top-`k` chunks per query in one batched embed + Chroma query call."""
    if not queries:
        return []
    if k <= 0 or not index.chunks:
        return [[] for _ in queries]

    n_results = min(k, len(index.chunks))
    q_embs = _to_embedding_list(index.embedder.embed_queries(queries))
    res = index.collection.query(
        query_embeddings=q_embs,
        n_results=n_results,
        include=["distances"],
    )

    all_hits: list[list[dict[str, Any]]] = []
    for ids_i, dists_i in zip(res["ids"], res["distances"]):
        hits_i: list[dict[str, Any]] = []
        for cid, dist in zip(ids_i, dists_i):
            item = dict(index.by_id[cid])
            item["score"] = float(1.0 - dist)
            hits_i.append(item)
        all_hits.append(hits_i)
    return all_hits


def expand_with_neighbors(
    index: Index,
    hits: list[dict[str, Any]],
    window: int = 1,
) -> list[dict[str, Any]]:
    """Expand each hit to `[chunk_idx - window, chunk_idx + window]` and merge overlaps.

    Merges overlapping (or contiguous) expanded passages within the same document
    while preserving the rank order of the highest-ranked hit in each merged passage.
    """
    if not hits:
        return []
    if window <= 0:
        return [dict(h) for h in hits]

    per_doc: dict[str, list[tuple[int, int, int, float]]] = {}
    for rank, hit in enumerate(hits):
        doc_id = hit["doc_id"]
        doc_chunks = index.chunks_for_doc(doc_id)
        if not doc_chunks or hit.get("chunk_idx", -1) < 0:
            s, e = int(hit["start"]), int(hit["end"])
        else:
            idx = int(hit["chunk_idx"])
            lo = max(0, idx - window)
            hi = min(len(doc_chunks) - 1, idx + window)
            s = int(doc_chunks[lo]["start"])
            e = int(doc_chunks[hi]["end"])
        score = float(hit.get("score", 0.0))
        per_doc.setdefault(doc_id, []).append((s, e, rank, score))

    merged_all: list[tuple[int, str, int, int, float]] = []
    for doc_id, intervals in per_doc.items():
        intervals.sort(key=lambda x: (x[0], x[1]))
        cur_s, cur_e, best_rank, best_score = intervals[0]
        for s, e, rank, score in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
                best_rank = min(best_rank, rank)
                best_score = max(best_score, score)
            else:
                merged_all.append((best_rank, doc_id, cur_s, cur_e, best_score))
                cur_s, cur_e, best_rank, best_score = s, e, rank, score
        merged_all.append((best_rank, doc_id, cur_s, cur_e, best_score))

    merged_all.sort(key=lambda x: x[0])

    out: list[dict[str, Any]] = []
    for _, doc_id, s, e, best_score in merged_all:
        doc = index.docs[doc_id]
        out.append(
            {
                "id": f"{doc_id}::exp::{s}-{e}",
                "doc_id": doc_id,
                "title": doc.title,
                "chunk_idx": -1,
                "start": s,
                "end": e,
                "text": doc.text[s:e],
                "score": best_score,
            }
        )
    return out
