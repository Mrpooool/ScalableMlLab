"""Dense and lexical retrieval variants for Lab 2 Task 4."""

import re
from collections import defaultdict
from heapq import nsmallest

from .indexing import dense_retrieve, expand_with_neighbors


def make_dense_retriever(index, k, window=0):
    def retrieve(questions):
        hits = dense_retrieve(index, [q.question for q in questions], k)
        if window:
            hits = [expand_with_neighbors(index, row, window) for row in hits]
        return hits

    return retrieve


def rerank(queries, candidates, k, reranker):
    """Score every candidate pair in one cross-encoder call."""
    pairs = [
        (query, f"{chunk['title']}\n{chunk['text']}")
        for query, hits in zip(queries, candidates, strict=True)
        for chunk in hits
    ]
    scores = iter(reranker.predict(pairs, show_progress_bar=False)) if pairs else iter(())
    reranked = []
    for hits in candidates:
        scored = [dict(chunk, score=float(next(scores))) for chunk in hits]
        reranked.append(sorted(scored, key=lambda chunk: chunk["score"], reverse=True)[:k])
    return reranked


def make_rerank_retriever(index, k, reranker, candidate_k=25):
    def retrieve(questions):
        queries = [q.question for q in questions]
        candidates = dense_retrieve(index, queries, max(k, candidate_k))
        return rerank(queries, candidates, k, reranker)

    return retrieve


REWRITE_PROMPT = """Rewrite the question below as a concise search query for a Wikipedia search engine.
Keep all names, dates and key terms; drop filler words. Output only the query.

Question: {question}
Search query:"""


def clean_line(text):
    line = next((line for line in text.splitlines() if line.strip()), "")
    line = re.sub(r"^\s*(search query|query)\s*:\s*", "", line, flags=re.I)
    return line.strip().strip('"').strip()


def rewrite_queries(questions, chat_fn):
    if not questions:
        return []
    prompts = [REWRITE_PROMPT.format(question=q.question) for q in questions]
    replies = chat_fn(prompts, max_tokens=48)
    return [clean_line(reply) or q.question for q, reply in zip(questions, replies, strict=True)]


def make_rewrite_retriever(index, k, chat_fn):
    def retrieve(questions):
        return dense_retrieve(index, rewrite_queries(questions, chat_fn), k)

    return retrieve


def rrf(rankings, k, c=60):
    """Fuse ranked lists without comparing raw scores between retrievers."""
    chunks = {}
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, chunk in enumerate(ranking, start=1):
            chunk_id = chunk["id"]
            if chunk_id not in seen:
                seen.add(chunk_id)
                chunks.setdefault(chunk_id, chunk)
                scores[chunk_id] += 1 / (c + rank)
    top_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [dict(chunks[chunk_id], score=scores[chunk_id]) for chunk_id in top_ids]


def bm25_tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """Index the exact chunks used by dense retrieval, including their titles."""

    def __init__(self, index):
        from rank_bm25 import BM25Okapi

        self.chunks = index.chunks
        tokens = [bm25_tokenize(f"{c['title']} {c['text']}") for c in self.chunks]
        self.model = BM25Okapi(tokens) if any(tokens) else None

    def retrieve(self, queries, k):
        if self.model is None or k <= 0:
            return [[] for _ in queries]
        results = []
        for query in queries:
            scores = self.model.get_scores(bm25_tokenize(query))
            positions = nsmallest(k, range(len(self.chunks)), key=lambda i: (-scores[i], i))
            results.append([dict(self.chunks[i], score=float(scores[i])) for i in positions])
        return results


def make_hybrid_retriever(index, bm25, k, candidate_k=25):
    def retrieve(questions):
        queries = [q.question for q in questions]
        depth = max(k, candidate_k)
        dense_hits = dense_retrieve(index, queries, depth)
        lexical_hits = bm25.retrieve(queries, depth)
        return [rrf([d, b], k) for d, b in zip(dense_hits, lexical_hits, strict=True)]

    return retrieve
