"""Retrieval evaluation metrics matching official Lab 2 Cell 16."""

from __future__ import annotations

from typing import Any, Sequence


KS = (1, 3, 5, 10, 20)


def span_hit(chunk: dict[str, Any], span: tuple[str, int, int]) -> bool:
    """Return True if `chunk` overlaps gold character `span = (doc_id, start, end)`."""
    doc_id, s, e = span
    return chunk["doc_id"] == doc_id and chunk["start"] < e and chunk["end"] > s


def groups_hit(q: Any, chunks: Sequence[dict[str, Any]]) -> list[bool]:
    """Return one boolean per evidence group indicating whether any chunk hits it."""
    return [any(span_hit(c, sp) for c in chunks for sp in group) for group in q.gold]


def retrieval_metrics(
    questions: Sequence[Any],
    retrieved: Sequence[Sequence[dict[str, Any]]],
    ks: Sequence[int] = KS,
) -> dict[str, float]:
    """Compute recall@k, all@k, MRR, and ctx_chars@5 averaged over `questions`."""
    if not questions:
        return {}

    sums: dict[str, float] = {}
    for q, hits in zip(questions, retrieved):
        row: dict[str, float] = {}
        for k in ks:
            g = groups_hit(q, hits[:k])
            row[f"recall@{k}"] = sum(g) / len(g) if g else 0.0
            row[f"all@{k}"] = float(all(g))
        row["mrr"] = next(
            (
                1.0 / rank
                for rank, c in enumerate(hits, 1)
                if any(span_hit(c, sp) for grp in q.gold for sp in grp)
            ),
            0.0,
        )
        row["ctx_chars@5"] = float(sum(len(c["text"]) for c in hits[:5]))
        for key, val in row.items():
            sums[key] = sums.get(key, 0.0) + val

    n = len(questions)
    return {key: val / n for key, val in sums.items()}
