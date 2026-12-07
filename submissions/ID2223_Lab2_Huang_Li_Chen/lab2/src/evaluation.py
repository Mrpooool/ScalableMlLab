"""Task 5 evaluation helpers: oracle contexts, long-context ablation, error analysis.

The functions here are pure Python (no torch/Chroma import at module level) so the
error-analysis logic can be unit tested locally; the retrieval-dependent pieces
accept the dense retriever as a callable and only fall back to
:func:`lab2.src.indexing.dense_retrieve` when a Chroma index is given.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


WHOLE_DOC = 10**9

ERROR_CATEGORIES = (
    "evaluation_artefact",
    "retrieval_error",
    "long_context_error",
    "reasoning_error",
)


def overlaps_gold(chunk: Mapping[str, Any], question: Any) -> bool:
    """True when `chunk` overlaps any gold evidence span of `question`."""
    for group in question.gold:
        for doc_id, start, end in group:
            if chunk["doc_id"] == doc_id and chunk["start"] < end and chunk["end"] > start:
                return True
    return False


def oracle_passages(question: Any, docs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the gold evidence passages of `question` as chunk dictionaries."""
    passages = []
    for doc_id, start, end in question.evidence:
        doc = docs[doc_id]
        stop = len(doc.text) if end >= WHOLE_DOC else min(end, len(doc.text))
        passages.append({
            "id": f"oracle::{doc_id}::{start}",
            "doc_id": doc_id,
            "title": doc.title,
            "chunk_idx": -1,
            "start": start,
            "end": stop,
            "text": doc.text[start:stop],
        })
    return passages


def _default_retriever(index: Any) -> Callable[[Sequence[str], int], list[list[dict[str, Any]]]]:
    from .indexing import dense_retrieve

    def retrieve(queries: Sequence[str], depth: int) -> list[list[dict[str, Any]]]:
        return dense_retrieve(index, list(queries), depth)

    return retrieve


def make_long_context_retriever(
    index: Any,
    oracle_fn: Callable[[Any], list[dict[str, Any]]],
    n_distractors: int,
    position: str,
    *,
    retrieve_fn: Callable[[Sequence[str], int], list[list[dict[str, Any]]]] | None = None,
    depth: int = 30,
) -> Callable[[Sequence[Any]], list[list[dict[str, Any]]]]:
    """Build a retriever that shows the gold passages plus `n_distractors` distractors.

    `position` places the gold passages at the "start", "middle" or "end" of the
    context to measure the reader's sensitivity to evidence position
    ("Lost in the Middle", Liu et al., 2023). Distractors are the highest ranked
    dense hits that do not overlap the gold evidence.
    """
    if position not in {"start", "middle", "end"}:
        raise ValueError(f"position must be start/middle/end, got {position!r}")
    if n_distractors < 0:
        raise ValueError(f"n_distractors must be >= 0, got {n_distractors}")
    retrieve = retrieve_fn or _default_retriever(index)

    def retrieve_contexts(questions: Sequence[Any]) -> list[list[dict[str, Any]]]:
        if not questions:
            return []
        queries = [q.question for q in questions]
        pools = retrieve(queries, depth)
        contexts = []
        for question, hits in zip(questions, pools, strict=True):
            gold = oracle_fn(question)
            distractors = []
            for hit in hits:
                if len(distractors) >= n_distractors:
                    break
                if overlaps_gold(hit, question):
                    continue
                distractors.append(hit)
            if position == "start":
                context = gold + distractors
            elif position == "end":
                context = distractors + gold
            else:
                split = len(distractors) // 2
                context = distractors[:split] + gold + distractors[split:]
            contexts.append(context)
        return contexts

    return retrieve_contexts


def classify_error(row: Any, oracle_acc: float | None = None) -> str:
    """Classify one incorrect answer row into a Task 5.2 error category.

    * `evaluation_artefact` — the prediction is right but phrased differently.
    * `retrieval_error` — the evidence was not among the retrieved chunks.
    * `long_context_error` — the evidence was retrieved but the reader answered
      it correctly with less context (oracle), i.e. extra context hurt.
    * `reasoning_error` — the evidence was retrieved and the reader still failed.
    """
    if getattr(row, "acc", 0):
        return "correct"
    if float(getattr(row, "f1", 0.0)) >= 0.5:
        return "evaluation_artefact"
    if float(getattr(row, "ret_all", 1.0) or 0.0) == 0.0:
        return "retrieval_error"
    if oracle_acc is not None and float(oracle_acc) == 1.0:
        return "long_context_error"
    return "reasoning_error"


def collect_error_cases(
    rows: Iterable[Any],
    questions_by_id: Mapping[str, Any],
    oracle_acc_by_qid: Mapping[str, float] | None = None,
    *,
    max_cases: int | None = None,
) -> list[dict[str, Any]]:
    """Turn incorrect answer rows into structured, report-ready error cases."""
    oracle_acc_by_qid = oracle_acc_by_qid or {}
    cases: list[dict[str, Any]] = []
    for row in rows:
        if float(getattr(row, "acc", 0.0)):
            continue
        question = questions_by_id[row.qid]
        oracle_acc = oracle_acc_by_qid.get(row.qid)
        category = classify_error(row, oracle_acc)
        contexts = list(getattr(row, "contexts", []) or [])
        gold_positions = [i for i, c in enumerate(contexts) if overlaps_gold(c, question)]
        cases.append({
            "qid": row.qid,
            "question": row.question,
            "gold_answers": list(row.gold),
            "prediction": row.pred,
            "category": category,
            "em": float(getattr(row, "em", 0.0)),
            "f1": float(getattr(row, "f1", 0.0)),
            "ret_all_gold": float(getattr(row, "ret_all", float("nan"))),
            "ret_recall": float(getattr(row, "ret_recall", float("nan"))),
            "oracle_acc": oracle_acc,
            "n_ctx": len(contexts),
            "gold_chunk_positions": gold_positions,
            "extra_context_chunks": max(0, len(contexts) - len(gold_positions)),
            "contexts": [
                {
                    "title": c["title"],
                    "is_gold": overlaps_gold(c, question),
                    "text": c["text"][:400],
                }
                for c in contexts
            ],
        })
        if max_cases is not None and len(cases) >= max_cases:
            break
    return cases


def estimate_error_mix(summary_row: Mapping[str, Any]) -> dict[str, float]:
    """Estimate the retrieval / reader split of the errors from conditional accuracies.

    Uses the Task 5.1 columns: `ret all-gold` (probability that the evidence was
    found), `Acc | all-gold hit` and `Acc | miss`. The estimated shares are
    approximate: they treat the conditional accuracies as if they applied to
    every question with that retrieval outcome.
    """
    ret_all = float(summary_row["ret all-gold"])
    acc_hit = float(summary_row["Acc | all-gold hit"])
    acc_miss = float(summary_row["Acc | miss"])
    p_miss = 1.0 - ret_all
    err_miss = p_miss * (1.0 - acc_miss)
    err_hit = ret_all * (1.0 - acc_hit)
    total = err_miss + err_hit
    if total <= 0:
        return {"retrieval_share": 0.0, "reader_share": 0.0, "total_error_rate": 0.0}
    return {
        "retrieval_share": err_miss / total,
        "reader_share": err_hit / total,
        "total_error_rate": total,
    }


def export_error_cases(path: str | Path, cases: Sequence[Mapping[str, Any]]) -> Path:
    """Write error cases to `path` as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(cases), indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def error_mix_counts(cases: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count the error categories present in `cases`."""
    counts = {category: 0 for category in ERROR_CATEGORIES}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    return counts
