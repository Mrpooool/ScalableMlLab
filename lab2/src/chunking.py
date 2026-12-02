"""Chunking strategies for Lab 2 Task 1.

All chunkers map a document string to a list of `(start, end)` character spans
such that `text[start:end]` is the chunk text and all non-whitespace characters
are covered.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable


_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def chunk_paragraphs(text: str) -> list[tuple[int, int]]:
    """One chunk per paragraph (paragraphs are separated by blank lines)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"\n\s*\n", text):
        if text[start:match.start()].strip():
            spans.append((start, match.start()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Rough rule-based sentence splitter returning `(start, end)` spans."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENT_BOUNDARY.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_sentences(
    text: str,
    n_sentences: int = 3,
    overlap: int = 1,
) -> list[tuple[int, int]]:
    """Group consecutive sentences into chunks with sentence-level overlap.

    Consecutive chunks share `overlap` sentences. A trailing chunk that would
    be fully contained in the previous chunk is omitted.
    """
    if n_sentences < 1:
        raise ValueError(f"n_sentences must be >= 1, got {n_sentences}")
    if overlap < 0 or overlap >= n_sentences:
        raise ValueError(f"overlap must satisfy 0 <= overlap < n_sentences, got {overlap} / {n_sentences}")

    sents = sentence_spans(text)
    if not sents:
        return []

    step = n_sentences - overlap
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(sents):
        end_idx = min(i + n_sentences, len(sents)) - 1
        s = sents[i][0]
        e = sents[end_idx][1]
        if spans and e <= spans[-1][1]:
            break
        spans.append((s, e))
        if end_idx == len(sents) - 1:
            break
        i += step
    return spans


def chunk_fixed(
    text: str,
    size: int = 1000,
    overlap: int = 200,
) -> list[tuple[int, int]]:
    """Split text into ~`size`-character windows sharing ~`overlap` characters.

    Prefers whitespace boundaries so words are not split in half (falling back
    to a hard cut only when a single contiguous token exceeds `size` chars),
    and guarantees strict forward progress with full non-whitespace coverage.
    """
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    if overlap < 0 or overlap >= size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < size, got {overlap} / {size}")

    n = len(text)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n and text[start].isspace():
        start += 1

    while start < n:
        target_end = min(start + size, n)
        if target_end == n:
            end = n
        elif text[target_end].isspace() or text[target_end - 1].isspace():
            end = target_end
        else:
            ws = target_end - 1
            while ws > start and not text[ws].isspace():
                ws -= 1
            end = ws if ws > start else target_end

        clean_end = end
        while clean_end > start and text[clean_end - 1].isspace():
            clean_end -= 1

        if clean_end > start and (not spans or clean_end > spans[-1][1]):
            spans.append((start, clean_end))

        if end >= n:
            break

        if overlap == 0:
            next_start = end
        else:
            cand = max(start + 1, end - overlap)
            if cand < end and not text[cand - 1].isspace() and not text[cand].isspace():
                # Advance to the next word start within [cand, end) so we don't start mid-word.
                fwd = cand
                while fwd < end and not text[fwd].isspace():
                    fwd += 1
                while fwd < end and text[fwd].isspace():
                    fwd += 1
                if fwd < end:
                    cand = fwd
                else:
                    # Single word spans [word_start, end): back up to word_start if it still makes progress.
                    bwd = cand
                    while bwd > start and not text[bwd - 1].isspace():
                        bwd -= 1
                    cand = bwd if bwd > start else max(start + 1, end - overlap)
            next_start = cand

        while next_start < n and text[next_start].isspace():
            next_start += 1

        if next_start <= start:
            next_start = end
            while next_start < n and text[next_start].isspace():
                next_start += 1
            if next_start <= start:
                next_start = start + 1

        start = next_start

    return spans


CHUNKERS: dict[str, Callable[[str], list[tuple[int, int]]]] = {
    "paragraph": chunk_paragraphs,
    "sent1": lambda t: chunk_sentences(t, 1, 0),
    "sent3_ov1": lambda t: chunk_sentences(t, 3, 1),
    "char300_ov50": lambda t: chunk_fixed(t, 300, 50),
    "char1000_ov0": lambda t: chunk_fixed(t, 1000, 0),
    "char1000_ov200": lambda t: chunk_fixed(t, 1000, 200),
}


def check_chunker(fn: Callable[[str], list[tuple[int, int]]], text: str) -> None:
    """Validate that `fn(text)` produces valid spans covering all non-space characters."""
    spans = fn(text)
    assert spans and all(0 <= s < e <= len(text) for s, e in spans), "invalid spans"
    covered = bytearray(len(text))
    for s, e in spans:
        covered[s:e] = b"\x01" * (e - s)
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not missing, f"{len(missing)} non-space chars not covered, e.g. at {missing[:5]}"


def summarize_chunkers(
    corpora: dict[str, Iterable[object]],
    chunkers: dict[str, Callable[[str], list[tuple[int, int]]]] = CHUNKERS,
) -> list[dict[str, float | int | str]]:
    """Compute chunk count, mean chars, and p95 chars for each dataset and chunker."""
    rows: list[dict[str, float | int | str]] = []
    for ds_name, docs in corpora.items():
        docs_list = list(docs)
        for name, fn in chunkers.items():
            lens = sorted(e - s for d in docs_list for s, e in fn(d.text))
            if not lens:
                mean_chars = 0.0
                p95_chars = 0.0
            else:
                mean_chars = sum(lens) / len(lens)
                idx = 0.95 * (len(lens) - 1)
                lo = int(idx)
                hi = min(lo + 1, len(lens) - 1)
                frac = idx - lo
                p95_chars = lens[lo] * (1.0 - frac) + lens[hi] * frac
            rows.append(
                {
                    "dataset": ds_name,
                    "chunker": name,
                    "n_chunks": len(lens),
                    "mean_chars": round(mean_chars, 2),
                    "p95_chars": round(p95_chars, 2),
                }
            )
    return rows
