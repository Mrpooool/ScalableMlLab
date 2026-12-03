"""Batched iterative retrieval for HotpotQA (Task 6)."""

import re

from .retrieval import clean_line


FIRST_QUERY_PROMPT = """Question: {question}

Answering this question may require several facts from Wikipedia. Write a search query to find the FIRST fact you need.
Output only the query."""

HOP_PROMPT = """You are answering a multi-hop question step by step with a search engine.

Question: {question}

Notes so far:
{notes}

Newly retrieved passages:
{passages}

1. Update the notes: add the facts from the passages that help answer the question (be brief, keep earlier useful notes).
2. Write the next search query, for the information that is still missing.

Respond exactly in this format:
NOTES: <updated notes>
NEXT QUERY: <search query>"""

FINAL_PROMPT = """Answer the question using the notes and passages.

Question: {question}

Notes:
{notes}

Passages:
{passages}

Answer (short phrase only):"""


def parse_fields(text, fields):
    """Parse named LLM fields, allowing multiline values and Markdown headings."""
    names = "|".join(re.escape(field) for field in fields)
    pattern = rf"(?im)^[ \t*#]*({names})[ \t*]*:[ \t*]*"
    parts = re.split(pattern, text)
    return {parts[i].upper(): parts[i + 1].strip().strip("*").strip()
            for i in range(1, len(parts) - 1, 2)}


def add_unique(context, new):
    seen = {(c["doc_id"], c["start"], c["end"]) for c in context}
    for chunk in new:
        span = (chunk["doc_id"], chunk["start"], chunk["end"])
        if span not in seen:
            context.append(chunk)
            seen.add(span)


def iterative_rag_system(retrieve_texts, chat_fn, k=3, n_rounds=3, *,
                         format_context_fn, clean_answer_fn, system_prompt):
    """Return an answer function with one batched chat call per stage."""
    if k < 1 or n_rounds < 1:
        raise ValueError("k and n_rounds must both be positive")

    def answer(questions):
        if not questions:
            return [], [], []

        texts = [q.question for q in questions]
        notes = [""] * len(texts)
        contexts = [[] for _ in texts]
        traces = [[] for _ in texts]
        first = chat_fn([FIRST_QUERY_PROMPT.format(question=text) for text in texts], max_tokens=48)
        queries = [clean_line(reply) or text for text, reply in zip(texts, first, strict=True)]

        for round_number in range(1, n_rounds + 1):
            hits = retrieve_texts(queries, k)
            if len(hits) != len(texts):
                raise ValueError("retrieve_texts must return one list of hits per question")
            for context, row in zip(contexts, hits, strict=True):
                add_unique(context, row)

            next_queries = None
            if round_number < n_rounds:
                prompts = [HOP_PROMPT.format(question=text, notes=note, passages=format_context_fn(row))
                           for text, note, row in zip(texts, notes, hits, strict=True)]
                replies = chat_fn(prompts, max_tokens=128)
                updates = [parse_fields(reply, ("NOTES", "NEXT QUERY")) for reply in replies]
                notes = [update.get("NOTES") or old for update, old in zip(updates, notes, strict=True)]
                next_queries = [clean_line(update.get("NEXT QUERY", "")) or text
                                for update, text in zip(updates, texts, strict=True)]

            for i, row in enumerate(hits):
                traces[i].append({
                    "round": round_number,
                    "query": queries[i],
                    "retrieved_chunk_ids": [chunk["id"] for chunk in row],
                    "retrieved_titles": [chunk["title"] for chunk in row],
                    "notes": notes[i],
                })
            if next_queries is not None:
                queries = next_queries

        prompts = [FINAL_PROMPT.format(question=text, notes=note, passages=format_context_fn(context))
                   for text, note, context in zip(texts, notes, contexts, strict=True)]
        replies = chat_fn(prompts, system=system_prompt, max_tokens=32)
        predictions = [clean_answer_fn(reply) for _, reply in zip(texts, replies, strict=True)]
        return predictions, contexts, traces

    return answer
