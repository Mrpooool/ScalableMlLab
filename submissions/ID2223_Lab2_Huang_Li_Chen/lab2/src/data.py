"""Dataset structures and official SQuAD / HotpotQA loaders for Lab 2."""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass
from typing import Any


SEED = 42
N_SQUAD_QUESTIONS = 300
N_HOTPOT_POOL = 500
N_HOTPOT_QUESTIONS = 200
WHOLE_DOC = 10**9

FULL_TEST_SIZE = {
    "squad": 10570,
    "hotpot": 7405,
}


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


@dataclass
class Question:
    qid: str
    question: str
    answers: list[str]
    gold: list[list[tuple[str, int, int]]]
    evidence: list[tuple[str, int, int]]
    dataset: str
    qtype: str = ""


def load_squad(
    n_questions: int = N_SQUAD_QUESTIONS,
    seed: int = SEED,
) -> tuple[list[Doc], list[Question]]:
    """Load official SQuAD v1.1 dev corpus (48 articles) and sampled questions."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="validation")
    articles: collections.OrderedDict[str, list[str]] = collections.OrderedDict()
    for title, ctx in zip(ds["title"], ds["context"]):
        paras = articles.setdefault(title, [])
        if not paras or paras[-1] != ctx:
            if ctx not in paras:
                paras.append(ctx)

    docs: list[Doc] = []
    para_pos: dict[str, tuple[str, int]] = {}
    for i, (title, paras) in enumerate(articles.items()):
        doc_id, text = f"squad-{i}", ""
        for p in paras:
            if text:
                text += "\n\n"
            para_pos[p] = (doc_id, len(text))
            text += p
        docs.append(Doc(doc_id, title.replace("_", " "), text))

    questions: list[Question] = []
    for i in random.Random(seed).sample(range(len(ds)), n_questions):
        ex = ds[i]
        doc_id, off = para_pos[ex["context"]]
        spans = sorted(
            {
                (doc_id, off + s, off + s + len(a))
                for s, a in zip(ex["answers"]["answer_start"], ex["answers"]["text"])
            }
        )
        questions.append(
            Question(
                ex["id"],
                ex["question"],
                list(dict.fromkeys(ex["answers"]["text"])),
                gold=[spans],
                evidence=[(doc_id, off, off + len(ex["context"]))],
                dataset="squad",
            )
        )
    return docs, questions


def load_hotpot(
    n_pool: int = N_HOTPOT_POOL,
    n_questions: int = N_HOTPOT_QUESTIONS,
    seed: int = SEED,
) -> tuple[list[Doc], list[Question]]:
    """Load official HotpotQA distractor dev pool and sampled multi-hop questions."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    docs: list[Doc] = []
    title2id: dict[str, str] = {}
    questions: list[Question] = []

    for j, i in enumerate(random.Random(seed).sample(range(len(ds)), n_pool)):
        ex = ds[i]
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title not in title2id:
                title2id[title] = f"hotpot-{len(docs)}"
                docs.append(Doc(title2id[title], title, "".join(sents).strip()))
        if j < n_questions:
            gold_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
            spans = [(title2id[t], 0, WHOLE_DOC) for t in gold_titles]
            questions.append(
                Question(
                    ex["id"],
                    ex["question"],
                    [ex["answer"]],
                    gold=[[s] for s in spans],
                    evidence=spans,
                    dataset="hotpot",
                    qtype=ex["type"],
                )
            )
    return docs, questions


def load_corpora_and_eval_sets(
    n_squad: int = N_SQUAD_QUESTIONS,
    n_hotpot_pool: int = N_HOTPOT_POOL,
    n_hotpot_questions: int = N_HOTPOT_QUESTIONS,
    seed: int = SEED,
) -> tuple[dict[str, list[Doc]], dict[str, list[Question]], dict[str, Doc]]:
    """Load both datasets and return `(CORPORA, EVAL_SETS, DOCS)`."""
    squad_docs, squad_qs = load_squad(n_squad, seed=seed)
    hotpot_docs, hotpot_qs = load_hotpot(n_hotpot_pool, n_hotpot_questions, seed=seed)
    corpora = {"squad": squad_docs, "hotpot": hotpot_docs}
    eval_sets = {"squad": squad_qs, "hotpot": hotpot_qs}
    docs_by_id = {d.doc_id: d for docs in corpora.values() for d in docs}
    return corpora, eval_sets, docs_by_id


def gold_text(q: Question, docs_by_id: dict[str, Doc], max_chars: int = 300) -> str:
    """Format gold evidence snippets for inspection."""
    out: list[str] = []
    for doc_id, s, e in q.evidence:
        d = docs_by_id[doc_id]
        out.append(f"  [{d.title}] {d.text[s:min(e, len(d.text))][:max_chars]}...")
    return "\n".join(out)
