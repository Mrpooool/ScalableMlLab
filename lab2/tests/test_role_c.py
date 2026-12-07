"""Role C tests: Task 5 evaluation helpers and the notebook's Task 5 cells.

Two levels are covered:

* unit level -- ``lab2/src/evaluation.py`` (``overlaps_gold``, ``classify_error``,
  ``make_long_context_retriever``, ``estimate_error_mix``, ``error_mix_counts``);
* notebook level -- the role C cells 45/48/51/52/53 are executed against fake models
  and the exported artefacts must have the schema the report relies on.

The notebook cells keep an inline copy of the role C logic, so the notebook level
also acts as a drift guard: the inline ``classify_error`` / ``make_long_context_retriever``
must agree with ``lab2/src/evaluation.py``.
"""

import collections
import json
import os
import re
import string
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lab2.src import evaluation

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "ID2223_Lab_Session_3.ipynb"

# Notebook cells owned by role C (Task 5): latency + oracle, error analysis, oracle
# summary, long-context ablation and the artefact export.
ROLE_C_CELLS = (45, 48, 51, 52, 53)
# Notebook cells that provide the shared harness the role C cells build on.
HARNESS_CELLS = (16, 31, 32, 34, 36)

ERROR_CASE_FIELDS = (
    "dataset", "system", "qid", "question", "gold_answers", "prediction", "category",
    "em", "f1", "ret_all_gold", "ret_recall", "oracle_acc", "n_ctx",
    "gold_chunk_positions", "extra_context_chunks", "contexts",
)

LC_CSV_COLUMNS = ["dataset", "n_distractors", "position", "n", "EM", "F1", "Acc",
                  "ctx chars", "ctx chunks", "truncated contexts", "tokens/q"]


# --------------------------------------------------------------------------------------
# Fake data / fake models shared by the notebook level tests
# --------------------------------------------------------------------------------------

# Filler passages are never gold, so they can always be retrieved as distractors.
FILLERS = [f"fill{i}" for i in range(15)]

CHUNK_TEXTS = {
    "first": "Alpha fact about Paris.",
    "second": "Beta fact about Rome.",
    "noise0": "TRAP filler passage about Berlin.",
    "noise2": "TRAP filler passage about Berlin.",
    **{name: f"TRAP filler passage number {name}." for name in FILLERS},
}

# question text -> chunk ids handed back by the fake dense retriever
HITS_BY_QUESTION = {
    # gold retrieved, reader fails only with the extra context -> long_context_error
    "alpha probe": ["first"] + FILLERS,
    # gold never retrieved -> retrieval_error
    "beta probe": ["first"] + FILLERS,
    # right answer, phrased differently -> evaluation_artefact
    "gamma probe": ["second"] + FILLERS,
    # plain correct answer
    "delta probe": ["second"] + FILLERS,
    # both hotpot evidence groups retrieved, reader still fails -> long_context_error
    "epsilon probe": ["first", "second"] + FILLERS,
    # evidence retrieved, oracle fails as well -> reasoning_error
    "zeta probe": ["second"] + FILLERS,
    # gold never retrieved -> retrieval_error
    "eta probe": ["first"] + FILLERS,
}


def fake_chunk(name):
    return {"id": name, "doc_id": name, "title": f"{name} doc",
            "text": CHUNK_TEXTS[name], "start": 0, "end": 100}


def build_questions():
    """Questions whose fake answers cover every Task 5.2 error category."""
    def q(qid, question, answers, gold_docs, evidence, dataset, qtype=""):
        return SimpleNamespace(
            qid=qid, question=question, answers=answers,
            gold=[[(doc, 0, 100)] for doc in gold_docs],
            evidence=[(doc, 0, 100) for doc in evidence],
            dataset=dataset, qtype=qtype,
        )

    return {
        "squad": [
            q("s1", "alpha probe", ["Paris"], ["first"], ["first"], "squad"),
            q("s2", "beta probe", ["Berlin"], ["noise0"], ["noise0"], "squad"),
            q("s3", "gamma probe", ["New York"], ["second"], ["second"], "squad"),
            q("s4", "delta probe", ["Rome"], ["second"], ["second"], "squad"),
        ],
        "hotpot": [
            q("h1", "epsilon probe", ["Paris"], ["first", "second"], ["first", "second"],
              "hotpot", "bridge"),
            q("h2", "zeta probe", ["Rome"], ["second"], ["second"], "hotpot", "comparison"),
            q("h3", "eta probe", ["Berlin"], ["noise2"], ["noise2"], "hotpot", "comparison"),
        ],
    }


def build_fake_answer_fn():
    """Answers per question; the "TRAP" marker flips an answer to simulate lost-in-the-middle."""
    rules = {
        "alpha probe": lambda prompt: "Berlin" if "TRAP" in prompt else "Paris",
        "beta probe": lambda prompt: "Paris",
        "gamma probe": lambda prompt: "York City",
        "delta probe": lambda prompt: "Rome",
        "epsilon probe": lambda prompt: "Berlin" if "TRAP" in prompt else "Paris",
        "zeta probe": lambda prompt: "Paris",
        "eta probe": lambda prompt: "Paris",
    }

    def fake_chat(prompts, **kwargs):
        answers = []
        for prompt in prompts:
            answer = "Zurich"
            for text, rule in rules.items():
                if text in prompt:
                    answer = rule(prompt)
                    break
            answers.append(answer)
        return answers

    return fake_chat


def build_fake_env():
    chunks = {name: fake_chunk(name) for name in CHUNK_TEXTS}
    by_id = dict(chunks)
    questions = build_questions()
    index = SimpleNamespace(chunks=list(chunks.values()), by_id=by_id)

    def fake_dense_retrieve(index, queries, k):
        # The fake retriever ignores k so that every dense_k system sees the same context.
        return [[by_id[cid] for cid in HITS_BY_QUESTION.get(query, ["first"])] for query in queries]

    def fake_gold_text(question, max_chars=300):
        return " ".join(str(doc) for doc, _, _ in question.evidence)

    docs = {name: SimpleNamespace(title=f"{name} doc", text=text)
            for name, text in CHUNK_TEXTS.items()}

    env = dict(
        os=os, re=re, pd=pd, np=np, json=json, time=time, string=string,
        collections=collections, sys=sys, random=__import__("random"),
        MAX_CONTEXT_CHARS=16000, chat=build_fake_answer_fn(),
        TOKENS=collections.Counter(), PHASE=collections.Counter(),
        INDEX={"squad": index, "hotpot": index}, EVAL_SETS=questions,
        display=lambda value: None, RERANKER_NAME="fake", DEVICE="cpu", DOCS=docs,
        CHOSEN={}, LLM_NAME="fake", LLM_BACKEND="fake", SEED=42,
        dense_retrieve=fake_dense_retrieve, gold_text=fake_gold_text,
    )
    return env


def exec_notebook_cells(cells, indices, env):
    for i in indices:
        code = "".join(cells[i]["source"])
        exec(compile(code, f"notebook-cell-{i}", "exec"), env)


@pytest.fixture(scope="module")
def role_c_notebook(tmp_path_factory):
    """Execute the role C notebook cells against the fake models."""
    workdir = tmp_path_factory.mktemp("role_c_notebook")
    previous = os.getcwd()
    os.chdir(workdir)
    try:
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        env = build_fake_env()
        exec_notebook_cells(cells, HARNESS_CELLS + ROLE_C_CELLS, env)
        out_dir = (Path("/content/role_c_results") if Path("/content").is_dir()
                   else workdir / "role_c_results")
        yield env, out_dir
    finally:
        os.chdir(previous)


# --------------------------------------------------------------------------------------
# Unit level: lab2/src/evaluation.py
# --------------------------------------------------------------------------------------

def test_overlaps_gold_only_counts_real_overlap():
    question = SimpleNamespace(gold=[[("doc", 0, 100)], [("other", 200, 300)]])

    def overlaps(start, end, doc="doc"):
        return evaluation.overlaps_gold({"doc_id": doc, "start": start, "end": end}, question)

    # overlapping spans
    assert overlaps(0, 100)
    assert overlaps(50, 150)
    assert overlaps(10, 20)
    assert overlaps(250, 260, doc="other")
    # adjacent spans touch but do not overlap
    assert not overlaps(100, 200)
    assert not overlaps(-100, 0)
    assert not overlaps(300, 400)
    # different document
    assert not overlaps(0, 100, doc="unrelated")
    assert not overlaps(250, 260, doc="unrelated")


def test_classify_error_covers_every_branch():
    def row(acc=0.0, f1=0.0, ret_all=1.0):
        return SimpleNamespace(acc=acc, f1=f1, ret_all=ret_all)

    assert evaluation.classify_error(row(acc=1.0)) == "correct"
    assert evaluation.classify_error(row(f1=0.5)) == "evaluation_artefact"
    assert evaluation.classify_error(row(f1=0.9)) == "evaluation_artefact"
    assert evaluation.classify_error(row(ret_all=0.0)) == "retrieval_error"
    assert evaluation.classify_error(row(), oracle_acc=1.0) == "long_context_error"
    assert evaluation.classify_error(row(), oracle_acc=0.0) == "reasoning_error"
    assert evaluation.classify_error(row(), oracle_acc=None) == "reasoning_error"
    # precedence: an artefact is reported even when the evidence was never retrieved
    assert evaluation.classify_error(row(f1=0.8, ret_all=0.0)) == "evaluation_artefact"
    # precedence: a retrieval error is reported even when the oracle answered the question
    assert evaluation.classify_error(row(ret_all=0.0), oracle_acc=1.0) == "retrieval_error"


def _lc_setup(n_gold=1):
    gold = [{"id": "gold", "doc_id": "gold", "title": "gold doc", "text": "Gold passage.",
             "start": 0, "end": 100}]
    distractors = [{"id": f"d{i}", "doc_id": f"d{i}", "title": f"d{i} doc",
                    "text": f"Distractor {i}.", "start": 0, "end": 100} for i in range(4)]
    hits = [gold[0]] + distractors
    question = SimpleNamespace(question="q", gold=[[("gold", 0, 100)]])
    return gold, distractors, hits, question


def _lc_retrieve(hits):
    def retrieve(queries, depth):
        return [list(hits) for _ in queries]

    return retrieve


@pytest.mark.parametrize("position,expected_order", [
    ("start", ["gold", "d0", "d1"]),
    ("middle", ["d0", "gold", "d1"]),
    ("end", ["d0", "d1", "gold"]),
])
def test_make_long_context_retriever_places_gold_by_position(position, expected_order):
    gold, distractors, hits, question = _lc_setup()
    retrieve = _lc_retrieve(hits)
    retriever = evaluation.make_long_context_retriever(
        None, lambda q: list(gold), 2, position, retrieve_fn=retrieve)
    contexts = retriever([question])
    assert len(contexts) == 1
    assert [c["id"] for c in contexts[0]] == expected_order


@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_make_long_context_retriever_without_distractors_keeps_gold_only(position):
    gold, _, hits, question = _lc_setup()
    retrieve = _lc_retrieve(hits)
    retriever = evaluation.make_long_context_retriever(
        None, lambda q: list(gold), 0, position, retrieve_fn=retrieve)
    contexts = retriever([question])
    assert [c["id"] for c in contexts[0]] == ["gold"]


def test_make_long_context_retriever_skips_gold_overlapping_hits():
    gold, distractors, hits, question = _lc_setup()
    # a second hit that overlaps the gold span must not become a distractor
    overlapping = {"id": "gold2", "doc_id": "gold", "title": "gold doc", "text": "Gold passage.",
                   "start": 50, "end": 150}
    retrieve = _lc_retrieve([gold[0], overlapping] + distractors)
    retriever = evaluation.make_long_context_retriever(
        None, lambda q: list(gold), 2, "start", retrieve_fn=retrieve)
    contexts = retriever([question])
    assert [c["id"] for c in contexts[0]] == ["gold", "d0", "d1"]


def test_make_long_context_retriever_rejects_invalid_arguments():
    gold, _, hits, question = _lc_setup()
    retrieve = _lc_retrieve(hits)
    with pytest.raises(ValueError, match="position"):
        evaluation.make_long_context_retriever(None, lambda q: list(gold), 1, "middleish",
                                                retrieve_fn=retrieve)
    with pytest.raises(ValueError, match="n_distractors"):
        evaluation.make_long_context_retriever(None, lambda q: list(gold), -1, "start",
                                                retrieve_fn=retrieve)


def test_estimate_error_mix_matches_hand_computed_values():
    summary_row = {"ret all-gold": 0.75, "Acc | all-gold hit": 0.5, "Acc | miss": 0.25}
    mix = evaluation.estimate_error_mix(summary_row)
    # err_miss = 0.25 * 0.75 = 0.1875, err_hit = 0.75 * 0.5 = 0.375, total = 0.5625
    assert mix["total_error_rate"] == pytest.approx(0.5625)
    assert mix["retrieval_share"] == pytest.approx(0.1875 / 0.5625)
    assert mix["reader_share"] == pytest.approx(0.375 / 0.5625)
    assert mix["retrieval_share"] + mix["reader_share"] == pytest.approx(1.0)


def test_estimate_error_mix_is_zero_without_errors():
    mix = evaluation.estimate_error_mix(
        {"ret all-gold": 1.0, "Acc | all-gold hit": 1.0, "Acc | miss": 1.0})
    assert mix == {"retrieval_share": 0.0, "reader_share": 0.0, "total_error_rate": 0.0}


def test_error_mix_counts_tallies_categories():
    cases = [
        {"category": "retrieval_error"}, {"category": "retrieval_error"},
        {"category": "reasoning_error"}, {"category": "evaluation_artefact"},
    ]
    counts = evaluation.error_mix_counts(cases)
    assert counts["retrieval_error"] == 2
    assert counts["reasoning_error"] == 1
    assert counts["evaluation_artefact"] == 1
    assert counts["long_context_error"] == 0
    assert set(counts) == set(evaluation.ERROR_CATEGORIES)
    assert evaluation.error_mix_counts([]) == {c: 0 for c in evaluation.ERROR_CATEGORIES}


# --------------------------------------------------------------------------------------
# Notebook level: role C cells and their exported artefacts
# --------------------------------------------------------------------------------------

def test_notebook_role_c_cells_export_real_schema(role_c_notebook):
    env, out_dir = role_c_notebook
    assert out_dir.is_dir(), f"role C artefacts were not written to {out_dir}"

    summary_csv = pd.read_csv(out_dir / "systems_summary.csv")
    assert "system" in summary_csv.columns
    assert not summary_csv["system"].str.contains("ablation").any()
    assert len(summary_csv) > 0

    lc_csv = pd.read_csv(out_dir / "long_context_ablation.csv")
    assert list(lc_csv.columns) == LC_CSV_COLUMNS
    ablations = sorted(name for name in env["RESULTS"] if "ablation" in name)
    assert len(lc_csv) == len(ablations)
    assert set(lc_csv["dataset"]) <= set(env["EVAL_SETS"])
    assert set(lc_csv["position"]) <= {"start", "middle", "end"}
    assert set(lc_csv["n_distractors"]) <= {0, 2, 5, 10, 15}
    for _, row in lc_csv.iterrows():
        expected = f"{row['dataset']}/ablation_lc_n{int(row['n_distractors'])}_{row['position']}"
        assert expected in ablations, f"{expected} is not a system that was actually run"
    assert int(lc_csv["n_distractors"].min()) == 0
    assert int(lc_csv["n_distractors"].max()) == 15

    payload = json.loads((out_dir / "error_cases.json").read_text(encoding="utf-8"))
    assert set(payload) == {"best_system", "category_counts", "estimated_mix", "cases"}
    assert set(payload["best_system"]) == set(env["EVAL_SETS"])
    for ds, name in payload["best_system"].items():
        assert name in env["RESULTS"]
        assert "ablation" not in name
    assert set(payload["category_counts"]) == set(evaluation.ERROR_CATEGORIES)
    assert sum(payload["category_counts"].values()) == len(payload["cases"])
    assert set(payload["estimated_mix"]) == set(env["EVAL_SETS"])
    for mix in payload["estimated_mix"].values():
        assert set(mix) == {"retrieval_share", "reader_share", "total_error_rate"}
    assert payload["cases"], "the error analysis produced no error case"
    for case in payload["cases"]:
        assert set(case) == set(ERROR_CASE_FIELDS)
        assert case["category"] in evaluation.ERROR_CATEGORIES
        assert case["dataset"] in env["EVAL_SETS"]
        assert case["system"] == payload["best_system"][case["dataset"]]
        assert case["extra_context_chunks"] == max(
            0, case["n_ctx"] - len(case["gold_chunk_positions"]))
        for context in case["contexts"]:
            assert set(context) == {"title", "is_gold", "text"}

    report = out_dir / "role_c_measured_report.md"
    assert report.is_file()
    assert report.read_text(encoding="utf-8").strip()


def test_notebook_role_c_covers_all_error_categories(role_c_notebook):
    env, out_dir = role_c_notebook
    payload = json.loads((out_dir / "error_cases.json").read_text(encoding="utf-8"))
    present = {case["category"] for case in payload["cases"]}
    assert present == set(evaluation.ERROR_CATEGORIES)


def test_notebook_inline_helpers_match_evaluation_module(role_c_notebook):
    """Drift guard: the inline notebook copies must behave like lab2/src/evaluation.py."""
    env, _ = role_c_notebook

    rows = [
        SimpleNamespace(acc=1.0, f1=1.0, ret_all=1.0),
        SimpleNamespace(acc=0.0, f1=0.5, ret_all=1.0),
        SimpleNamespace(acc=0.0, f1=0.0, ret_all=0.0),
        SimpleNamespace(acc=0.0, f1=0.0, ret_all=1.0),
        SimpleNamespace(acc=0.0, f1=0.25, ret_all=0.5),
    ]
    for row in rows:
        for oracle_acc in (None, 0.0, 1.0):
            assert env["classify_error"](row, oracle_acc) == \
                evaluation.classify_error(row, oracle_acc), (row, oracle_acc)

    gold, distractors, hits, question = _lc_setup()
    original_dense = env["dense_retrieve"]
    env["dense_retrieve"] = lambda index, queries, depth: [list(hits) for _ in queries]
    try:
        for n_distractors in (0, 1, 2):
            for position in ("start", "middle", "end"):
                inline = env["make_long_context_retriever"](
                    None, lambda q: list(gold), n_distractors, position)
                module = evaluation.make_long_context_retriever(
                    None, lambda q: list(gold), n_distractors, position,
                    retrieve_fn=_lc_retrieve(hits))
                assert inline([question]) == module([question]), (n_distractors, position)
    finally:
        env["dense_retrieve"] = original_dense
