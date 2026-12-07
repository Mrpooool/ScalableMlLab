import collections
import json
import os
import re
import string
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from lab2.src.multihop import iterative_rag_system
from lab2.src.retrieval import rerank, rrf


def chunk(name):
    return {"id": name, "doc_id": name, "title": name, "text": f"Text for {name}", "start": 0, "end": 100}


def test_fusion_and_reranking_keep_query_order_and_leave_inputs_unchanged():
    a, b, c = map(chunk, "abc")
    fused = rrf([[a, b, b], [c, b]], k=3)
    assert [row["id"] for row in fused] == ["b", "a", "c"]
    assert fused[0]["score"] == 2 / 62
    scorer = Mock()
    scorer.predict.return_value = [0.1, 0.9, 0.5]
    ranked = rerank(["q0", "q1", "q2"], [[a, b], [], [c]], 1, scorer)
    assert [[row["id"] for row in result] for result in ranked] == [["b"], [], ["c"]]
    scorer.predict.assert_called_once_with(
        [("q0", "a\nText for a"), ("q0", "b\nText for b"), ("q2", "c\nText for c")],
        show_progress_bar=False,
    )
    assert all("score" not in row for row in (a, b, c))


def test_iterative_batches_updates_and_uses_fallback_queries():
    a, b = map(chunk, "ab")
    questions = [SimpleNamespace(question="original A"), SimpleNamespace(question="original B")]
    retrieve = Mock(side_effect=[[[a], [b]], [[a, b], [b]]])
    chat = Mock(side_effect=[["Query: first A", ""], ["NOTES: remember A\nNEXT QUERY: second A", ""],
                             ["answer A", "answer B"]])
    answer = iterative_rag_system(retrieve, chat, n_rounds=2, format_context_fn=str,
                                  clean_answer_fn=str.upper, system_prompt="Reader")
    predictions, contexts, traces = answer(questions)
    assert predictions == ["ANSWER A", "ANSWER B"]
    assert contexts == [[a, b], [b]]
    assert [call.args[0] for call in retrieve.call_args_list] == [["first A", "original B"],
                                                                ["second A", "original B"]]
    assert [len(call.args[0]) for call in chat.call_args_list] == [2, 2, 2]
    assert traces[0][1]["retrieved_chunk_ids"] == ["a", "b"]
    assert traces[0][1]["notes"] == "remember A"
    assert answer([]) == ([], [], [])


def test_notebook_role_b_cells_run_and_export_real_schema_with_fake_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b, c = map(chunk, ["first", "second", "noise"])
    chunks = [a, b, c]
    index = SimpleNamespace(chunks=chunks, by_id={row["id"]: row for row in chunks})
    squad = SimpleNamespace(qid="s", question="squad question", answers=["Paris"], qtype="", dataset="squad",
                            evidence=[("first", 0, 100)], gold=[[ ("first", 0, 100) ]])
    hotpot = SimpleNamespace(qid="h", question="hotpot bridge question", answers=["Paris"], qtype="bridge",
                             dataset="hotpot", evidence=[("first", 0, 100), ("second", 0, 100)],
                             gold=[[ ("first", 0, 100) ], [ ("second", 0, 100) ]])
    comparison = SimpleNamespace(**{**vars(hotpot), "qid": "c", "qtype": "comparison",
                                    "question": "hotpot comparison question", "answers": ["Paris, France"]})
    failure = SimpleNamespace(**{**vars(comparison), "qid": "f", "answers": ["Rome"],
                                 "gold": [[("first", 0, 100)], [("missing", 0, 100)]]})
    docs = {row["doc_id"]: SimpleNamespace(title=row["title"], text=row["text"]) for row in chunks}

    class FakeBM25:
        def __init__(self, corpus):
            assert corpus[0][0] == "first"

        def get_scores(self, tokens):
            return [float(name in tokens) for name in ("first", "second", "noise")]

    class FakeReranker:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, pairs, **kwargs):
            return [float("second" in text) for _, text in pairs]

    def fake_search(index, queries, k):
        return [( [b, a, c] if q == "second" else [a, c] if q == "first" else chunks)[:k] for q in queries]

    def fake_chat(prompts, **kwargs):
        env["TOKENS"]["prompt"] += sum(len(p.split()) for p in prompts)
        env["TOKENS"]["completion"] += len(prompts)
        return ["first" if "FIRST fact" in p else "NOTES: found first\nNEXT QUERY: second"
                if "Update the notes" in p else "first second" if "concise search query" in p
                else "Paris" for p in prompts]

    monkeypatch.setitem(sys.modules, "rank_bm25", SimpleNamespace(BM25Okapi=FakeBM25))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeReranker))
    env = dict(os=os, re=re, pd=pd, np=np, json=json, time=time, string=string, collections=collections,
               MAX_CONTEXT_CHARS=16000, chat=fake_chat, TOKENS=collections.Counter(), PHASE=collections.Counter(),
               INDEX={"squad": index, "hotpot": index},
               EVAL_SETS={"squad": [squad], "hotpot": [hotpot, comparison, failure]},
               display=lambda value: None, RERANKER_NAME="fake", DEVICE="cpu", DOCS=docs,
               CHOSEN={}, LLM_NAME="fake", LLM_BACKEND="fake", SEED=42, dense_retrieve=fake_search)
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "ID2223_Lab_Session_3.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    # Cells owned by role B: the shared harness (16, 31, 32), the Task 4 systems
    # (34 closed book, 36 dense, 39 re-ranking, 41 rewriting, 43 hybrid/BM25) and the
    # Task 6 cells (56 iterative retrieval, 57 task-6 runs, 58 task-6 summary,
    # 59 by-qtype breakdown, 61 export, 63 final summary).
    # Cells 45, 48, 51, 52 and 53 are role C's (Task 5) and are exercised by
    # lab2/tests/test_role_c.py instead.
    selected = (16, 31, 32, 34, 36, 39, 41, 43, 56, 57, 58, 59, 61, 63)
    for i in selected:
        code = "".join(cells[i]["source"]).replace("ROLE_B_SMOKE = False", "ROLE_B_SMOKE = True")
        exec(compile(code, f"notebook-cell-{i}", "exec"), env)

    assert env["context_prefix"]([a, b], len(env["format_context"]([a]))) == [a]
    result_dir = tmp_path / "role_b_smoke_results"
    assert len(pd.read_csv(result_dir / "role_b_task4_summary.csv")) == 18
    assert set(pd.read_csv(result_dir / "by_qtype.csv")["qtype"]) == {"bridge", "comparison"}
    traces = json.loads((result_dir / "multihop_traces.json").read_text(encoding="utf-8"))
    assert traces["success"]["rounds"][0]["evidence_groups_hit"] == [True, False]
    assert traces["success"]["rounds"][1]["evidence_groups_hit"] == [True, True]
    assert traces["failure"]["qid"] == "f"
    assert not traces["failure"]["final_all_gold"]
    assert (result_dir / "role_b_measured_report.md").is_file()
    assert result_dir.with_suffix(".zip").is_file()
