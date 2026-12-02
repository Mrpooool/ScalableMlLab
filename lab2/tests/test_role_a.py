"""Unit tests for Lab 2 Role A modules (Tasks 1-3).

Runs with standard-library `unittest` (no GPU, Chroma, or PyTorch required).
"""

from __future__ import annotations

import ast
import json
import math
import re
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

from lab2.src.chunking import (
    CHUNKERS,
    check_chunker,
    chunk_fixed,
    chunk_paragraphs,
    chunk_sentences,
    sentence_spans,
    summarize_chunkers,
)
from lab2.src.data import Doc, Question, WHOLE_DOC
from lab2.src.indexing import build_index, dense_retrieve, expand_with_neighbors
from lab2.src.io_utils import save_chosen_retrieval, write_csv, write_json
from lab2.src.metrics import groups_hit, retrieval_metrics, span_hit


class FakeCollection:
    """In-memory cosine Chroma collection stub for deterministic testing."""

    def __init__(self, name: str, metadata: dict, embedding_function):
        self.name = name
        self.metadata = metadata
        self.embedding_function = embedding_function
        self.ids: list[str] = []
        self.embeddings: list[list[float]] = []
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.add_calls = 0
        self.query_calls = 0

    def add(self, ids, embeddings, documents, metadatas):
        self.add_calls += 1
        self.ids.extend(ids)
        self.embeddings.extend(embeddings)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)

    def query(self, query_embeddings, n_results, include=None):
        self.query_calls += 1
        out_ids = []
        out_dists = []
        for q in query_embeddings:
            scored = []
            for cid, emb in zip(self.ids, self.embeddings):
                dot = sum(a * b for a, b in zip(q, emb))
                dist = 1.0 - dot
                scored.append((dist, cid))
            scored.sort(key=lambda x: x[0])
            top = scored[:n_results]
            out_ids.append([cid for _, cid in top])
            out_dists.append([dist for dist, _ in top])
        return {"ids": out_ids, "distances": out_dists}


class FakeChromaClient:
    """In-memory Chroma client stub."""

    def __init__(self):
        self.collections: dict[str, FakeCollection] = {}
        self.deleted: list[str] = []

    def delete_collection(self, name: str):
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist")
        del self.collections[name]
        self.deleted.append(name)

    def create_collection(self, name: str, metadata=None, embedding_function=None):
        if name in self.collections:
            raise ValueError(f"Collection {name} already exists")
        col = FakeCollection(name, metadata or {}, embedding_function)
        self.collections[name] = col
        return col


class FakeEmbedder:
    """Deterministic bag-of-keywords normalized embedder for unit tests."""

    VOCAB = ("newton", "gravity", "sweden", "stockholm", "moscow", "university", "super", "bowl")

    def __init__(self):
        self.doc_inputs: list[str] = []
        self.query_inputs: list[str] = []
        self.doc_calls = 0
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        raw = [float(low.count(tok)) for tok in self.VOCAB]
        raw.append(1e-3)
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def embed_docs(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        self.doc_inputs.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        self.query_calls += 1
        self.query_inputs.extend(texts)
        return [self._vec(t) for t in texts]


class TestChunking(unittest.TestCase):
    SAMPLE_ARTICLE = (
        "Isaac Newton was an English physicist and mathematician. "
        "He was born in Woolsthorpe in 1643. "
        "His book Principia laid the foundations of classical mechanics. "
        "He formulated the laws of motion and universal gravitation.\n\n"
        "In 1687 Newton published his major work in Latin! "
        "Did it change physics forever? "
        "Yes, it dominated scientists' view of the physical universe for three centuries. "
        "Later he served as Master of the Royal Mint in London."
    )

    def test_chunk_sentences_overlap_and_no_redundant_tail(self):
        sents = sentence_spans(self.SAMPLE_ARTICLE)
        self.assertEqual(len(sents), 8)

        # Exactly 3 sentences -> single chunk, no redundant trailing overlap chunk.
        three_sents = "First sentence. Second sentence. Third sentence."
        spans_3 = chunk_sentences(three_sents, n_sentences=3, overlap=1)
        self.assertEqual(len(spans_3), 1)
        self.assertEqual(three_sents[spans_3[0][0] : spans_3[0][1]], three_sents)

        # 4 sentences with n=3, ov=1 -> 2 chunks: [0..2], [2..3].
        four_sents = "One. Two. Three. Four."
        spans_4 = chunk_sentences(four_sents, n_sentences=3, overlap=1)
        self.assertEqual(len(spans_4), 2)
        self.assertIn("Three.", four_sents[spans_4[0][0] : spans_4[0][1]])
        self.assertIn("Three.", four_sents[spans_4[1][0] : spans_4[1][1]])

        # 5 sentences with n=3, ov=2 -> [0..2], [1..3], [2..4]; must NOT emit [3..4].
        five_sents = "One. Two. Three. Four. Five."
        spans_5 = chunk_sentences(five_sents, n_sentences=3, overlap=2)
        self.assertEqual(len(spans_5), 3)

    def test_chunk_fixed_word_boundaries_and_edge_cases(self):
        words_text = " ".join(f"word{i:03d}" for i in range(400))
        for size, overlap in ((300, 50), (1000, 0), (1000, 200)):
            spans = chunk_fixed(words_text, size=size, overlap=overlap)
            check_chunker(lambda t: chunk_fixed(t, size=size, overlap=overlap), words_text)
            for s, e in spans:
                # Never cut a word in half when every token is much shorter than `size`.
                if s > 0:
                    self.assertTrue(words_text[s - 1].isspace(), f"Mid-word start at {s}: {words_text[s-3:s+5]!r}")
                if e < len(words_text):
                    self.assertTrue(words_text[e].isspace(), f"Mid-word end at {e}: {words_text[e-5:e+3]!r}")

        # Giant contiguous token longer than `size` must still finish and cover all characters.
        giant = "prefix " + ("A" * 1250) + " suffix"
        spans_giant = chunk_fixed(giant, size=300, overlap=50)
        self.assertGreaterEqual(len(spans_giant), 5)
        check_chunker(lambda t: chunk_fixed(t, 300, 50), giant)

        # Single long word inside window tail (word len > overlap).
        long_tail = "abc " + ("x" * 60) + " end"
        check_chunker(lambda t: chunk_fixed(t, 80, 20), long_tail)

    def test_all_presets_pass_check_chunker(self):
        texts = [
            self.SAMPLE_ARTICLE,
            "   Leading and trailing spaces.  \n\n  Second paragraph!   ",
            "Short single sentence without period",
            " ".join(["SuperBowl50"] * 120),
        ]
        for name, fn in CHUNKERS.items():
            for txt in texts:
                with self.subTest(chunker=name, text_len=len(txt)):
                    check_chunker(fn, txt)

    def test_validation_errors_and_summary(self):
        with self.assertRaises(ValueError):
            chunk_sentences("Hello.", n_sentences=2, overlap=2)
        with self.assertRaises(ValueError):
            chunk_fixed("Hello.", size=100, overlap=100)

        docs = [Doc("d0", "Newton", self.SAMPLE_ARTICLE)]
        rows = summarize_chunkers({"squad": docs})
        self.assertEqual(len(rows), len(CHUNKERS))
        self.assertTrue(all(r["n_chunks"] >= 1 for r in rows))


class TestIndexingAndNeighbors(unittest.TestCase):
    def setUp(self):
        self.docs = [
            Doc(
                "doc-0",
                "Isaac Newton",
                "Newton studied gravity.\n\nHe published Principia.\n\nHe worked at Cambridge.\n\nHe moved to London.",
            ),
            Doc(
                "doc-1",
                "Sweden",
                "Stockholm is the capital of Sweden.\n\nMoscow State University is in Russia.",
            ),
        ]

    def test_build_index_and_dense_retrieve(self):
        client = FakeChromaClient()
        embedder = FakeEmbedder()

        # Pre-populate collection to verify `build_index` deletes and recreates it cleanly.
        client.create_collection("test-col")
        idx = build_index(
            "test-col",
            self.docs,
            chunk_paragraphs,
            embedder,
            add_title=True,
            chroma_client=client,
            batch_size=2,
        )

        self.assertIn("test-col", client.deleted)
        self.assertEqual(idx.collection.metadata, {"hnsw:space": "cosine"})
        self.assertIsNone(idx.collection.embedding_function)
        self.assertEqual(len(idx.chunks), 6)
        self.assertEqual(idx.collection.add_calls, 3)  # 6 chunks / batch_size 2
        self.assertEqual(embedder.doc_calls, 1)

        # Title is prepended for embedding only, NOT mutated into `chunk["text"]`.
        self.assertTrue(embedder.doc_inputs[0].startswith("Isaac Newton\n"))
        self.assertEqual(idx.chunks[0]["text"], "Newton studied gravity.")
        self.assertEqual(idx.chunks[0]["id"], "doc-0::0")

        hits = dense_retrieve(idx, ["Who studied gravity?", "What is the capital of Sweden?"], k=2)
        self.assertEqual(embedder.query_calls, 1)
        self.assertEqual(idx.collection.query_calls, 1)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][0]["id"], "doc-0::0")
        self.assertEqual(hits[1][0]["id"], "doc-1::0")
        self.assertGreater(hits[0][0]["score"], hits[0][1]["score"])

        # Returned dicts are copies, so mutating them must not alter `idx.by_id`.
        hits[0][0]["text"] = "MUTATED"
        self.assertEqual(idx.by_id["doc-0::0"]["text"], "Newton studied gravity.")

        # Requesting k larger than corpus size clamps safely.
        all_hits = dense_retrieve(idx, ["Sweden"], k=50)
        self.assertEqual(len(all_hits[0]), 6)

    def test_expand_with_neighbors_merging_and_rank_preservation(self):
        client = FakeChromaClient()
        embedder = FakeEmbedder()
        idx = build_index("exp-col", self.docs, chunk_paragraphs, embedder, chroma_client=client)

        # Rank 0: doc-0::0 -> expands to [0..1]
        # Rank 1: doc-1::0 -> expands to [0..1]
        # Rank 2: doc-0::2 -> expands to [1..3], overlaps [0..1] -> merges into doc-0 [0..3], keeps rank 0!
        hits = [
            dict(idx.by_id["doc-0::0"], score=0.95),
            dict(idx.by_id["doc-1::0"], score=0.90),
            dict(idx.by_id["doc-0::2"], score=0.80),
        ]
        expanded = expand_with_neighbors(idx, hits, window=1)
        self.assertEqual(len(expanded), 2)
        self.assertEqual(expanded[0]["doc_id"], "doc-0")
        self.assertEqual(expanded[0]["text"], self.docs[0].text)
        self.assertEqual(expanded[0]["start"], 0)
        self.assertEqual(expanded[0]["end"], len(self.docs[0].text))
        self.assertAlmostEqual(expanded[0]["score"], 0.95)
        self.assertEqual(expanded[1]["doc_id"], "doc-1")
        self.assertEqual(expanded[1]["text"], self.docs[1].text)

        # Transitive merge test: rank 0 (chunk 0) and rank 1 (chunk 3) don't overlap,
        # but rank 2 (chunk 2) with window=1 covers [1..3], bridging [0..1] and [2..3]!
        hits_bridge = [
            dict(idx.by_id["doc-0::0"], score=0.9),
            dict(idx.by_id["doc-0::3"], score=0.8),
            dict(idx.by_id["doc-0::2"], score=0.7),
        ]
        expanded_bridge = expand_with_neighbors(idx, hits_bridge, window=1)
        self.assertEqual(len(expanded_bridge), 1)
        self.assertEqual(expanded_bridge[0]["text"], self.docs[0].text)

        # Non-overlapping passages in same doc stay separate in rank order.
        hits_sep = [
            dict(idx.by_id["doc-0::3"], score=0.88),
            dict(idx.by_id["doc-0::0"], score=0.77),
        ]
        expanded_sep = expand_with_neighbors(idx, hits_sep, window=1)
        # chunk 3 -> [2..3], chunk 0 -> [0..1]: disjoint spans separated by "\n\n".
        self.assertEqual(len(expanded_sep), 2)
        self.assertGreater(expanded_sep[0]["start"], expanded_sep[1]["start"])  # rank 0 first!

        # window=0 preserves input hits untouched.
        self.assertEqual(len(expand_with_neighbors(idx, hits, window=0)), 3)


class TestMetricsAndIO(unittest.TestCase):
    def test_retrieval_metrics_multihop(self):
        q = Question(
            qid="hp-1",
            question="Multi-hop test?",
            answers=["1755"],
            gold=[[("doc-0", 0, WHOLE_DOC)], [("doc-1", 0, WHOLE_DOC)]],
            evidence=[("doc-0", 0, WHOLE_DOC), ("doc-1", 0, WHOLE_DOC)],
            dataset="hotpot",
            qtype="bridge",
        )
        hits = [
            {"doc_id": "doc-9", "start": 0, "end": 10, "text": "x" * 10},
            {"doc_id": "doc-0", "start": 0, "end": 20, "text": "y" * 20},
            {"doc_id": "doc-1", "start": 0, "end": 30, "text": "z" * 30},
        ]
        self.assertTrue(span_hit(hits[1], ("doc-0", 0, WHOLE_DOC)))
        self.assertEqual(groups_hit(q, hits[:2]), [True, False])
        self.assertEqual(groups_hit(q, hits[:3]), [True, True])

        m = retrieval_metrics([q], [hits], ks=(1, 2, 3))
        self.assertAlmostEqual(m["recall@1"], 0.0)
        self.assertAlmostEqual(m["recall@2"], 0.5)
        self.assertAlmostEqual(m["all@2"], 0.0)
        self.assertAlmostEqual(m["recall@3"], 1.0)
        self.assertAlmostEqual(m["all@3"], 1.0)
        self.assertAlmostEqual(m["mrr"], 0.5)
        self.assertAlmostEqual(m["ctx_chars@5"], 60.0)

    def test_io_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_json = write_json(tmp_path / "a.json", {"ok": True})
            self.assertTrue(json.loads(p_json.read_text(encoding="utf-8"))["ok"])

            p_csv = write_csv(tmp_path / "b.csv", [{"k": 1, "v": 0.5}, {"k": 2, "v": 0.8}])
            lines = p_csv.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines[0], "k,v")
            self.assertEqual(len(lines), 3)

            p_cfg = save_chosen_retrieval(
                tmp_path / "chosen.json",
                {"squad": {"chunker": "paragraph", "embedder": "bge-small"}},
                notes="unit test",
            )
            data = json.loads(p_cfg.read_text(encoding="utf-8"))
            self.assertEqual(data["chosen"]["squad"]["embedder"], "bge-small")
            self.assertIn("environment", data)


class TestOfficialNotebookRoleACells(unittest.TestCase):
    """Verify AST and Role A cell implementations directly inside ID2223_Lab_Session_3.ipynb."""

    def test_notebook_ast_and_role_a_cells_execute(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "ID2223_Lab_Session_3.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
                ast.parse(src, filename=f"ID2223_Lab_Session_3.ipynb::cell_{idx}")

        @dataclass
        class NbIndex:
            name: str
            collection: object
            chunks: list
            by_id: dict
            embedder: object
            docs: dict
            build_seconds: float = 0.0

        ns = {
            "re": re,
            "time": time,
            "Index": NbIndex,
            "chroma": FakeChromaClient(),
        }
        for cell_idx in (8, 9, 13, 24):
            exec(compile("".join(nb["cells"][cell_idx]["source"]), f"cell_{cell_idx}", "exec"), ns)

        sample = (
            "Isaac Newton was an English physicist. He was born in 1643. "
            "He wrote Principia. He discovered gravity.\n\n"
            "Sweden is in Northern Europe. Stockholm is its capital! "
            + ("A" * 400)
            + " end."
        )
        for fn in (
            ns["chunk_paragraphs"],
            lambda t: ns["chunk_sentences"](t, 1, 0),
            lambda t: ns["chunk_sentences"](t, 3, 1),
            lambda t: ns["chunk_fixed"](t, 300, 50),
            lambda t: ns["chunk_fixed"](t, 1000, 0),
            lambda t: ns["chunk_fixed"](t, 1000, 200),
        ):
            check_chunker(fn, sample)

        docs = [
            Doc("d0", "Isaac Newton", "Newton studied gravity.\n\nPrincipia.\n\nCambridge.\n\nLondon."),
            Doc("d1", "Sweden", "Stockholm is the capital of Sweden.\n\nMoscow university."),
        ]
        emb = FakeEmbedder()
        idx_obj = ns["build_index"]("nb-test", docs, ns["chunk_paragraphs"], emb, add_title=True, batch_size=2)
        self.assertEqual(len(idx_obj.chunks), 6)
        self.assertTrue(emb.doc_inputs[0].startswith("Isaac Newton\n"))
        self.assertEqual(idx_obj.chunks[0]["text"], "Newton studied gravity.")

        hits = ns["dense_retrieve"](idx_obj, ["Who studied gravity?", "Capital of Sweden?"], k=2)
        self.assertEqual(hits[0][0]["id"], "d0::0")
        self.assertEqual(hits[1][0]["id"], "d1::0")

        exp = ns["expand_with_neighbors"](
            idx_obj,
            [
                dict(idx_obj.by_id["d0::0"], score=0.95),
                dict(idx_obj.by_id["d1::0"], score=0.90),
                dict(idx_obj.by_id["d0::2"], score=0.80),
            ],
            window=1,
        )
        self.assertEqual(len(exp), 2)
        self.assertEqual(exp[0]["doc_id"], "d0")
        self.assertEqual(exp[0]["text"], docs[0].text)
        self.assertEqual(exp[1]["doc_id"], "d1")
        self.assertEqual(exp[1]["text"], docs[1].text)


if __name__ == "__main__":
    unittest.main()
