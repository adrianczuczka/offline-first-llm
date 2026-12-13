"""Tests for BM25 frozen-corpus retrieval and distractor rejection."""

from __future__ import annotations

import unittest
from pathlib import Path

from evals.retrieval import BM25CorpusRetriever

CORPUS_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "frozen_web_corpus.jsonl"
)


class TestBM25Retriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = BM25CorpusRetriever.from_jsonl(CORPUS_PATH)

    def test_specific_query_retrieves_current_doc_over_historical_distractor(self) -> None:
        hits = self.retriever.search("current European Central Bank deposit facility interest rate", top_k=3)
        self.assertTrue(len(hits) >= 1)
        self.assertEqual(hits[0].doc_id, "doc_ecb_rate")

    def test_vague_query_fails_recall_at_3(self) -> None:
        self.assertFalse(
            self.retriever.recall_at_k(["check information online"], ["doc_ecb_rate"], top_k=3)
        )
        self.assertFalse(
            self.retriever.recall_at_k(["latest rate"], ["doc_uk_nlw"], top_k=3)
        )


if __name__ == "__main__":
    unittest.main()
