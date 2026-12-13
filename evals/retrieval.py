"""Pure-Python BM25 retriever over a frozen web document corpus for retrieval-utility grading."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving version/code tokens while removing stopwords."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        out.append(tok)
        # Also index split parts of hyphenated/dotted tokens (e.g. "us-east-1", "llama.cpp")
        if any(sep in tok for sep in ("-", ".", "_")):
            for part in re.split(r"[-._]+", tok):
                if part and part not in _STOPWORDS and part != tok:
                    out.append(part)
    return out


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    title: str
    snippet: str
    url: str


@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    score: float
    doc: CorpusDocument


class BM25CorpusRetriever:
    """Okapi BM25 retriever over a frozen JSONL document snapshot."""

    def __init__(
        self,
        documents: Sequence[CorpusDocument],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []

        for doc in self.documents:
            # Weight title terms slightly higher by repeating title once
            tokens = tokenize(f"{doc.title} {doc.title} {doc.snippet}")
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        self._n_docs = len(self.documents)
        self._avg_dl = (
            sum(self._doc_lengths) / self._n_docs if self._n_docs > 0 else 0.0
        )

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "BM25CorpusRetriever":
        docs: list[CorpusDocument] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                docs.append(
                    CorpusDocument(
                        doc_id=str(obj["doc_id"]),
                        title=str(obj["title"]),
                        snippet=str(obj["snippet"]),
                        url=str(obj["url"]),
                    )
                )
        return cls(docs)

    def _idf(self, term: str) -> float:
        df = self._doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        """Return top-k documents ranked by Okapi BM25 score."""
        if not self.documents or self._avg_dl == 0.0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._term_freqs):
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda pair: (-pair[0], self.documents[pair[1]].doc_id))
        return [
            RetrievalHit(doc_id=self.documents[idx].doc_id, score=score, doc=self.documents[idx])
            for score, idx in scores[:top_k]
        ]

    def recall_at_k(
        self,
        queries: Sequence[str],
        target_doc_ids: Sequence[str],
        top_k: int = 3,
    ) -> bool:
        """Return True iff every target_doc_id is retrieved in top-k across the emitted queries."""
        if not queries or not target_doc_ids:
            return False
        retrieved_ids: set[str] = set()
        for q in queries:
            for hit in self.search(q, top_k=top_k):
                retrieved_ids.add(hit.doc_id)
        return all(tid in retrieved_ids for tid in target_doc_ids)
