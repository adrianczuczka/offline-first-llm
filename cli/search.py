"""Pluggable public search adapters for online check resolution (zero third-party runtime deps)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from evals.retrieval import BM25CorpusRetriever


@dataclass(frozen=True)
class SearchOutcome:
    status: str  # "ok" or "failed"
    fact: str | None = None
    source_urls: tuple[str, ...] = ()
    error: str | None = None


class SearchAdapter(Protocol):
    """Minimal pluggable interface for resolving a privacy-screened public check query."""

    def search(self, query: str, check_type: str = "live_fact") -> SearchOutcome:
        ...


class LocalCorpusSearchAdapter:
    """Offline/reproducible search adapter backed by BM25 over a local JSONL corpus."""

    def __init__(self, corpus_path: str | Path, top_k: int = 2) -> None:
        self.retriever = BM25CorpusRetriever.from_jsonl(corpus_path)
        self.top_k = max(1, top_k)

    def search(self, query: str, check_type: str = "live_fact") -> SearchOutcome:
        del check_type
        hits = self.retriever.search(query, top_k=self.top_k)
        if not hits:
            return SearchOutcome(status="failed", error="No matching documents found in local corpus.")
        top = hits[0]
        fact = f"{top.doc.title}: {top.doc.snippet}".strip()
        urls = tuple(h.doc.url for h in hits if h.doc.url)
        return SearchOutcome(status="ok", fact=fact, source_urls=urls)


class ManualFactsAdapter:
    """Adapter resolving queries from a user-supplied JSON map of check_id or query -> fact."""

    def __init__(self, facts_map: Mapping[str, Any]) -> None:
        self.facts_map = {str(k).strip().lower(): v for k, v in facts_map.items()}

    @classmethod
    def from_json_file(cls, path: str | Path) -> ManualFactsAdapter:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError("Manual facts file must contain a JSON object.")
        return cls(data)

    def search(self, query: str, check_type: str = "live_fact") -> SearchOutcome:
        del check_type
        entry = self.facts_map.get(query.strip().lower())
        if entry is None:
            return SearchOutcome(status="failed", error=f"No manual fact entry found for query: {query}")
        if isinstance(entry, str):
            return SearchOutcome(status="ok", fact=entry, source_urls=())
        if isinstance(entry, Mapping):
            status = str(entry.get("status", "ok"))
            fact = entry.get("fact")
            urls = tuple(str(u) for u in entry.get("source_urls", ()))
            if status != "ok" or not fact:
                return SearchOutcome(status="failed", error=str(entry.get("error", "Lookup failed.")))
            return SearchOutcome(status="ok", fact=str(fact), source_urls=urls)
        return SearchOutcome(status="failed", error="Invalid manual fact entry format.")


class DuckDuckGoInstantAdapter:
    """Zero-dependency live web search adapter using DuckDuckGo Instant Answer + Wikipedia fallback."""

    def __init__(self, timeout_s: float = 12.0, user_agent: str = "offline-first-llm-cli/0.1") -> None:
        self.timeout_s = timeout_s
        self.user_agent = user_agent

    def _get_json(self, url: str) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def search(self, query: str, check_type: str = "live_fact") -> SearchOutcome:
        del check_type
        q_enc = urllib.parse.quote_plus(query)
        ddg_url = f"https://api.duckduckgo.com/?q={q_enc}&format=json&no_html=1&skip_disambig=1"
        try:
            data = self._get_json(ddg_url)
            snippets: list[str] = []
            urls: list[str] = []
            for key in ("Answer", "AbstractText", "Definition"):
                val = str(data.get(key) or "").strip()
                if val:
                    snippets.append(val)
            abstract_url = str(data.get("AbstractURL") or "").strip()
            if abstract_url:
                urls.append(abstract_url)
            if not snippets:
                for topic in data.get("RelatedTopics") or ():
                    if isinstance(topic, Mapping) and topic.get("Text"):
                        snippets.append(str(topic["Text"]).strip())
                        if topic.get("FirstURL"):
                            urls.append(str(topic["FirstURL"]).strip())
                        if len(snippets) >= 2:
                            break
            if snippets:
                return SearchOutcome(
                    status="ok",
                    fact=" ".join(snippets)[:800],
                    source_urls=tuple(dict.fromkeys(urls))[:3],
                )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass

        # Fallback: Wikipedia OpenSearch + Summary API (pure HTTPS stdlib)
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={q_enc}&srlimit=2&format=json"
        )
        try:
            wdata = self._get_json(wiki_url)
            hits = (wdata.get("query") or {}).get("search") or []
            if hits:
                title = str(hits[0].get("title", "")).strip()
                if title:
                    title_enc = urllib.parse.quote(title.replace(" ", "_"))
                    sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title_enc}"
                    summary = self._get_json(sum_url)
                    extract = str(summary.get("extract") or "").strip()
                    page_url = (
                        ((summary.get("content_urls") or {}).get("desktop") or {}).get("page")
                        or f"https://en.wikipedia.org/wiki/{title_enc}"
                    )
                    if extract:
                        return SearchOutcome(
                            status="ok",
                            fact=extract[:800],
                            source_urls=(str(page_url),),
                        )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            return SearchOutcome(status="failed", error=f"Live search failed: {exc}")

        return SearchOutcome(
            status="failed",
            error="No concise instant answer returned; plug in a custom SearchAdapter for live web results.",
        )
