"""Deterministic query expansion and late fusion of Web candidates."""
from __future__ import annotations

import math
import re
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

from .fusion import validate_docs


_WORDS = re.compile(r"[\w]+(?:['’-][\w]+)*", re.UNICODE)
_STOPWORDS = set(
    "a an the this that these those of for with to by from in on at as and or "
    "is are was were be been being do does did can could would should i me "
    "what which who how where when why it its pictured image picture photo".split()
)
_SINGULAR_VISUAL = re.compile(
    r"\bthis\b(?!\s+(?:year|week|month|time|case|question|answer|way|image|photo|picture)\b)"
    r"|\b(?:that|pictured)\s+(?:(?:tall|large|white|black)\s+)*(?:object|plant|animal|car|vehicle|building|item|one)\b",
    re.I,
)
_PLURAL_VISUAL = re.compile(r"\b(?:these|those|both)\b", re.I)
_FOLLOW_UP = re.compile(
    r"\b(?:is|are|was|were|did|do|does|can|has|have|would|could|will)\s+"
    r"(?:it|he|she|they|its|their|his|her)\b"
    r"|^\s*(?:its|their|his|her|he|she|they|the former|the latter)\b"
    r"|\b(?:it|them)\s*[?!.]?\s*$"
    r"|^\s*(?:and\b|what about\b|how about\b)",
    re.I,
)
_IMPERSONAL_IT = re.compile(
    r"\b(?:is|was|would|could)\s+it\s+(?:a good idea|possible|safe|common|normal|necessary|true|likely|better)\s+(?:to|that|for)\b"
    r"|\b(?:does|did|will)\s+it\s+take\s+to\b",
    re.I,
)
_ENTITY_MARKER = " Pictured entity: "
_WEIGHTS = {"original": 1.0, "grounded": 0.8, "history": 0.65, "keywords": 0.55}


def _terms(text: str) -> list[str]:
    return [word for word in _WORDS.findall(text.casefold()) if word not in _STOPWORDS]


def _top_entity(image_docs: list[dict]) -> str:
    hits = [doc for doc in image_docs if doc.get("source") == "image" and type(doc.get("rank")) is int
            and doc["rank"] == 1]
    if len(hits) != 1 or not isinstance(hits[0].get("text"), str):
        return ""
    header = hits[0]["text"].partition("\n")[0].rstrip("\r")
    if not header.startswith("Entity: "):
        return ""
    name = header[len("Entity: "):].strip()
    return name if name.isprintable() else ""


def plan_queries(query: str, image_docs: list[dict], previous_questions: list[str], *,
                 max_queries: int) -> list[dict[str, str]]:
    """Keep the original question first. The history argument contains questions only."""
    if not query.strip() or max_queries < 1:
        raise ValueError("a nonempty query and a positive max_queries are required")
    plans = [{"kind": "original", "text": query}]
    entity = _top_entity(image_docs)
    single_reference = len(_SINGULAR_VISUAL.findall(query)) == 1 and not _PLURAL_VISUAL.search(query)
    if entity:
        named = re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", query, re.I)
        if single_reference or named:
            plans.append({"kind": "grounded", "text": query + _ENTITY_MARKER + entity})
    if previous_questions and _FOLLOW_UP.search(query) and not _IMPERSONAL_IT.search(query):
        previous = previous_questions[-1].strip()
        if previous and previous.casefold() != query.strip().casefold():
            plans.append({"kind": "history", "text": f"{query} Previous question: {previous}"})
    keywords = " ".join(dict.fromkeys(_terms(query)))
    if keywords:
        plans.append({"kind": "keywords", "text": keywords})

    unique: list[dict[str, str]] = []
    seen = set()
    for plan in plans:
        key = tuple(_WORDS.findall(plan["text"].casefold()))
        if key not in seen:
            seen.add(key)
            unique.append(plan)
    return unique[:max_queries]


def _page_key(doc: dict) -> str:
    page = re.sub(r"_chunk_?\d+$", "", doc["doc_id"])
    url = doc.get("url") or doc.get("page_url") or page
    if isinstance(url, str) and url.lower().startswith(("https://", "http://")):
        try:
            parsed = urlsplit(url)
        except ValueError:
            return page
        return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, ""))
    return page


def _rank_bonus(rank: int) -> float:
    # Normalized reciprocal rank: rank one contributes its full query weight.
    return 10.0 / (9 + rank)


def _rerank_scores(rerank: Callable, query: str, texts: list[str]) -> tuple[list[float], list[int]]:
    scores = [float(value) for value in rerank(query, texts)]
    if len(scores) != len(texts) or not all(math.isfinite(value) for value in scores):
        raise ValueError("reranker must return one finite score per document")
    ranks = {score: rank for rank, score in enumerate(sorted(set(scores), reverse=True), 1)}
    return scores, [ranks[score] for score in scores]


def rank_web_candidates(query_plans: list[dict[str, str]], web_responses: list[list[dict]], *,
                        limit: int, rerank: Callable[[str, list[str]], list[float]] | None = None
                        ) -> tuple[list[dict], list[dict]]:
    """Fuse at page level, then diversify snippets. Return documents and a per-page audit."""
    if limit < 1 or not query_plans or len(query_plans) != len(web_responses):
        raise ValueError("positive limit and one response per query plan required")
    kinds = [plan["kind"] for plan in query_plans]
    if kinds[0] != "original" or len(kinds) != len(set(kinds)) or not set(kinds) <= _WEIGHTS.keys():
        raise ValueError("expected original first, followed by distinct supported query kinds")

    original = query_plans[0]["text"]
    original_terms = set(_terms(original))
    pages: dict[str, dict] = {}
    for plan, docs in zip(query_plans, web_responses):
        kind = plan["kind"]
        query_pages = set()
        for doc in sorted(docs, key=lambda item: item["rank"]):
            validate_docs([doc], source="web")
            key = _page_key(doc)
            if key in query_pages:
                continue  # A page gets one vote per query, even when multiple chunks match.
            query_pages.add(key)
            overlap = len(original_terms & set(_terms(doc["text"]))) / max(1, len(original_terms))
            vote = _WEIGHTS[kind] * _rank_bonus(doc["rank"])
            entry = pages.setdefault(key, {"page": key, "votes": [], "rrf": 0.0, "snippet_priority": -1.0})
            entry["votes"].append({"kind": kind, "doc_id": doc["doc_id"], "rank": doc["rank"],
                                   "retrieval_score": doc["score"], "contribution": vote})
            entry["rrf"] += vote
            priority = vote + 0.25 * overlap
            if priority > entry["snippet_priority"]:
                entry.update(doc=doc, snippet_priority=priority, query_overlap=overlap)
    for entry in pages.values():
        entry["fusion_score"] = entry["rrf"] + 0.25 * entry["query_overlap"]
        entry["ranking_score"] = entry["fusion_score"]
        entry["selected_rank"] = None
        entry["status"] = "outside_shortlist"
    ordered = sorted(pages.values(), key=lambda e: (-e["fusion_score"], e["page"]))
    if not ordered:
        return [], []
    shortlist = ordered[:max(12, 4 * limit)] if rerank else ordered[:]
    if rerank:
        texts = [entry["doc"]["text"] for entry in shortlist]
        scores, ranks = _rerank_scores(rerank, original, texts)
        grounded = next((p["text"] for p in query_plans if p["kind"] == "grounded"), None)
        if grounded:
            hint_scores, hint_ranks = _rerank_scores(rerank, grounded, texts)
        peak = shortlist[0]["fusion_score"]
        for index, entry in enumerate(shortlist):
            entry["rerank_original"] = scores[index]
            base = entry["fusion_score"] / peak
            primary = 1.0 / ranks[index]
            entry["ranking_score"] = 0.45 * base + 0.55 * primary
            if grounded:
                entry["rerank_grounded"] = hint_scores[index]
                entry["ranking_score"] = 0.45 * base + 0.45 * primary + 0.10 / hint_ranks[index]
        shortlist.sort(key=lambda e: (-e["ranking_score"], -e["fusion_score"], e["page"]))

    selected: list[dict] = []
    selected_texts: set[tuple[str, ...]] = set()
    selected_shingles: list[set[tuple[str, str, str]]] = []
    for entry in shortlist:
        if len(selected) == limit:
            entry["status"] = "past_limit"
            continue
        words = tuple(_WORDS.findall(entry["doc"]["text"].casefold()))
        shingles = set(zip(words, words[1:], words[2:]))
        if words in selected_texts or any(len(shingles & other) / max(1, len(shingles | other)) >= 0.85
                                          for other in selected_shingles):
            entry["status"] = "duplicate_snippet"
            continue
        new_rank = len(selected) + 1
        doc = entry["doc"]
        selected.append({"source": "web", "doc_id": doc["doc_id"], "text": doc["text"],
                         "rank": new_rank, "score": doc["score"]})
        selected_texts.add(words)
        selected_shingles.append(shingles)
        entry.update(status="selected", selected_rank=new_rank)

    audits = []
    for pre_rank, entry in enumerate(ordered, 1):
        audit = {key: value for key, value in entry.items() if key not in {"doc", "snippet_priority"}}
        audits.append({**audit, "representative_doc_id": entry["doc"]["doc_id"], "pre_rank": pre_rank})
    return selected, audits
