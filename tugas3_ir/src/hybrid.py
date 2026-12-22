"""Hybrid Search combining BM25 and Semantic Search via Reciprocal Rank Fusion (RRF).

RRF(d) = sum_i 1 / (k + rank_i(d)), with standard k = 60 (Cormack et al., 2009).
Preserves transparent per-retriever rank and score provenance for UI and analysis.
"""
from __future__ import annotations

from typing import Callable


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict]],
    k: int = 60,
    top_k: int = 10,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion."""
    fused: dict[str, dict] = {}
    for source_name, items in ranked_lists.items():
        for rank_idx, item in enumerate(items, 1):
            doc_id = item["doc_id"]
            rank = int(item.get("rank", rank_idx))
            if doc_id not in fused:
                fused[doc_id] = {
                    "doc_id": doc_id,
                    "title": item["title"],
                    "url": item["url"],
                    "publication_date": item.get("publication_date", ""),
                    "snippet": item.get("snippet", ""),
                    "score": 0.0,
                    "model": "hybrid",
                    "rrf_breakdown": {},
                    "sources": [],
                }
            contribution = 1.0 / (k + rank)
            fused[doc_id]["score"] += contribution
            fused[doc_id]["rrf_breakdown"][source_name] = {
                "rank": rank,
                "score": float(item["score"]),
                "rrf_contribution": contribution,
            }
            fused[doc_id]["sources"].append(source_name)
            # Prefer BM25 snippet if available (highlights exact lexical hits), else keep existing
            if source_name == "bm25" and item.get("snippet"):
                fused[doc_id]["snippet"] = item["snippet"]

    ordered = sorted(fused.values(), key=lambda x: (-x["score"], x["doc_id"]))[:top_k]
    for rank, item in enumerate(ordered, 1):
        item["rank"] = rank
        item["score"] = float(item["score"])
    return ordered


class HybridRRFRetriever:
    def __init__(
        self,
        bm25_fn: Callable[[str, int], list[dict]],
        semantic_fn: Callable[[str, int], list[dict]],
        rrf_k: int = 60,
        candidate_k: int = 50,
    ):
        self.bm25_fn = bm25_fn
        self.semantic_fn = semantic_fn
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not query or not query.strip():
            return []
        pool_k = max(self.candidate_k, top_k * 3)
        bm25_res = self.bm25_fn(query, pool_k)
        sem_res = self.semantic_fn(query, pool_k)
        return reciprocal_rank_fusion(
            {"bm25": bm25_res, "semantic": sem_res},
            k=self.rrf_k,
            top_k=top_k,
        )
