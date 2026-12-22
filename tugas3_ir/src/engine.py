"""Unified facade coordinating Classical (TF-IDF, BM25), Semantic, and Hybrid RRF search."""
from __future__ import annotations

import time
from pathlib import Path

from .classic import ClassicalRetrievers
from .corpus import load_documents
from .hybrid import HybridRRFRetriever
from .semantic import DEFAULT_MODEL_NAME, SemanticRetriever

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEAN_CSV = ROOT / "data" / "dataset_clean.csv"
DEFAULT_EMB_PATH = ROOT / "artifacts" / "doc_embeddings.npy"
DEFAULT_META_PATH = ROOT / "artifacts" / "doc_metadata.json"
DEFAULT_CLASSIC_SUMMARY = ROOT / "artifacts" / "classic_index_summary.json"


class ModernIREngine:
    def __init__(
        self,
        clean_csv: str | Path = DEFAULT_CLEAN_CSV,
        emb_path: str | Path = DEFAULT_EMB_PATH,
        meta_path: str | Path = DEFAULT_META_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        rrf_candidate_k: int = 50,
        device: str | None = None,
        auto_build_embeddings: bool = False,
    ):
        self.clean_csv = Path(clean_csv)
        self.emb_path = Path(emb_path)
        self.meta_path = Path(meta_path)
        self.model_name = model_name
        self.rrf_k = rrf_k
        self.rrf_candidate_k = rrf_candidate_k

        self.documents = load_documents(self.clean_csv)
        self.doc_by_id = {d["doc_id"]: d for d in self.documents}
        self.classic = ClassicalRetrievers(self.documents, k1=bm25_k1, b=bm25_b)
        self.semantic = SemanticRetriever(self.documents, model_name=model_name, device=device)

        loaded = self.semantic.load_embeddings(self.emb_path, self.meta_path)
        if not loaded and auto_build_embeddings:
            self.semantic.build_embeddings()
            self.semantic.save_embeddings(self.emb_path, self.meta_path)

        self.hybrid = HybridRRFRetriever(
            bm25_fn=self.classic.search_bm25,
            semantic_fn=self.semantic.search,
            rrf_k=rrf_k,
            candidate_k=rrf_candidate_k,
        )

    def ensure_embeddings(self, batch_size: int = 32, force: bool = False) -> None:
        if force or self.semantic.embeddings is None:
            self.semantic.build_embeddings(batch_size=batch_size)
            self.semantic.save_embeddings(self.emb_path, self.meta_path)

    def search(self, query: str, model: str = "hybrid", top_k: int = 10) -> tuple[list[dict], float]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        key = model.strip().lower()
        t0 = time.perf_counter()
        if key in {"tfidf", "tf-idf", "vsm"}:
            res = self.classic.search_tfidf(query, top_k=top_k)
        elif key == "bm25":
            res = self.classic.search_bm25(query, top_k=top_k)
        elif key == "semantic":
            res = self.semantic.search(query, top_k=top_k)
        elif key in {"hybrid", "rrf", "hybrid_rrf"}:
            res = self.hybrid.search(query, top_k=top_k)
        else:
            raise ValueError(f"Unknown model: {model}. Choose tfidf, bm25, semantic, or hybrid.")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, round(elapsed_ms, 2)

    def compare(self, query: str, top_k: int = 5) -> dict:
        """Run BM25, Semantic, and Hybrid RRF side-by-side plus overlap diagnostics."""
        t0 = time.perf_counter()
        q_vec = self.semantic.encode_query(query)
        sem_encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        pool_k = max(self.rrf_candidate_k, top_k * 3)
        bm25_pool = self.classic.search_bm25(query, top_k=pool_k)
        bm25_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        sem_pool = self.semantic.search_by_vector(q_vec, top_k=pool_k, query_text=query)
        sem_ms = sem_encode_ms + (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        from .hybrid import reciprocal_rank_fusion
        hybrid_top = reciprocal_rank_fusion({"bm25": bm25_pool, "semantic": sem_pool}, k=self.rrf_k, top_k=top_k)
        hybrid_ms = (time.perf_counter() - t3) * 1000.0 + bm25_ms + sem_ms

        t4 = time.perf_counter()
        tfidf_top = self.classic.search_tfidf(query, top_k=top_k)
        tfidf_ms = (time.perf_counter() - t4) * 1000.0

        bm25_top = bm25_pool[:top_k]
        sem_top = sem_pool[:top_k]

        bm25_ids = {r["doc_id"] for r in bm25_top}
        sem_ids = {r["doc_id"] for r in sem_top}
        hybrid_ids = {r["doc_id"] for r in hybrid_top}

        overlap_bm25_sem = sorted(bm25_ids & sem_ids)
        union_bm25_sem = bm25_ids | sem_ids
        jaccard = len(overlap_bm25_sem) / max(len(union_bm25_sem), 1)

        return {
            "query": query,
            "top_k": top_k,
            "results": {
                "tfidf": tfidf_top,
                "bm25": bm25_top,
                "semantic": sem_top,
                "hybrid": hybrid_top,
            },
            "latency_ms": {
                "tfidf": round(tfidf_ms, 2),
                "bm25": round(bm25_ms, 2),
                "semantic": round(sem_ms, 2),
                "hybrid": round(hybrid_ms, 2),
            },
            "overlap": {
                "bm25_semantic_count": len(overlap_bm25_sem),
                "bm25_semantic_ids": overlap_bm25_sem,
                "bm25_semantic_jaccard": round(jaccard, 4),
                "hybrid_from_both_count": sum(1 for r in hybrid_top if len(r.get("sources", [])) == 2),
                "hybrid_unique_from_semantic": len((hybrid_ids & sem_ids) - bm25_ids),
                "hybrid_unique_from_bm25": len((hybrid_ids & bm25_ids) - sem_ids),
            },
        }

    def stats(self) -> dict:
        emb_shape = list(self.semantic.embeddings.shape) if self.semantic.embeddings is not None else None
        return {
            "n_documents": len(self.documents),
            "vocabulary_size": len(self.classic.index),
            "avg_doc_length_tokens": round(self.classic.avgdl, 1),
            "embedding_model": self.model_name,
            "embedding_shape": emb_shape,
            "device": self.semantic.device,
            "bm25_params": {"k1": self.classic.k1, "b": self.classic.b},
            "rrf_params": {"k": self.rrf_k, "candidate_k": self.rrf_candidate_k},
        }
