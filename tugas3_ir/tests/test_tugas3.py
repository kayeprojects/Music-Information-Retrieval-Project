"""Unit tests for Tugas 3 Modern IR components (corpus, classic, semantic math, RRF, metrics)."""
from __future__ import annotations

import unittest
import numpy as np

from src.corpus import build_embedding_text, strip_dateline
from src.classic import ClassicalRetrievers
from src.semantic import SemanticRetriever
from src.hybrid import HybridRRFRetriever, reciprocal_rank_fusion
from evaluation.evaluate import (
    average_precision_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


SAMPLE_DOCS = [
    {
        "doc_id": "D001",
        "title": "Sengketa royalti musik antara pencipta lagu dan penyanyi",
        "url": "https://www.antaranews.com/berita/1",
        "publication_date": "2026-08-01",
        "content": "Jakarta (ANTARA) - Polemik hak cipta dan pembayaran royalti lagu di Indonesia terus dibahas LMKN.",
    },
    {
        "doc_id": "D002",
        "title": "Festival gamelan nusantara digelar di Yogyakarta",
        "url": "https://www.antaranews.com/berita/2",
        "publication_date": "2026-08-02",
        "content": "Yogyakarta (ANTARA) - Alat musik tradisional gamelan dan karawitan dikenalkan kepada pelajar muda.",
    },
    {
        "doc_id": "D003",
        "title": "Konser jazz internasional hadirkan pianis muda Indonesia",
        "url": "https://www.antaranews.com/berita/3",
        "publication_date": "2026-08-03",
        "content": "Badung (ANTARA) - Pertunjukan musik jazz dan konser kolaborasi berlangsung meriah di Bali.",
    },
]


class TestTugas3Core(unittest.TestCase):
    def test_strip_dateline(self):
        self.assertEqual(
            strip_dateline("Jakarta (ANTARA) - Konser musik digelar malam ini."),
            "Konser musik digelar malam ini.",
        )
        self.assertEqual(
            strip_dateline("Teks tanpa dateline tetap utuh."),
            "Teks tanpa dateline tetap utuh.",
        )
        emb_text = build_embedding_text("Judul", "Badung (ANTARA) - Isi berita.")
        self.assertEqual(emb_text, "Judul. Isi berita.")

    def test_classical_retrievers_rank_relevant_first(self):
        classic = ClassicalRetrievers(SAMPLE_DOCS)
        bm25_res = classic.search_bm25("royalti pencipta lagu", top_k=3)
        tfidf_res = classic.search_tfidf("gamelan tradisional", top_k=3)
        self.assertEqual(bm25_res[0]["doc_id"], "D001")
        self.assertEqual(tfidf_res[0]["doc_id"], "D002")

    def test_semantic_cosine_and_normalization(self):
        embs = np.array([
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [1.0, 1.0, 0.0],
        ], dtype=np.float32)
        sem = SemanticRetriever(SAMPLE_DOCS, embeddings=embs)
        # Verify L2 normalization
        norms = np.linalg.norm(sem.embeddings, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)

        res = sem.search_by_vector(np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=3)
        self.assertEqual(res[0]["doc_id"], "D002")
        self.assertAlmostEqual(res[0]["score"], 1.0, places=5)
        self.assertEqual(res[1]["doc_id"], "D003")

    def test_reciprocal_rank_fusion_math(self):
        list_a = [
            {"rank": 1, "doc_id": "D001", "title": "T1", "url": "u1", "score": 5.0, "snippet": "s1"},
            {"rank": 2, "doc_id": "D002", "title": "T2", "url": "u2", "score": 3.0, "snippet": "s2"},
        ]
        list_b = [
            {"rank": 1, "doc_id": "D002", "title": "T2", "url": "u2", "score": 0.9, "snippet": "s2"},
            {"rank": 2, "doc_id": "D003", "title": "T3", "url": "u3", "score": 0.8, "snippet": "s3"},
        ]
        fused = reciprocal_rank_fusion({"bm25": list_a, "semantic": list_b}, k=60, top_k=3)
        # D002 appears in both lists: 1/62 + 1/61 -> must rank #1
        self.assertEqual(fused[0]["doc_id"], "D002")
        self.assertAlmostEqual(fused[0]["score"], 1 / 62 + 1 / 61, places=6)
        self.assertEqual(set(fused[0]["sources"]), {"bm25", "semantic"})

    def test_evaluation_metrics(self):
        retrieved = ["D001", "D002", "D003", "D004", "D005"]
        relevant = {"D002", "D004"}
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 0.4)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 5), 1.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(retrieved, relevant, 5), 0.5)
        # AP@5: hits at rank 2 (1/2) and rank 4 (2/4) -> mean = 0.5
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 5), 0.5)

    def test_hybrid_retriever_combines_both_sources(self):
        classic = ClassicalRetrievers(SAMPLE_DOCS)
        embs = np.array([
            [0.9, 0.1, 0.0],
            [0.1, 0.9, 0.0],
            [0.5, 0.5, 0.0],
        ], dtype=np.float32)
        sem = SemanticRetriever(SAMPLE_DOCS, embeddings=embs)
        sem.search = lambda q, top_k=10: sem.search_by_vector(np.array([0.8, 0.2, 0.0], dtype=np.float32), top_k=top_k, query_text=q)
        hybrid = HybridRRFRetriever(classic.search_bm25, sem.search, rrf_k=60, candidate_k=3)
        res = hybrid.search("royalti lagu", top_k=3)
        self.assertEqual(res[0]["doc_id"], "D001")
        self.assertIn("bm25", res[0]["rrf_breakdown"])
        self.assertIn("semantic", res[0]["rrf_breakdown"])


if __name__ == "__main__":
    unittest.main()
