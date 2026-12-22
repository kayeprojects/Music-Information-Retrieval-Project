"""Dense Semantic Search using Sentence Transformers (intfloat/multilingual-e5-base).

Documents and queries are encoded with asymmetric E5 prefixes (`passage: ` and `query: `)
and L2-normalized so exact cosine similarity equals the matrix-vector dot product.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np

from .classic import make_snippet

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-base"


class SemanticRetriever:
    def __init__(
        self,
        documents: list[dict],
        model_name: str = DEFAULT_MODEL_NAME,
        embeddings: np.ndarray | None = None,
        device: str | None = None,
    ):
        self.documents = list(documents)
        self.doc_by_id = {d["doc_id"]: d for d in self.documents}
        self.doc_ids = [d["doc_id"] for d in self.documents]
        self.model_name = model_name
        self._device = device
        self._model = None
        self.embeddings: np.ndarray | None = None
        if embeddings is not None:
            self.set_embeddings(embeddings)

    @property
    def is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def _get_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device = device
            self._model = SentenceTransformer(self.model_name, device=device)
        return self._model

    @property
    def device(self) -> str:
        if self._device:
            return self._device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def format_passage(self, doc: dict) -> str:
        text = doc.get("embedding_text") or f"{doc['title']}. {doc['content']}"
        return f"passage: {text}" if self.is_e5 else text

    def format_query(self, query: str) -> str:
        clean = " ".join(str(query).split())
        return f"query: {clean}" if self.is_e5 else clean

    def set_embeddings(self, embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(self.documents):
            raise ValueError(f"Embedding shape {arr.shape} does not match {len(self.documents)} documents")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.embeddings = (arr / norms).astype(np.float32)

    def build_embeddings(self, batch_size: int = 32, show_progress_bar: bool = True) -> np.ndarray:
        model = self._get_model()
        passages = [self.format_passage(doc) for doc in self.documents]
        embs = model.encode(
            passages,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self.set_embeddings(embs)
        return self.embeddings

    def save_embeddings(self, emb_path: str | Path, meta_path: str | Path) -> None:
        if self.embeddings is None:
            raise RuntimeError("Embeddings not built yet.")
        emb_path = Path(emb_path)
        meta_path = Path(meta_path)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, self.embeddings)
        meta = {
            "model_name": self.model_name,
            "n_documents": len(self.documents),
            "embedding_dim": int(self.embeddings.shape[1]),
            "normalized": True,
            "prefix_scheme": "e5 (query:/passage:)" if self.is_e5 else "none",
            "doc_ids": self.doc_ids,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_embeddings(self, emb_path: str | Path, meta_path: str | Path) -> bool:
        emb_path = Path(emb_path)
        meta_path = Path(meta_path)
        if not emb_path.exists() or not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_name") != self.model_name or meta.get("doc_ids") != self.doc_ids:
            return False
        arr = np.load(emb_path)
        self.set_embeddings(arr)
        return True

    def encode_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        vec = model.encode(
            [self.format_query(query)],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)

    def search_by_vector(self, query_vec: np.ndarray, top_k: int = 10, query_text: str = "") -> list[dict]:
        if self.embeddings is None:
            raise RuntimeError("Embeddings must be built or loaded before searching.")
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q = q / q_norm
        scores = self.embeddings @ q
        k = min(top_k, len(self.documents))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        raw_terms = [t for t in re.findall(r"[a-zA-Z0-9]+", query_text) if len(t) > 2]
        results = []
        for rank, idx in enumerate(top_idx, 1):
            doc = self.documents[int(idx)]
            results.append({
                "rank": rank,
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "url": doc["url"],
                "publication_date": doc.get("publication_date", ""),
                "score": float(scores[int(idx)]),
                "model": "semantic",
                "snippet": make_snippet(doc["content"], raw_terms),
            })
        return results

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not query or not query.strip():
            return []
        q_vec = self.encode_query(query)
        return self.search_by_vector(q_vec, top_k=top_k, query_text=query)
