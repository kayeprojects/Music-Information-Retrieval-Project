"""Generate TREC-style pooled candidates across TF-IDF, BM25, Semantic, and Hybrid RRF."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.engine import ModernIREngine

ROOT = Path(__file__).resolve().parents[1]
QUERIES_CSV = ROOT / "evaluation" / "queries.csv"
POOL_CSV = ROOT / "evaluation" / "pool_candidates.csv"


def main(pool_depth: int = 15) -> None:
    engine = ModernIREngine()
    if engine.semantic.embeddings is None:
        raise RuntimeError("Run run_pipeline.py first to build embeddings.")

    queries = pd.read_csv(QUERIES_CSV, keep_default_na=False)
    rows: list[dict] = []
    for q in queries.to_dict(orient="records"):
        qid = q["query_id"]
        qtext = q["query"]
        seen: dict[str, dict] = {}
        for model in ("tfidf", "bm25", "semantic", "hybrid"):
            results, _ = engine.search(qtext, model=model, top_k=pool_depth)
            for r in results:
                doc_id = r["doc_id"]
                if doc_id not in seen:
                    doc = engine.doc_by_id[doc_id]
                    seen[doc_id] = {
                        "query_id": qid,
                        "category": q["category"],
                        "query": qtext,
                        "doc_id": doc_id,
                        "title": doc["title"],
                        "lead": " ".join(doc["content"].split())[:320],
                        "url": doc["url"],
                        "found_by": [],
                        "min_rank": 999,
                    }
                seen[doc_id]["found_by"].append(f"{model}#{r['rank']}")
                seen[doc_id]["min_rank"] = min(seen[doc_id]["min_rank"], r["rank"])

        for item in sorted(seen.values(), key=lambda x: (x["min_rank"], x["doc_id"])):
            item["found_by"] = "|".join(item["found_by"])
            rows.append(item)

    pool_df = pd.DataFrame(rows)
    pool_df.to_csv(POOL_CSV, index=False, encoding="utf-8-sig")
    print(f"Generated pool: {len(pool_df)} (query, doc) pairs across {len(queries)} queries -> {POOL_CSV}")
    print(pool_df.groupby("query_id").size().to_dict())


if __name__ == "__main__":
    main()
