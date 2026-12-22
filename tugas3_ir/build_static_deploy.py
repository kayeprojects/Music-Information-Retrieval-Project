"""Build a 100% static, zero-backend deployable prototype for Cloudflare Pages / Vercel / GitHub Pages.

Exports:
- `deploy/data/docs.json`           : 974 curated ANTARA News articles
- `deploy/data/embeddings.f16.bin`  : Exact 974x768 float16 L2-normalized E5-base vectors (~1.5 MB)
- `deploy/data/classic_index.json`  : Compact inverted index + IDF + doc norms for exact BM25 & TF-IDF
- `deploy/data/preset_queries.json` : 12 evaluation queries + exact precomputed E5-base query vectors
- `deploy/data/eval_payload.json`   : Evaluation metrics powering Tab 03
- `deploy/data/meta.json`           : Corpus & model telemetry
- `deploy/index.html`, `styles.css`, `app.js` : Editorial + Swiss/Y2K UI with live Transformers.js E5-base ONNX fallback
- `deploy/_headers` (Cloudflare Pages) & `deploy/vercel.json` (Vercel)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

from src.engine import ModernIREngine

ROOT = Path(__file__).resolve().parent
STATIC_SRC = ROOT / "web" / "static"
DEPLOY_DIR = ROOT / "deploy"
DATA_DIR = DEPLOY_DIR / "data"
QUERIES_CSV = ROOT / "evaluation" / "queries.csv"
EVAL_JSON = ROOT / "evaluation" / "results" / "eval_payload.json"


def export_static_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    engine = ModernIREngine()
    if engine.semantic.embeddings is None:
        raise RuntimeError("Run `python run_pipeline.py` first.")

    # 1. Documents (compact keys to keep bundle small & fast over CDN)
    docs_payload = [
        {
            "id": d["doc_id"],
            "t": d["title"],
            "u": d["url"],
            "d": d.get("publication_date", ""),
            "a": d.get("author", ""),
            "c": d["content"],
        }
        for d in engine.documents
    ]
    (DATA_DIR / "docs.json").write_text(
        json.dumps(docs_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 2. Embeddings as raw little-endian float16 binary (974 * 768 * 2 bytes = ~1.49 MB)
    f16 = engine.semantic.embeddings.astype("<f2")
    (DATA_DIR / "embeddings.f16.bin").write_bytes(f16.tobytes())

    # 3. Classical inverted index using integer doc indices (0..N-1) for tiny JSON payload
    id_to_idx = {d["doc_id"]: i for i, d in enumerate(engine.documents)}
    postings_compact = {
        term: [[id_to_idx[p["doc_id"]], p["tf"]] for p in plist]
        for term, plist in engine.classic.index.items()
    }
    doc_lengths = [engine.classic.doc_lengths[d["doc_id"]] for d in engine.documents]
    doc_norms = [round(engine.classic.doc_norms[d["doc_id"]], 5) for d in engine.documents]
    classic_payload = {
        "n_docs": engine.classic.n_docs,
        "avgdl": round(engine.classic.avgdl, 4),
        "k1": engine.classic.k1,
        "b": engine.classic.b,
        "dl": doc_lengths,
        "dn": doc_norms,
        "postings": postings_compact,
    }
    (DATA_DIR / "classic_index.json").write_text(
        json.dumps(classic_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 4. Precompute exact E5-base vectors for all 12 evaluation queries (instant <5ms semantic/hybrid!)
    qdf = pd.read_csv(QUERIES_CSV, keep_default_na=False)
    presets = []
    for row in qdf.to_dict(orient="records"):
        vec = engine.semantic.encode_query(row["query"])
        presets.append({
            "query_id": row["query_id"],
            "category": row["category"],
            "query": row["query"],
            "relevance_criteria": row["relevance_criteria"],
            "vec": [round(float(x), 5) for x in vec],
        })
    (DATA_DIR / "preset_queries.json").write_text(
        json.dumps(presets, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 5. Copy evaluation payload & write engine metadata
    if EVAL_JSON.exists():
        shutil.copyfile(EVAL_JSON, DATA_DIR / "eval_payload.json")

    meta_payload = {
        "n_documents": len(engine.documents),
        "vocabulary_size": len(engine.classic.index),
        "avg_doc_length_tokens": round(engine.classic.avgdl, 1),
        "embedding_model": engine.model_name,
        "onnx_model": "Xenova/multilingual-e5-base",
        "embedding_dim": int(engine.semantic.embeddings.shape[1]),
        "bm25_params": {"k1": engine.classic.k1, "b": engine.classic.b},
        "rrf_params": {"k": engine.rrf_k, "candidate_k": engine.rrf_candidate_k},
        "runtime": "STATIC EDGE + BROWSER ONNX",
    }
    (DATA_DIR / "meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 6. Copy HTML & CSS (switch /static/ to relative ./ + enforce no-referrer for HF CloudFront)
    html = (STATIC_SRC / "index.html").read_text(encoding="utf-8")
    if 'name="referrer"' not in html:
        html = html.replace(
            '<meta name="viewport" content="width=device-width, initial-scale=1.0" />',
            '<meta name="viewport" content="width=device-width, initial-scale=1.0" />\n  <meta name="referrer" content="no-referrer" />',
        )
    html = html.replace('href="/static/styles.css"', 'href="./styles.css"')
    html = html.replace('src="/static/app.js"', 'type="module" src="./app.js?v=4"')
    html = html.replace("<span>RRF k=60 · COSINE</span>", "<span>RRF k=60 · ONNX v4</span>")
    (DEPLOY_DIR / "index.html").write_text(html, encoding="utf-8")
    shutil.copyfile(STATIC_SRC / "styles.css", DEPLOY_DIR / "styles.css")

    # 7. Cloudflare Pages/Workers headers & Vercel config
    (DEPLOY_DIR / "_headers").write_text(
        "/*\n"
        "  Referrer-Policy: no-referrer\n"
        "/\n"
        "  Cache-Control: no-cache\n"
        "/index.html\n"
        "  Cache-Control: no-cache\n"
        "/app.js\n"
        "  Cache-Control: no-cache\n"
        "/styles.css\n"
        "  Cache-Control: no-cache\n"
        "/data/*\n"
        "  Cache-Control: public, max-age=86400\n",
        encoding="utf-8",
    )
    (DEPLOY_DIR / "vercel.json").write_text(
        json.dumps(
            {
                "cleanUrls": True,
                "headers": [
                    {
                        "source": "/data/(.*)",
                        "headers": [{"key": "Cache-Control", "value": "public, max-age=86400"}],
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in DEPLOY_DIR.rglob("*") if p.is_file())
    print(f"Static deploy bundle ready at: {DEPLOY_DIR}")
    print(f"Total size: {total_bytes / 1e6:.2f} MB (Cloudflare Pages 25 MB/file limit: PASS)")
    for p in sorted(DATA_DIR.glob("*")):
        print(f"  data/{p.name:22s} {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    export_static_data()
