"""Generate 1024-dim @cf/baai/bge-m3 embeddings via live Cloudflare Workers AI.

Re-encodes the 974 curated ANTARA News documents and 12 preset evaluation queries
using the live Worker endpoint (temporarily batch-enabled) so the Cloudflare web
dashboard matches the live Workers AI vector space with 0 MB browser download.

Keeps local `artifacts/doc_embeddings.npy` (768-dim E5-base) and `evaluation/results/`
untouched so the Final Report, Colab notebook, and local FastAPI app remain intact.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.corpus import load_documents

ENDPOINT = "https://music-information-retrieval.kayeprojects.workers.dev/api/embed"
CLEAN_CSV = ROOT / "data" / "dataset_clean.csv"
QUERIES_CSV = ROOT / "evaluation" / "queries.csv"
DEPLOY_DATA_DIR = ROOT / "deploy" / "data"

BATCH_SIZE = 15
MAX_DOC_CHARS = 1800
EXPECTED_DIM = 1024
MAX_RETRIES = 4


def call_batch(texts: list[str]) -> list[list[float]]:
    payload = json.dumps({"texts": texts}).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(
            ENDPOINT,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vectors = data.get("vectors")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise RuntimeError(f"Expected {len(texts)} vectors, got {len(vectors) if isinstance(vectors, list) else None}")
            if data.get("dim") != EXPECTED_DIM:
                raise RuntimeError(f"Unexpected dim: {data.get('dim')}")
            return vectors
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            last_err = RuntimeError(f"HTTP {e.code}: {body}")
            if e.code < 500 and e.code != 429:
                raise last_err
        except Exception as e:
            last_err = e
        wait_s = min(2 ** attempt, 10)
        print(f"  [retry {attempt}/{MAX_RETRIES}] {last_err} — waiting {wait_s}s...")
        time.sleep(wait_s)
    raise RuntimeError(f"Batch failed after {MAX_RETRIES} retries: {last_err}")


def main() -> None:
    DEPLOY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_documents(CLEAN_CSV)
    doc_texts = [d["embedding_text"][:MAX_DOC_CHARS] for d in docs]
    print(f"Loaded {len(docs)} documents. Encoding via {ENDPOINT} (batch_size={BATCH_SIZE})...")

    all_doc_vecs: list[list[float]] = []
    t0 = time.time()
    for start in range(0, len(doc_texts), BATCH_SIZE):
        batch = doc_texts[start : start + BATCH_SIZE]
        vecs = call_batch(batch)
        all_doc_vecs.extend(vecs)
        done = len(all_doc_vecs)
        if done % 150 == 0 or done == len(doc_texts):
            elapsed = time.time() - t0
            print(f"  Docs encoded: {done}/{len(doc_texts)} ({elapsed:.1f}s)")

    arr = np.asarray(all_doc_vecs, dtype=np.float32)
    assert arr.shape == (len(docs), EXPECTED_DIM), f"Bad doc embedding shape: {arr.shape}"
    assert np.isfinite(arr).all(), "Non-finite values in doc embeddings!"
    norms = np.linalg.norm(arr, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"Bad norms: min={norms.min()}, max={norms.max()}"

    emb_path = DEPLOY_DATA_DIR / "embeddings.f16.bin"
    raw_f16 = arr.astype("<f2").tobytes()
    emb_path.write_bytes(raw_f16)
    expected_bytes = len(docs) * EXPECTED_DIM * 2
    assert len(raw_f16) == expected_bytes, f"Expected {expected_bytes} bytes, got {len(raw_f16)}"
    print(f"Wrote {emb_path} ({len(raw_f16):,} bytes, shape={arr.shape}, norm_range=[{norms.min():.5f}, {norms.max():.5f}])")

    # Encode 12 preset queries in one batch
    qdf = pd.read_csv(QUERIES_CSV, keep_default_na=False)
    q_texts = [str(r["query"]).strip() for r in qdf.to_dict(orient="records")]
    print(f"Encoding {len(q_texts)} preset queries...")
    q_vecs = call_batch(q_texts)
    q_arr = np.asarray(q_vecs, dtype=np.float32)
    assert q_arr.shape == (len(q_texts), EXPECTED_DIM), f"Bad preset shape: {q_arr.shape}"
    assert np.isfinite(q_arr).all(), "Non-finite values in preset vectors!"
    q_norms = np.linalg.norm(q_arr, axis=1)
    assert np.allclose(q_norms, 1.0, atol=1e-3), f"Bad preset norms: min={q_norms.min()}, max={q_norms.max()}"

    presets = []
    for row, vec in zip(qdf.to_dict(orient="records"), q_vecs):
        presets.append({
            "query_id": row["query_id"],
            "category": row["category"],
            "query": row["query"],
            "relevance_criteria": row["relevance_criteria"],
            "vec": [round(float(x), 5) for x in vec],
        })
    preset_path = DEPLOY_DATA_DIR / "preset_queries.json"
    preset_path.write_text(json.dumps(presets, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {preset_path} ({len(presets)} presets, dim={EXPECTED_DIM})")

    # Update deploy/data/meta.json
    meta_path = DEPLOY_DATA_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["embedding_model"] = "@cf/baai/bge-m3"
    meta["benchmark_model"] = "intfloat/multilingual-e5-base"
    meta["embedding_dim"] = EXPECTED_DIM
    meta["runtime"] = "CLOUDFLARE WORKERS AI · 0 MB"
    meta.pop("onnx_model", None)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {meta_path}")
    print("DONE — Workers AI @cf/baai/bge-m3 embeddings ready!")


if __name__ == "__main__":
    main()
