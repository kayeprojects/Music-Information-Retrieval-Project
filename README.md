<div align="center">

# Indonesian Music Information Retrieval

**End-to-end Classical & Modern Information Retrieval System on ANTARA News Indonesian Music Corpus**

[![Python](https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Prototype-0F766E?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Sentence Transformers](https://img.shields.io/badge/Model-multilingual--e5--base-FF3B1D?style=flat-square)](https://huggingface.co/intfloat/multilingual-e5-base)
[![Corpus](https://img.shields.io/badge/Corpus-974%20Curated%20Articles-1D4ED8?style=flat-square)](https://www.antaranews.com/tag/musik-indonesia)

[Overview](#overview) · [Interface Preview](#interface-preview) · [Evaluation & Charts](#evaluation--charts) · [Project Structure](#project-structure) · [Quickstart](#quickstart)

</div>

---

## Overview

This repository implements a complete three-stage **Information Retrieval (IR)** pipeline focused on Indonesian music journalism from **ANTARA News**:

1. **Stage 1: Web Crawling & Corpus Construction**
   Ethical crawling from `antaranews.com/tag/musik-indonesia` with `robots.txt` compliance, rate limiting, HTML boilerplate removal, relevance filtering, and deduplication (**997 raw articles**).
2. **Stage 2: Classical Information Retrieval (`tugas2_ir/`)**
   Indonesian text normalization, stopword filtering (preserving negation terms), light affix stemming, Inverted Index construction, Boolean Retrieval (`AND`, `OR`, `NOT`), **TF-IDF + Cosine Similarity**, and **BM25** (`k1=1.2`, `b=0.75`), served via CLI and Streamlit.
3. **Stage 3: Modern Information Retrieval (`tugas3_ir/`)**
   Non-destructive corpus curation (**974 clean articles**, excluding 23 multi-topic roundups and off-topic items), dense **Semantic Search** using `intfloat/multilingual-e5-base` (`768-dim`, `query:` / `passage:` asymmetric prefixes, L2-normalized cosine similarity), and **Hybrid Search** via **Reciprocal Rank Fusion (RRF, `k=60`)**, bundled with a self-contained **FastAPI + Editorial Swiss/Y2K** web interface and an executable Jupyter Notebook.

---

## Interface Preview

### 1. Archival Search Console (Hybrid RRF, Semantic E5, BM25, TF-IDF)
<p align="center">
  <img src="assets/ui_search.png" alt="Editorial Swiss/Y2K Search Interface showing Hybrid RRF results and rank breakdown" width="100%" />
</p>

### 2. Three-Lane Side-by-Side Model Comparison
<p align="center">
  <img src="assets/ui_compare.png" alt="Side-by-side comparison of BM25, Semantic E5-base, and Hybrid RRF with overlap and Jaccard telemetry" width="100%" />
</p>

### 3. Interactive Evaluation Dashboard
<p align="center">
  <img src="assets/ui_eval.png" alt="Interactive 12-query evaluation dashboard showing KPI cards and metric tables" width="100%" />
</p>

---

## Evaluation & Charts

All four retrieval models were benchmarked on the exact same curated corpus (**974 documents**), **12 evaluation queries** (6 topical/lexical `Q01-Q06` + 6 semantic/paraphrase `Q07-Q12`), and a **blind TREC-style pooled ground truth** (357 judged query-document pairs, 205 relevant).

| Model | P@5 | R@5 | MRR@5 | MAP@5 | P@10 | R@10 | MRR@10 | MAP@10 | Latency (CPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Cosine** | 0.8000 | 0.2433 | 0.8611 | 0.7469 | **0.7583** | **0.4635** | 0.8611 | **0.6834** | 8.6 ms |
| **BM25 (`k1=1.2, b=0.75`)** | 0.7833 | 0.2371 | 0.8333 | 0.7272 | 0.7167 | 0.4271 | 0.8417 | 0.6390 | 7.5 ms |
| **Semantic (`E5-base`)** | 0.6000 | 0.1793 | **0.9167** | 0.5061 | 0.6000 | 0.3622 | **0.9167** | 0.4630 | 192.6 ms |
| **Hybrid (`RRF k=60`)** | 0.7167 | 0.2206 | 0.8750 | 0.6417 | 0.6750 | 0.4058 | 0.8750 | 0.5703 | 196.2 ms |

### Overall Retrieval Performance (`K = 10`)
<p align="center">
  <img src="assets/chart_overall_metrics.png" alt="Overall comparison of Precision@10, Recall@10, MRR@10, and MAP@10 across TF-IDF, BM25, Semantic, and Hybrid RRF" width="90%" />
</p>

### Per-Query MAP@10 Profile: Topical (`Q01-Q06`) vs Semantic Paraphrase (`Q07-Q12`)
<p align="center">
  <img src="assets/chart_per_query_map10.png" alt="Per-query MAP@10 profile comparing BM25, Semantic E5-base, and Hybrid RRF" width="92%" />
</p>

**Key Empirical Takeaways:**
- **Highest First-Hit Accuracy (`MRR@10`):** Semantic Search (`E5-base`) achieved **0.9167** overall (1.0000 on topical queries) and resolved severe vocabulary mismatch on paraphrase queries such as `Q11` (*MRR 1.00 vs BM25 0.10*, Top-10 overlap `0/10`).
- **Strong Lexical Precision (`MAP@10`):** On a homogeneous single-domain corpus, TF-IDF and BM25 (with 2x title weighting) remain strongest on explicit genre/entity queries (`Q01-Q06`).
- **Balanced Fusion (`Hybrid RRF`):** Combining BM25 and Semantic via RRF (`k=60`) lifted Semantic MAP@10 by **+0.1073** (`0.4630 -> 0.5703`), kept MRR@10 above both classical baselines (`0.8750`), and achieved the top MAP@10 on semantic queries `Q07`, `Q08`, and `Q09`.

---

## Project Structure

```text
.
├── (2023-489) Tugas1_IR_Crawler_Musik Indonesia [ANTARA News Web].ipynb
├── dataset_musik_indonesia_antaranews.csv
├── assets/                                   # Curated UI previews and evaluation charts
├── tugas2_ir/                                # Stage 2: Classical IR
│   ├── src/                                  # Preprocessing, inverted index, Boolean, TF-IDF, BM25
│   ├── evaluation/                           # Classical queries and metrics
│   ├── app.py & streamlit_app.py             # CLI and Streamlit interfaces
│   └── README.md
└── tugas3_ir/                                # Stage 3: Modern IR (Semantic + Hybrid RRF)
    ├── data/                                 # Curated corpus (974 docs) + exclusion log
    ├── artifacts/                            # Precomputed L2-normalized embeddings (974 x 768)
    ├── src/                                  # Corpus, classic baseline, semantic E5, hybrid RRF, facade
    ├── evaluation/                           # 12 queries, blind pooled ground truth, metrics & JSON API
    ├── notebooks/                            # Executable end-to-end Jupyter Notebook
    ├── web/                                  # FastAPI backend + self-contained Editorial Swiss/Y2K UI
    ├── tests/                                # Unit tests
    ├── run_pipeline.py & run_app.py          # Build script & single-command web launcher
    └── README.md
```

---

## Quickstart

### Modern IR Web Prototype (Stage 3)
```bash
cd tugas3_ir
pip install -r requirements.txt
python run_app.py
```
Open **`http://127.0.0.1:8000`** in your browser. Precomputed embeddings are included in `tugas3_ir/artifacts/doc_embeddings.npy` so startup is immediate.

To rebuild the curated dataset and embeddings from scratch or re-run evaluation & tests:
```bash
python run_pipeline.py --force
python -m evaluation.evaluate
python -m unittest tests.test_tugas3 -v
```

### Classical Search Engine (Stage 2)
```bash
cd tugas2_ir
pip install -r requirements.txt
python app.py --query "royalti lagu Indonesia" --model bm25 --top-k 10
streamlit run streamlit_app.py
```

---

## Methodological Note

Semantic Search computes **vector representation proximity (cosine similarity)** in a Transformer embedding space rather than human-like semantic understanding. Detailed architecture, formulas, and stage-specific documentation are available in [`tugas2_ir/README.md`](tugas2_ir/README.md) and [`tugas3_ir/README.md`](tugas3_ir/README.md).
