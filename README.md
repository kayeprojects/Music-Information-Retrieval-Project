# Indonesian Music Information Retrieval (ANTARA News)

Proyek end-to-end **Temu Kembali Informasi (Information Retrieval)** pada domain **Musik Indonesia** bersumber dari arsip berita **ANTARA News**, mencakup seluruh alur dari pengumpulan korpus (Tugas 1), sistem retrieval klasik (Tugas 2), hingga Semantic & Hybrid Search modern berbasis Transformer (Tugas 3).

## Struktur Repositori

```text
.
├── (2023-489) Tugas1_IR_Crawler_Musik Indonesia [ANTARA News Web].ipynb  # Tugas 1: Crawler & QA korpus
├── dataset_musik_indonesia_antaranews.csv                                # Korpus mentah Tugas 1 (997 artikel)
├── tugas2_ir/                                                            # Tugas 2: Classical IR (Inverted Index, Boolean, TF-IDF, BM25)
│   ├── src/                                                              # Preprocessing, indexing, Boolean, TF-IDF, BM25
│   ├── evaluation/                                                       # Query uji & evaluasi klasik
│   ├── app.py & streamlit_app.py                                         # Antarmuka CLI & Streamlit
│   └── README.md
└── tugas3_ir/                                                            # Tugas 3: Modern IR (Semantic E5-base + Hybrid RRF)
    ├── data/                                                             # Korpus terkurasi (974 artikel) & log eksklusi
    ├── artifacts/                                                        # Cached L2-normalized embeddings (974 × 768)
    ├── src/                                                              # Corpus, Classic baseline, Semantic E5, Hybrid RRF
    ├── evaluation/                                                       # 12 query (topikal & semantik), pooled GT, metrik P/R/MRR/MAP
    ├── notebooks/Tugas3_IR_Semantic_Hybrid_Search.ipynb                  # Notebook executable end-to-end
    ├── web/                                                              # Prototipe Web FastAPI + Editorial Swiss/Y2K UI
    ├── run_pipeline.py & run_app.py                                      # Build pipeline & launcher 1 perintah
    └── README.md
```

## Ringkasan Tahapan Proyek

### 1. Tugas 1 — Crawling & Konstruksi Korpus
- Sumber: `https://www.antaranews.com/tag/musik-indonesia` dengan pemeriksaan `robots.txt`, rate-limiting sopan, ekstraksi artikel bersih, filter relevansi, dan deduplikasi.
- Output: **997 artikel** berita Musik Indonesia (`doc_id`, `title`, `url`, `content`, `crawl_date`, `publication_date`, `author`, `source_tag`).

### 2. Tugas 2 — Classical Information Retrieval (`tugas2_ir/`)
- Prapemrosesan Bahasa Indonesia (case folding, normalisasi, stopword filtering dengan preservasi negasi, light affix stemming) dan pembangunan **Inverted Index**.
- Implementasi **Boolean Retrieval** (`AND`, `OR`, `NOT`, tanda kurung), **TF-IDF + Cosine Similarity**, dan **BM25** (`k1=1.2`, `b=0.75`).
- Antarmuka CLI (`app.py`) dan web (`streamlit_app.py`).

### 3. Tugas 3 — Modern Information Retrieval (`tugas3_ir/`)
- **Kurasi Non-Destruktif:** Eksklusi 23 artikel roundup (`Kemarin, ...`) dan non-musik → **974 dokumen bersih** (`data/excluded_docs.csv`), plus pembersihan dateline `"Kota (ANTARA) - "` khusus untuk teks embedding.
- **Semantic Search:** Model **`intfloat/multilingual-e5-base`** (768-dim, maks 512 token, skema asimetris `query:` / `passage:`, cosine similarity pada vektor L2-normalized).
- **Pengayaan (Hybrid Search):** **Reciprocal Rank Fusion (RRF, `k=60`)** menggabungkan kandidat Top-50 dari BM25 dan Semantic Search.
- **Evaluasi Adil (12 Query — 6 Topikal + 6 Semantik, *Blind Pooled Ground Truth* 357 kandidat / 205 relevan):**

| Model | P@5 | R@5 | MRR@5 | MAP@5 | P@10 | R@10 | MRR@10 | MAP@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF + Cosine** | 0.8000 | 0.2433 | 0.8611 | 0.7469 | **0.7583** | **0.4635** | 0.8611 | **0.6834** |
| **BM25 (`k1=1.2, b=0.75`)** | 0.7833 | 0.2371 | 0.8333 | 0.7272 | 0.7167 | 0.4271 | 0.8417 | 0.6390 |
| **Semantic (`E5-base`)** | 0.6000 | 0.1793 | **0.9167** | 0.5061 | 0.6000 | 0.3622 | **0.9167** | 0.4630 |
| **Hybrid (`RRF k=60`)** | 0.7167 | 0.2206 | 0.8750 | 0.6417 | 0.6750 | 0.4058 | 0.8750 | 0.5703 |

## Quickstart

### Menjalankan Prototipe Modern IR (Tugas 3)
```bash
cd tugas3_ir
pip install -r requirements.txt
python run_app.py
# Buka http://127.0.0.1:8000
```
*(Embedding sudah tersimpan di `tugas3_ir/artifacts/doc_embeddings.npy`. Jalankan `python run_pipeline.py --force` hanya jika ingin membangun ulang embedding dari awal).*

### Menjalankan Mesin Pencari Klasik (Tugas 2)
```bash
cd tugas2_ir
pip install -r requirements.txt
python app.py --query "royalti lagu Indonesia" --model bm25 --top-k 10
# atau web UI:
streamlit run streamlit_app.py
```

## Catatan Metodologis
Semantic Search menghitung **kedekatan representasi vektor (*cosine similarity*)** dalam ruang embedding Transformer, bukan pemahaman makna seperti manusia. Detail lengkap arsitektur dan evaluasi tiap tahap tersedia pada `tugas2_ir/README.md` dan `tugas3_ir/README.md`.
