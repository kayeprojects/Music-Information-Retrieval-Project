# Tugas 3 — Modern Information Retrieval (Semantic Search & Hybrid RRF)

Sistem Temu Kembali Informasi modern untuk korpus berita **Musik Indonesia (ANTARA News)** yang membandingkan pendekatan klasik (**TF-IDF + Cosine**, **BM25**) dengan pendekatan modern (**Semantic Search** berbasis `intfloat/multilingual-e5-base`) serta pengayaan **Hybrid Search (Reciprocal Rank Fusion / RRF)**.

**Live Prototype:** https://music-information-retrieval.kayeprojects.workers.dev/  
**Repository GitHub:** https://github.com/kayeprojects/indonesian-music-news-ir

## Struktur Proyek

```text
tugas3_ir/
├── data/
│   ├── dataset_clean.csv                      # Korpus terkurasi (non-destruktif dari Tugas 1)
│   └── excluded_docs.csv                      # Log audit artikel roundup & non-musik yang dibuang
├── artifacts/
│   ├── doc_embeddings.npy                     # Matriks embedding L2-normalized (N × 768, float32)
│   ├── doc_metadata.json                      # Metadata model & mapping urutan doc_id
│   └── classic_index_summary.json             # Ringkasan inverted index klasik
├── src/
│   ├── corpus.py                              # Kurasi dataset & pembersihan dateline embedding
│   ├── classic.py                             # Baseline TF-IDF + Cosine & BM25 (k1=1.2, b=0.75)
│   ├── semantic.py                            # Encoder intfloat/multilingual-e5-base + cosine search
│   ├── hybrid.py                              # Reciprocal Rank Fusion (RRF, k=60) + rank breakdown
│   └── engine.py                              # Unified IRFacade (search, compare, stats)
├── evaluation/
│   ├── queries.csv                            # 12 query uji (6 topikal + 6 semantik/parafrase)
│   ├── pool_candidates.csv                    # Union Top-15 kandidat dari 4 model (TREC-style pooling)
│   ├── ground_truth.csv                       # Label relevansi teraudit (0/1 + kriteria)
│   ├── build_pool.py                          # Pembangkit pool kandidat evaluasi
│   ├── evaluate.py                            # Perhitungan P@K, R@K, MRR, MAP + grafik perbandingan
│   └── results/                               # CSV hasil evaluasi, JSON API, dan grafik PNG
├── web/
│   ├── server.py                              # FastAPI backend API & static server
│   └── static/                                # Editorial + Swiss/Y2K web UI (index.html, styles.css, app.js)
├── deploy/                                    # Bundle antarmuka web siap deploy (BM25/TF-IDF + BAAI/bge-m3 1024d)
│   ├── data/                                  # docs.json, classic_index.json, embeddings.f16.bin (1024d), presets, eval
│   ├── logo.svg & assets/icons/               # Logo kustom & ikon ekosistem musik lokal CC0/ISC
│   ├── index.html, styles.css, app.js         # Antarmuka pencarian 5 tampilan (Beranda, Pencarian, Bandingkan, Evaluasi, Korpus)
│   └── _headers & vercel.json                 # Konfigurasi header no-referrer & cache
├── worker.js & wrangler.jsonc                 # Endpoint /api/embed untuk BAAI/bge-m3 (@cf/baai/bge-m3 pada Cloudflare Workers AI, cache 24 jam)
├── build_workers_ai_embeddings.py             # Skrip pembangkit vektor 974 dok + 12 preset bge-m3 untuk deploy/
├── notebooks/
│   └── Tugas3_IR_Semantic_Hybrid_Search.ipynb # Notebook Colab-ready (10 bagian akademik, auto-clone & 6/6 test)
├── tests/
│   └── test_tugas3.py                         # Unit tests komponen inti IR (6/6 lulus)
├── build_static_deploy.py                     # Ekspor artefak korpus & indeks klasik ke deploy/data/
├── run_pipeline.py                            # Build dataset terkurasi & embedding
├── run_app.py                                 # Jalankan prototipe web lokal (1 perintah)
├── Laporan_Tugas3_IR_Musik_Indonesia.pdf      # Laporan lengkap BAB I–VI + Lampiran
└── requirements.txt
```

## Instalasi & Cara Menjalankan

Python 3.10+ direkomendasikan. Dari folder `tugas3_ir/`:

```bash
pip install -r requirements.txt

# 1. Kurasi korpus & bangun embedding intfloat/multilingual-e5-base
python run_pipeline.py

# 2. Jalankan evaluasi 4 model (TF-IDF, BM25, Semantic, Hybrid RRF)
python -m evaluation.evaluate

# 3. Jalankan unit tests
python -m unittest tests.test_tugas3 -v

# 4. Jalankan prototipe web lokal (buka http://127.0.0.1:8000)
python run_app.py

# 5. (Opsional) Bangun ulang artefak deploy & publikasi ke Cloudflare Workers
python build_static_deploy.py
python build_workers_ai_embeddings.py
npx wrangler deploy
```

### Menjalankan di Google Colab

Unggah `notebooks/Tugas3_IR_Semantic_Hybrid_Search.ipynb` ke Google Colab lalu jalankan **Runtime → Run all** (disarankan GPU T4). Sel pertama otomatis mendeteksi lingkungan Colab, melakukan `git clone` repositori proyek jika folder `src/` belum ada, dan memasang pustaka yang belum terpasang sebelum menjalankan audit korpus, perbandingan Top-5, evaluasi 12 query, visualisasi, serta 6/6 unit test.

## Model & Parameter Utama

- **Model Embedding:** `intfloat/multilingual-e5-base` (Hugging Face / Sentence Transformers), 768 dimensi, panjang konteks maksimum 512 token, skema prefiks asimetris `query: ` untuk query dan `passage: ` untuk dokumen, normalisasi L2 (cosine similarity = dot product).
- **Model Live Prototype Web:** `BAAI/bge-m3` (1024 dimensi, dijalankan melalui Cloudflare Workers AI dengan ID model `@cf/baai/bge-m3`) untuk pencarian langsung pada antarmuka web online; seluruh evaluasi resmi di laporan & notebook tetap menggunakan `intfloat/multilingual-e5-base` (768 dimensi).
- **Metode Klasik Pembanding:** TF-IDF (`1 + ln(tf)`, `ln((N+1)/(df+1)) + 1`) + Cosine Similarity, serta BM25 (`k1 = 1.2`, `b = 0.75`, bobot judul 2×).
- **Pengayaan (Opsi 1 — Hybrid Search):** Reciprocal Rank Fusion (RRF) menggabungkan kandidat Top-50 dari BM25 dan Semantic Search dengan konstanta `k = 60`:
  $$\text{RRF}(d) = \sum_{i \in \{\text{BM25}, \text{Semantic}\}} \frac{1}{60 + \text{rank}_i(d)}$$

## Catatan Metodologis

- Semantic Search menghitung **kedekatan representasi vektor** (*cosine similarity*) dalam ruang embedding, bukan pemahaman makna seperti manusia.
- Dataset asli Tugas 1 (`dataset_musik_indonesia_antaranews.csv`) tidak pernah ditimpa; seluruh pembersihan dilakukan secara non-destruktif ke `data/dataset_clean.csv` dengan catatan eksklusi lengkap di `data/excluded_docs.csv`.
