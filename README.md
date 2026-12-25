<div align="center">

# Temu Kembali Informasi Musik Indonesia

**Sistem Information Retrieval Klasik dan Modern End-to-End pada Korpus Berita Musik Indonesia ANTARA News**

[![Python](https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Prototipe%20Web-0F766E?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Sentence Transformers](https://img.shields.io/badge/Model-multilingual--e5--base-FF3B1D?style=flat-square)](https://huggingface.co/intfloat/multilingual-e5-base)
[![Korpus](https://img.shields.io/badge/Korpus-974%20Artikel%20Terkurasi-1D4ED8?style=flat-square)](https://www.antaranews.com/tag/musik-indonesia)
[![Live Prototype](https://img.shields.io/badge/Live%20Prototype-Cloudflare%20Edge-0D0D0D?style=flat-square&logo=cloudflare&logoColor=F38020)](https://music-information-retrieval.kayeprojects.workers.dev/)

[Live Prototype](https://music-information-retrieval.kayeprojects.workers.dev/) · [Ringkasan](#ringkasan) · [Pratinjau Antarmuka](#pratinjau-antarmuka) · [Evaluasi & Grafik](#evaluasi--grafik) · [Struktur Proyek](#struktur-proyek) · [Cara Menjalankan](#cara-menjalankan)

</div>

---

## Ringkasan

Repositori ini berisi implementasi lengkap tiga tahap proyek **Temu Kembali Informasi (Information Retrieval)** pada domain berita **Musik Indonesia** bersumber dari **ANTARA News**:

1. **Tugas 1: Web Crawling & Konstruksi Korpus**
   Pengumpulan artikel dari `antaranews.com/tag/musik-indonesia` dengan kepatuhan `robots.txt`, jeda permintaan (*rate limiting*), pembersihan boilerplate HTML, penyaringan relevansi, dan deduplikasi (**997 artikel mentah**).
2. **Tugas 2: Classical Information Retrieval (`tugas2_ir/`)**
   Normalisasi teks Bahasa Indonesia, penyaringan stopword (dengan mempertahankan kata negasi), stemming imbuhan ringan, pembangunan Inverted Index, Boolean Retrieval (`AND`, `OR`, `NOT`), **TF-IDF + Cosine Similarity**, serta **BM25** (`k1=1.2`, `b=0.75`), tersedia melalui CLI dan antarmuka Streamlit.
3. **Tugas 3: Modern Information Retrieval (`tugas3_ir/`)**
   Kurasi korpus non-destruktif (**974 artikel bersih**, mengeluarkan 23 artikel roundup multi-topik dan berita non-musik), **Semantic Search** berbasis dense embedding `intfloat/multilingual-e5-base` (`768-dim`, prefiks asimetris `query:` / `passage:`, cosine similarity pada vektor L2-normalized), serta **Hybrid Search** menggunakan **Reciprocal Rank Fusion (RRF, `k=60`)**, dilengkapi prototipe web **FastAPI + Editorial Swiss/Y2K** dan Jupyter Notebook yang dapat dijalankan penuh.

---

## Pratinjau Antarmuka

### 1. Konsol Pencarian Arsip (Hybrid RRF, Semantic E5, BM25, TF-IDF)
<p align="center">
  <img src="assets/ui_search.png" alt="Antarmuka Pencarian Editorial Swiss/Y2K menampilkan hasil Hybrid RRF dan rincian peringkat" width="100%" />
</p>

### 2. Perbandingan Model 3 Kolom (Side-by-Side)
<p align="center">
  <img src="assets/ui_compare.png" alt="Perbandingan berdampingan BM25, Semantic E5-base, dan Hybrid RRF beserta telemetri overlap dan Jaccard" width="100%" />
</p>

### 3. Dashboard Evaluasi Interaktif
<p align="center">
  <img src="assets/ui_eval.png" alt="Dashboard evaluasi interaktif 12 query menampilkan kartu KPI dan tabel metrik" width="100%" />
</p>

---

## Evaluasi & Grafik

Keempat model retrieval diuji pada korpus terkurasi yang identik (**974 dokumen**), **12 query evaluasi** (6 topikal/leksikal `Q01-Q06` + 6 semantik/parafrase `Q07-Q12`), dan **pooled ground truth bergaya TREC** yang diaudit secara blind (357 pasangan query-dokumen dinilai, 205 relevan).

| Model | P@5 | R@5 | MRR@5 | MAP@5 | P@10 | R@10 | MRR@10 | MAP@10 | Latensi (CPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Cosine** | 0.8000 | 0.2433 | 0.8611 | 0.7469 | **0.7583** | **0.4635** | 0.8611 | **0.6834** | 8.6 ms |
| **BM25 (`k1=1.2, b=0.75`)** | 0.7833 | 0.2371 | 0.8333 | 0.7272 | 0.7167 | 0.4271 | 0.8417 | 0.6390 | 7.5 ms |
| **Semantic (`E5-base`)** | 0.6000 | 0.1793 | **0.9167** | 0.5061 | 0.6000 | 0.3622 | **0.9167** | 0.4630 | 192.6 ms |
| **Hybrid (`RRF k=60`)** | 0.7167 | 0.2206 | 0.8750 | 0.6417 | 0.6750 | 0.4058 | 0.8750 | 0.5703 | 196.2 ms |

### Perbandingan Performa Keseluruhan (`K = 10`)
<p align="center">
  <img src="assets/chart_overall_metrics.png" alt="Perbandingan keseluruhan Precision@10, Recall@10, MRR@10, dan MAP@10 antara TF-IDF, BM25, Semantic, dan Hybrid RRF" width="90%" />
</p>

### Profil MAP@10 per Query: Topikal (`Q01-Q06`) vs Semantik Parafrase (`Q07-Q12`)
<p align="center">
  <img src="assets/chart_per_query_map10.png" alt="Profil MAP@10 per query membandingkan BM25, Semantic E5-base, dan Hybrid RRF" width="92%" />
</p>

**Temuan Empiris Utama:**
- **Ketepatan Hasil Pertama Tertinggi (`MRR@10`):** Semantic Search (`E5-base`) meraih skor tertinggi **0.9167** (1.0000 pada seluruh query topikal) dan mampu mengatasi *vocabulary mismatch* berat pada query parafrase seperti `Q11` (*MRR 1.00 vs BM25 0.10*, overlap Top-10 `0/10`).
- **Presisi Leksikal Kuat (`MAP@10`):** Pada korpus satu domain yang homogen, TF-IDF dan BM25 (dengan bobot judul 2x) tetap paling kuat untuk query kata kunci genre dan entitas eksplisit (`Q01-Q06`).
- **Fusi Seimbang (`Hybrid RRF`):** Penggabungan BM25 dan Semantic lewat RRF (`k=60`) mendongkrak MAP@10 Semantic sebesar **+0.1073** (`0.4630 -> 0.5703`), menjaga MRR@10 di atas kedua metode klasik (`0.8750`), serta meraih MAP@10 terbaik pada query semantik `Q07`, `Q08`, dan `Q09`.

---

## Struktur Proyek

```text
.
├── (2023-489) Tugas1_IR_Crawler_Musik Indonesia [ANTARA News Web].ipynb
├── dataset_musik_indonesia_antaranews.csv
├── assets/                                   # Pratinjau UI, grafik evaluasi, dan diagram arsitektur
├── tugas2_ir/                                # Tugas 2: Classical IR
│   ├── src/                                  # Preprocessing, inverted index, Boolean, TF-IDF, BM25
│   ├── evaluation/                           # Query uji dan metrik klasik
│   ├── app.py & streamlit_app.py             # Antarmuka CLI dan Streamlit
│   └── README.md
└── tugas3_ir/                                # Tugas 3: Modern IR (Semantic + Hybrid RRF)
    ├── data/                                 # Korpus terkurasi (974 dokumen) + log eksklusi
    ├── artifacts/                            # Cache embedding L2-normalized (974 x 768)
    ├── src/                                  # Corpus, baseline klasik, semantic E5, hybrid RRF, facade
    ├── evaluation/                           # 12 query, pooled ground truth, metrik & JSON API
    ├── notebooks/                            # Notebook Colab-ready (10 bagian akademik, auto-clone & 6/6 test)
    ├── web/                                  # Backend FastAPI + UI Editorial Swiss/Y2K self-contained
    ├── deploy/                               # Bundle static siap deploy (Cloudflare Pages/Workers + ONNX browser)
    ├── tests/                                # Unit tests (6/6 lulus)
    ├── build_static_deploy.py                # Ekspor korpus, indeks klasik, & embedding f16 ke deploy/
    ├── run_pipeline.py & run_app.py          # Skrip build & launcher web lokal 1 perintah
    └── README.md
```

---

## Cara Menjalankan

### Prototipe Online (Live Deployment — Cloudflare Edge)
Prototipe Tugas 3 dapat diakses langsung tanpa instalasi di:
**https://music-information-retrieval.kayeprojects.workers.dev/**

Arsitektur deployment (`tugas3_ir/worker.js` + `tugas3_ir/deploy/`) mengekspor korpus terkurasi, indeks terbalik klasik (`BM25` & `TF-IDF`), matriks embedding `974 × 1024` (`float16`), serta 12 vektor preset untuk respons instan (`<10 ms`). Untuk query bebas baru, Cloudflare Worker (`/api/embed`) menjalankan **`@cf/baai/bge-m3`** langsung di **Cloudflare Workers AI** (**0 MB download di browser**, 10.000 Neurons/hari gratis, tanpa kartu kredit atau API key eksternal) dengan *edge cache* 24 jam.

> *Catatan:* Evaluasi offline pada tabel di atas, prototipe lokal FastAPI (`python run_app.py`), dan notebook Colab tetap menggunakan **`intfloat/multilingual-e5-base` (768d)** sesuai Laporan Final.

Untuk membangun ulang bundle static:
```bash
cd tugas3_ir
python build_static_deploy.py
```

### Prototipe Web Modern IR Lokal (Tugas 3)
```bash
cd tugas3_ir
pip install -r requirements.txt
python run_app.py
```
Buka **`http://127.0.0.1:8000`** di browser. Matriks embedding sudah tersedia di `tugas3_ir/artifacts/doc_embeddings.npy` sehingga server langsung siap dipakai tanpa menunggu encoding ulang.

Untuk membangun ulang korpus & embedding dari awal atau menjalankan ulang evaluasi dan unit test:
```bash
python run_pipeline.py --force
python -m evaluation.evaluate
python -m unittest tests.test_tugas3 -v
```

### Notebook Google Colab (Final Source Code)
Unggah [`tugas3_ir/notebooks/Tugas3_IR_Semantic_Hybrid_Search.ipynb`](tugas3_ir/notebooks/Tugas3_IR_Semantic_Hybrid_Search.ipynb) ke [Google Colab](https://colab.research.google.com/), lalu pilih **Runtime → Run all** (disarankan menggunakan runtime GPU T4). Sel pertama otomatis melakukan *clone* repositori GitHub ini dan memasang dependensi yang belum tersedia, kemudian menjalankan seluruh eksperimen, perbandingan Top-5, evaluasi 12 query, 3 grafik, dan 6/6 *unit test*.

### Mesin Pencari Klasik (Tugas 2)
```bash
cd tugas2_ir
pip install -r requirements.txt
python app.py --query "royalti lagu Indonesia" --model bm25 --top-k 10
streamlit run streamlit_app.py
```

---

## Catatan Metodologis

Semantic Search menghitung **kedekatan representasi vektor (*cosine similarity*)** dalam ruang embedding Transformer, bukan pemahaman makna seperti manusia. Dokumentasi teknis mendalam tiap tahap tersedia pada [`tugas2_ir/README.md`](tugas2_ir/README.md) dan [`tugas3_ir/README.md`](tugas3_ir/README.md).
