"""Classical IR baselines (TF-IDF + Cosine & BM25) faithful to Tugas 2.

Self-contained so `tugas3_ir/` remains portable (local & Google Colab) while
preserving identical preprocessing, inverted indexing, TF-IDF cosine, and BM25
scoring (`k1=1.2`, `b=0.75`, 2x title weight) used in Tugas 2.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

STOPWORDS = set("""
ada adalah adanya adapun agak akan akankah akhirnya aku amat anda andalah antar antara
antaranya apa apakah apalagi apabila arahnya artinya asal atas atau ataupun awal
bagai bagaikan bagaimana bagaimanakah bagi bagian bahkan bahwa beberapa begitu
begini beginian belakangan belakangnya belum belumlah benar berapa berapakah
berapapun berupa besar betul biasa biasanya bila bilamana bisa bisakah boleh
bolehkah buat bukan bukankah bukanlah bukannya cara cukup cuma dahulu
dalam dan dapat dari daripada dekat demikian demikianlah dengan di dia diam
diantara dilakukan dirinya diri sendiri disini disitu dulu dua
empat enggak entah guna gunakan hal hampir hanya hanyalah hari harus haruslah
harusnya hendak hendaknya hingga ia ialah ibu ikut ingat ingin ini inilah itu
itulah jadi jadilah jangan jangankan janganlah jauh jelas jika juga jumlah
justru kadang kadang-kadang kalau kami kamilah kamu kamulah kan kapan kapanpun
karena karenanya ke keadaan kepada kepadanya kedua keduanya keinginan kelihatan
kelihatannya kembali kemudian kemungkinan kemungkinanlah kenapa
keseluruhan ketika khususnya kini kinilah kira kira-kira kita kitalah kok kurang
lagi lagian lah lain lainnya lalu lama lamanya lanjut lanjutnya lebih lewat
luar macam maka makanya makin malah mampu membuat memang memastikan memberi
memerlukan merupakan menjadi mungkin mungkinkah nah namun nanti nantinya nyaris
oleh olehnya pada padahal paling panjang pantas para pasti pastilah penting
per perlu perlunya pernah pula pun punya rasa saat saja sajalah saling sama
samalah sama-sama sampai sana sangat sangatlah satu saya sayalah se sebab
sebabnya sebagai sebagaimana sebagainya sebagian sebaik sebaiknya sebaliknya
sebanyak sebesar sebisanya sebuah sebut secara secukupnya sedang
sedangkan sedemikian sedikit sedikitnya segera sejak sejauh sejumlah sekadar
sekadarnya sekali sekaligus sekarang sekalian sekalipun sesuatu seluruh
seluruhnya semacam semakin sementara semisal semula sendiri sendirian serta
sering setidaknya setiap siapapun sini sinilah situ situasi suatu sudah
sudahkah sudahlah supaya tadi tadinya tak tanpa tapi tegas terhadap tentu
tentulah tertentu terdapat terakhir terasa tiga tiba tiba-tiba
tidak tidakkah tidaklah tiap tiap-tiap tujuh tujuan turut umumnya
ujar untuk usai waktu waktunya wah yaitu yakni yang
""".split())

# Preserve negation words for accurate query semantics.
STOPWORDS.difference_update({"bukan", "tidak", "belum", "jangan", "tanpa"})
TOKEN_RE = re.compile(r"[a-z]+", re.IGNORECASE)
REPLACEMENT_CHAR = "\ufffd"


def normalize_text(text: object) -> str:
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).replace(REPLACEMENT_CHAR, " ")
    value = value.replace("\u00a0", " ").casefold()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    value = re.sub(r"[_\d]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


@lru_cache(maxsize=100_000)
def _stem(token: str) -> str:
    original = token
    exceptions = {
        "menang", "menteri", "menengah", "menara", "mengapa", "berita", "berbagai",
        "berikut", "belajar", "terus", "terutama", "tersebut", "penyanyi", "menyanyi", "perdana",
    }
    if token in exceptions:
        return {"penyanyi": "nyanyi", "menyanyi": "nyanyi"}.get(token, token)
    if token in {"mengajak", "mengalami", "mengolah", "mengadakan"}:
        return {"mengajak": "ajak", "mengalami": "alami", "mengolah": "olah", "mengadakan": "ada"}[token]

    for suffix in ("kan", "annya", "nya", "lah", "kah", "tah", "pun", "an"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            token = token[:-len(suffix)]
            break

    if len(token) > 6:
        for prefix, restore in (
            ("meny", "s"), ("peny", "s"), ("meng", "k"), ("peng", "k"),
            ("men", "t"), ("pen", "t"), ("mem", "p"), ("pem", "p"),
        ):
            if token.startswith(prefix):
                remainder = token[len(prefix):]
                restore_deleted = remainder[:1] in "aiueo"
                if prefix in {"meng", "peng"}:
                    restore_deleted = remainder in {"embang", "irim", "umpul", "ubah", "ukur"}
                token = (restore if restore_deleted else "") + remainder
                break
        else:
            for prefix in ("me", "pe", "ber", "bel", "ter", "di", "ke", "se"):
                if token.startswith(prefix) and len(token) > len(prefix) + 3:
                    token = token[len(prefix):]
                    break
    return token if len(token) >= 3 else original


def preprocess(text: object, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    normalized = normalize_text(text)
    tokens = TOKEN_RE.findall(normalized)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def make_snippet(content: str, terms: list[str] | None = None, length: int = 260) -> str:
    """Build a readable excerpt centered near the first matched term when available."""
    text = " ".join(str(content).split())
    if not text:
        return ""
    lowered = text.casefold()
    positions = []
    if terms:
        for term in terms:
            if term and len(term) > 1:
                pos = lowered.find(term.casefold())
                if pos >= 0:
                    positions.append(pos)
    start = max(0, min(positions) - 80) if positions else 0
    if start > 0:
        space_pos = text.find(" ", start)
        if 0 < space_pos < start + 25:
            start = space_pos + 1
    end = min(len(text), start + length)
    if end < len(text):
        last_space = text.rfind(" ", start, end)
        if last_space > start + 80:
            end = last_space
    snippet = text[start:end].strip()
    return ("… " if start > 0 else "") + snippet + (" …" if end < len(text) else "")


def build_inverted_index(documents: list[dict]) -> tuple[dict[str, list[dict]], dict[str, int], dict[str, int]]:
    postings: dict[str, list[dict]] = defaultdict(list)
    doc_lengths: dict[str, int] = {}
    for doc in documents:
        doc_id = doc["doc_id"]
        counts = Counter(doc["tokens"])
        doc_lengths[doc_id] = len(doc["tokens"])
        for term, tf in counts.items():
            postings[term].append({"doc_id": doc_id, "tf": tf})
    index = {term: sorted(plist, key=lambda x: x["doc_id"]) for term, plist in sorted(postings.items())}
    df = {term: len(plist) for term, plist in index.items()}
    return index, df, doc_lengths


class ClassicalRetrievers:
    """Hosts both TF-IDF + Cosine VSM and BM25 over a shared inverted index."""

    def __init__(self, documents: list[dict], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: dict[str, dict] = {}
        tokenized_docs: list[dict] = []

        for doc in documents:
            retrieval_text = f"{doc['title']} {doc['title']} {doc['content']}"
            tokens = preprocess(retrieval_text)
            enriched = {**doc, "tokens": tokens}
            tokenized_docs.append(enriched)
            self.documents[doc["doc_id"]] = enriched

        self.index, self.df, self.doc_lengths = build_inverted_index(tokenized_docs)
        self.n_docs = len(tokenized_docs)
        self.avgdl = sum(self.doc_lengths.values()) / max(self.n_docs, 1)
        self.tf = {d["doc_id"]: Counter(d["tokens"]) for d in tokenized_docs}

        # TF-IDF precomputation (log TF, smoothed IDF, L2-normalized vectors)
        self.tfidf_idf = {
            term: math.log((self.n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in self.df.items()
        }
        self.doc_vectors: dict[str, dict[str, float]] = {}
        self.doc_norms: dict[str, float] = {}
        for doc in tokenized_docs:
            vec = {
                term: (1.0 + math.log(tf)) * self.tfidf_idf[term]
                for term, tf in self.tf[doc["doc_id"]].items()
                if tf > 0
            }
            norm = math.sqrt(sum(v * v for v in vec.values()))
            self.doc_vectors[doc["doc_id"]] = vec
            self.doc_norms[doc["doc_id"]] = norm

    def _bm25_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search_tfidf(self, query: str, top_k: int = 10) -> list[dict]:
        q_tokens = preprocess(query)
        q_counts = Counter(q_tokens)
        q_vec = {
            term: (1.0 + math.log(tf)) * self.tfidf_idf[term]
            for term, tf in q_counts.items()
            if term in self.tfidf_idf and tf > 0
        }
        if not q_vec:
            return []
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        candidates: set[str] = set()
        for term in q_vec:
            candidates.update(p["doc_id"] for p in self.index.get(term, []))

        scored: list[tuple[float, str]] = []
        for doc_id in candidates:
            d_vec = self.doc_vectors[doc_id]
            d_norm = self.doc_norms[doc_id]
            if not d_norm:
                continue
            dot = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
            score = dot / (q_norm * d_norm)
            if score > 0:
                scored.append((score, doc_id))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return self._format_results(scored[:top_k], q_tokens, model="tfidf")

    def search_bm25(self, query: str, top_k: int = 10) -> list[dict]:
        q_tokens = preprocess(query)
        if not q_tokens:
            return []
        candidates: set[str] = set()
        for term in q_tokens:
            candidates.update(p["doc_id"] for p in self.index.get(term, []))

        scored: list[tuple[float, str]] = []
        for doc_id in candidates:
            dl = self.doc_lengths[doc_id]
            score = 0.0
            tf_map = self.tf[doc_id]
            for term in q_tokens:
                freq = tf_map.get(term, 0)
                if not freq:
                    continue
                norm = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-12))
                score += self._bm25_idf(term) * (freq * (self.k1 + 1.0) / norm)
            if score > 0:
                scored.append((score, doc_id))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return self._format_results(scored[:top_k], q_tokens, model="bm25")

    def _format_results(self, scored: list[tuple[float, str]], q_tokens: list[str], model: str) -> list[dict]:
        results = []
        for rank, (score, doc_id) in enumerate(scored, 1):
            doc = self.documents[doc_id]
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "title": doc["title"],
                "url": doc["url"],
                "publication_date": doc.get("publication_date", ""),
                "score": float(score),
                "model": model,
                "snippet": make_snippet(doc["content"], q_tokens),
            })
        return results

    def save_index_summary(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_documents": self.n_docs,
            "vocabulary_size": len(self.index),
            "avgdl": round(self.avgdl, 2),
            "bm25_params": {"k1": self.k1, "b": self.b},
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
