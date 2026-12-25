/**
 * Tugas 3 — Modern IR Engine (Search-First Home + 4 Workspace Views)
 * Custom queries are embedded server-side via BAAI/bge-m3 (@cf/baai/bge-m3).
 */

const STOPWORDS = new Set(
  `ada adalah adanya adapun agak akan akankah akhirnya aku amat anda andalah antar antara
  antaranya apa apakah apalagi apabila arahnya artinya asal atas atau ataupun awal
  bagai bagaikan bagaimana bagaimanakah bagi bagian bahkan bahwa beberapa begitu
  begini beginian belakangan belakangnya belumlah benar berapa berapakah
  berapapun berupa besar betul biasa biasanya bila bilamana bisa bisakah boleh
  bolehkah buat bukankah bukanlah bukannya cara cukup cuma dahulu
  dalam dan dapat dari daripada dekat demikian demikianlah dengan di dia diam
  diantara dilakukan dirinya diri sendiri disini disitu dulu dua
  empat enggak entah guna gunakan hal hampir hanya hanyalah hari harus haruslah
  harusnya hendak hendaknya hingga ia ialah ibu ikut ingat ingin ini inilah itu
  itulah jadi jadilah jangankan janganlah jauh jelas jika juga jumlah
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
  sudahkah sudahlah supaya tadi tadinya tak tapi tegas terhadap tentu
  tentulah tertentu terdapat terakhir terasa tiga tiba tiba-tiba
  tidakkah tidaklah tiap tiap-tiap tujuh tujuan turut umumnya
  ujar untuk usai waktu waktunya wah yaitu yakni yang`.trim().split(/\s+/)
);

const STEM_EXCEPTIONS = {
  menang: "menang", menteri: "menteri", menengah: "menengah", menara: "menara",
  mengapa: "mengapa", berita: "berita", berbagai: "berbagai", berikut: "berikut",
  belajar: "belajar", terus: "terus", terutama: "terutama", tersebut: "tersebut",
  penyanyi: "nyanyi", menyanyi: "nyanyi", perdana: "perdana",
  mengajak: "ajak", mengalami: "alami", mengolah: "olah", mengadakan: "ada",
};

const stemCache = new Map();

function stemToken(token) {
  if (stemCache.has(token)) return stemCache.get(token);
  const original = token;
  if (Object.prototype.hasOwnProperty.call(STEM_EXCEPTIONS, token)) {
    const out = STEM_EXCEPTIONS[token];
    stemCache.set(original, out);
    return out;
  }
  let t = token;
  for (const suffix of ["kan", "annya", "nya", "lah", "kah", "tah", "pun", "an"]) {
    if (t.length > suffix.length + 3 && t.endsWith(suffix)) {
      t = t.slice(0, -suffix.length);
      break;
    }
  }
  if (t.length > 6) {
    let matchedNasal = false;
    const nasals = [
      ["meny", "s"], ["peny", "s"], ["meng", "k"], ["peng", "k"],
      ["men", "t"], ["pen", "t"], ["mem", "p"], ["pem", "p"],
    ];
    for (const [prefix, restore] of nasals) {
      if (t.startsWith(prefix)) {
        const rem = t.slice(prefix.length);
        let restoreDeleted = "aiueo".includes(rem.charAt(0));
        if (prefix === "meng" || prefix === "peng") {
          restoreDeleted = ["embang", "irim", "umpul", "ubah", "ukur"].includes(rem);
        }
        t = (restoreDeleted ? restore : "") + rem;
        matchedNasal = true;
        break;
      }
    }
    if (!matchedNasal) {
      for (const prefix of ["me", "pe", "ber", "bel", "ter", "di", "ke", "se"]) {
        if (t.startsWith(prefix) && t.length > prefix.length + 3) {
          t = t.slice(prefix.length);
          break;
        }
      }
    }
  }
  const finalTok = t.length >= 3 ? t : original;
  stemCache.set(original, finalTok);
  return finalTok;
}

function preprocess(text) {
  if (!text) return [];
  const norm = String(text)
    .normalize("NFKC")
    .replaceAll("\ufffd", " ")
    .replaceAll("\u00a0", " ")
    .toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/g, " ")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/[_\d]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const matches = norm.match(/[a-z]+/g) || [];
  const out = [];
  for (const tok of matches) {
    if (STOPWORDS.has(tok)) continue;
    const stemmed = stemToken(tok);
    if (stemmed.length > 1 && !STOPWORDS.has(stemmed)) out.push(stemmed);
  }
  return out;
}

function makeSnippet(content, terms, length = 260) {
  const text = String(content || "").replace(/\s+/g, " ").trim();
  if (!text) return "";
  const lowered = text.toLowerCase();
  const positions = [];
  for (const term of terms || []) {
    if (term && term.length > 1) {
      const pos = lowered.indexOf(term.toLowerCase());
      if (pos >= 0) positions.push(pos);
    }
  }
  let start = positions.length ? Math.max(0, Math.min(...positions) - 80) : 0;
  if (start > 0) {
    const sp = text.indexOf(" ", start);
    if (sp > 0 && sp < start + 25) start = sp + 1;
  }
  let end = Math.min(text.length, start + length);
  if (end < text.length) {
    const lastSp = text.lastIndexOf(" ", end);
    if (lastSp > start + 80) end = lastSp;
  }
  const snippet = text.slice(start, end).trim();
  return (start > 0 ? "… " : "") + snippet + (end < text.length ? " …" : "");
}

function float16ToFloat32Array(buffer) {
  const u16 = new Uint16Array(buffer);
  const f32 = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    let val;
    if (e === 0) {
      val = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 31) {
      val = f ? NaN : (s ? -Infinity : Infinity);
    } else {
      val = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    f32[i] = val;
  }
  return f32;
}

function normalizeQueryKey(q) {
  return String(q || "").trim().toLowerCase().replace(/\s+/g, " ");
}

function reciprocalRankFusion(rankedLists, k = 60, topK = 10) {
  const fused = new Map();
  for (const [sourceName, items] of Object.entries(rankedLists)) {
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const rank = item.rank || i + 1;
      const docId = item.doc_id;
      if (!fused.has(docId)) {
        fused.set(docId, {
          doc_id: docId,
          title: item.title,
          url: item.url,
          publication_date: item.publication_date || "",
          snippet: item.snippet || "",
          score: 0,
          model: "hybrid",
          rrf_breakdown: {},
          sources: [],
        });
      }
      const entry = fused.get(docId);
      const contrib = 1.0 / (k + rank);
      entry.score += contrib;
      entry.rrf_breakdown[sourceName] = {
        rank,
        score: item.score,
        rrf_contribution: contrib,
      };
      entry.sources.push(sourceName);
      if (sourceName === "bm25" && item.snippet) {
        entry.snippet = item.snippet;
      }
    }
  }
  const ordered = Array.from(fused.values())
    .sort((a, b) => (b.score - a.score) || a.doc_id.localeCompare(b.doc_id))
    .slice(0, topK);
  ordered.forEach((item, idx) => {
    item.rank = idx + 1;
  });
  return ordered;
}

class StaticIREngine {
  constructor() {
    this.docs = [];
    this.docById = new Map();
    this.classic = null;
    this.embeddings = null;
    this.dim = 1024;
    this.meta = null;
    this.presets = [];
    this.presetVecMap = new Map();
    this.queryVecCache = new Map();
    this.evalPayload = null;
  }

  async init(onStatus) {
    onStatus("MEMUAT KORPUS & VEKTOR STATIS…");
    const v = "bge-m3-v1";
    const [docsRes, classicRes, embRes, presetRes, metaRes, evalRes] = await Promise.all([
      fetch(`./data/docs.json?v=${v}`),
      fetch(`./data/classic_index.json?v=${v}`),
      fetch(`./data/embeddings.f16.bin?v=${v}`),
      fetch(`./data/preset_queries.json?v=${v}`),
      fetch(`./data/meta.json?v=${v}`, { cache: "no-cache" }),
      fetch(`./data/eval_payload.json?v=${v}`),
    ]);
    this.docs = await docsRes.json();
    for (const d of this.docs) this.docById.set(d.id, d);
    this.classic = await classicRes.json();
    this.embeddings = float16ToFloat32Array(await embRes.arrayBuffer());
    this.presets = await presetRes.json();
    for (const p of this.presets) {
      this.presetVecMap.set(normalizeQueryKey(p.query), new Float32Array(p.vec));
    }
    this.meta = await metaRes.json();
    this.dim = this.meta.embedding_dim || 1024;
    if (evalRes.ok) {
      this.evalPayload = await evalRes.json();
    }
  }

  searchTfidf(query, topK = 10) {
    const tokens = preprocess(query);
    if (!tokens.length) return [];
    const { n_docs: N, dn, postings } = this.classic;
    const qCounts = new Map();
    for (const t of tokens) qCounts.set(t, (qCounts.get(t) || 0) + 1);

    const qVec = new Map();
    let qNormSq = 0;
    for (const [term, tf] of qCounts.entries()) {
      const plist = postings[term];
      if (!plist) continue;
      const idf = Math.log((N + 1) / (plist.length + 1)) + 1.0;
      const w = (1.0 + Math.log(tf)) * idf;
      qVec.set(term, { w, idf, plist });
      qNormSq += w * w;
    }
    if (!qVec.size || qNormSq === 0) return [];
    const qNorm = Math.sqrt(qNormSq);

    const dotByDoc = new Map();
    for (const { w, idf, plist } of qVec.values()) {
      for (let i = 0; i < plist.length; i++) {
        const [docIdx, docTf] = plist[i];
        const dw = (1.0 + Math.log(docTf)) * idf;
        dotByDoc.set(docIdx, (dotByDoc.get(docIdx) || 0) + w * dw);
      }
    }

    const scored = [];
    for (const [docIdx, dot] of dotByDoc.entries()) {
      const dNorm = dn[docIdx];
      if (!dNorm) continue;
      const score = dot / (qNorm * dNorm);
      if (score > 0) scored.push([score, docIdx]);
    }
    scored.sort((a, b) => (b[0] - a[0]) || this.docs[a[1]].id.localeCompare(this.docs[b[1]].id));
    return scored.slice(0, topK).map(([score, idx], i) => this._formatDoc(idx, score, i + 1, "tfidf", tokens));
  }

  searchBm25(query, topK = 10) {
    const tokens = preprocess(query);
    if (!tokens.length) return [];
    const { n_docs: N, avgdl, k1, b, dl, postings } = this.classic;
    const scoreByDoc = new Map();
    for (const term of tokens) {
      const plist = postings[term];
      if (!plist) continue;
      const df = plist.length;
      const idf = Math.log(1.0 + (N - df + 0.5) / (df + 0.5));
      for (let i = 0; i < plist.length; i++) {
        const [docIdx, freq] = plist[i];
        const norm = freq + k1 * (1.0 - b + (b * dl[docIdx]) / Math.max(avgdl, 1e-12));
        const contrib = idf * ((freq * (k1 + 1.0)) / norm);
        scoreByDoc.set(docIdx, (scoreByDoc.get(docIdx) || 0) + contrib);
      }
    }
    const scored = [];
    for (const [docIdx, score] of scoreByDoc.entries()) {
      if (score > 0) scored.push([score, docIdx]);
    }
    scored.sort((a, b) => (b[0] - a[0]) || this.docs[a[1]].id.localeCompare(this.docs[b[1]].id));
    return scored.slice(0, topK).map(([score, idx], i) => this._formatDoc(idx, score, i + 1, "bm25", tokens));
  }

  async encodeQueryVector(query) {
    const key = normalizeQueryKey(query);
    if (this.presetVecMap.has(key)) {
      return { vec: this.presetVecMap.get(key), source: "preset" };
    }
    if (this.queryVecCache.has(key)) {
      return { vec: this.queryVecCache.get(key), source: "cache" };
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      const res = await fetch("./api/embed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
        signal: controller.signal,
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(data?.error || `HTTP ${res.status}`);
      }
      if (!Array.isArray(data?.vector) || data.vector.length !== this.dim) {
        throw new Error(`Invalid vector shape from /api/embed (expected ${this.dim}d)`);
      }
      const vec = new Float32Array(data.vector);
      this.queryVecCache.set(key, vec);
      return { vec, source: "workers-ai" };
    } catch (err) {
      if (err?.name === "AbortError") {
        throw new Error("Waktu tunggu layanan embedding habis (timeout 15 detik). Silakan coba lagi.");
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  searchByVector(qVec, topK = 10, queryText = "") {
    const N = this.docs.length;
    const D = this.dim;
    const embs = this.embeddings;
    let normSq = 0;
    for (let j = 0; j < D; j++) normSq += qVec[j] * qVec[j];
    const invNorm = normSq > 0 ? 1.0 / Math.sqrt(normSq) : 0;
    if (!invNorm) return [];

    const scores = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let dot = 0;
      const base = i * D;
      for (let j = 0; j < D; j++) dot += embs[base + j] * qVec[j];
      scores[i] = dot * invNorm;
    }
    const indices = Array.from({ length: N }, (_, i) => i);
    indices.sort((a, b) => scores[b] - scores[a]);
    const rawTerms = (queryText.match(/[a-zA-Z0-9]+/g) || []).filter((w) => w.length > 2);
    return indices
      .slice(0, topK)
      .map((idx, i) => this._formatDoc(idx, scores[idx], i + 1, "semantic", rawTerms));
  }

  async search(query, model = "hybrid", topK = 10) {
    const t0 = performance.now();
    let results = [];
    let encoderSource = "lexical";
    if (model === "tfidf") {
      results = this.searchTfidf(query, topK);
    } else if (model === "bm25") {
      results = this.searchBm25(query, topK);
    } else if (model === "semantic") {
      const { vec, source } = await this.encodeQueryVector(query);
      encoderSource = source;
      results = this.searchByVector(vec, topK, query);
    } else {
      const poolK = Math.max(this.meta.rrf_params?.candidate_k || 50, topK * 3);
      const bm25Pool = this.searchBm25(query, poolK);
      const { vec, source } = await this.encodeQueryVector(query);
      encoderSource = source;
      const semPool = this.searchByVector(vec, poolK, query);
      results = reciprocalRankFusion(
        { bm25: bm25Pool, semantic: semPool },
        this.meta.rrf_params?.k || 60,
        topK
      );
    }
    return {
      query,
      model,
      top_k: topK,
      latency_ms: Math.round((performance.now() - t0) * 100) / 100,
      total: results.length,
      encoder_source: encoderSource,
      results,
    };
  }

  async compare(query, topK = 5) {
    const poolK = Math.max(this.meta.rrf_params?.candidate_k || 50, topK * 3);
    const t0 = performance.now();
    const { vec } = await this.encodeQueryVector(query);
    const semEncMs = performance.now() - t0;

    const t1 = performance.now();
    const bm25Pool = this.searchBm25(query, poolK);
    const bm25Ms = performance.now() - t1;

    const t2 = performance.now();
    const semPool = this.searchByVector(vec, poolK, query);
    const semMs = semEncMs + (performance.now() - t2);

    const t3 = performance.now();
    const hybridTop = reciprocalRankFusion(
      { bm25: bm25Pool, semantic: semPool },
      this.meta.rrf_params?.k || 60,
      topK
    );
    const hybridMs = (performance.now() - t3) + bm25Ms + semMs;

    const t4 = performance.now();
    const tfidfTop = this.searchTfidf(query, topK);
    const tfidfMs = performance.now() - t4;

    const bm25RankMap = {};
    for (const r of bm25Pool) bm25RankMap[r.doc_id] = r.rank;

    const bm25Top = bm25Pool.slice(0, topK);
    const semTop = semPool.slice(0, topK);
    const bm25Ids = new Set(bm25Top.map((r) => r.doc_id));
    const semIds = new Set(semTop.map((r) => r.doc_id));
    const overlap = [...bm25Ids].filter((id) => semIds.has(id));
    const unionSize = new Set([...bm25Ids, ...semIds]).size;

    return {
      query,
      top_k: topK,
      results: { tfidf: tfidfTop, bm25: bm25Top, semantic: semTop, hybrid: hybridTop },
      bm25_rank_map: bm25RankMap,
      latency_ms: {
        tfidf: Math.round(tfidfMs * 100) / 100,
        bm25: Math.round(bm25Ms * 100) / 100,
        semantic: Math.round(semMs * 100) / 100,
        hybrid: Math.round(hybridMs * 100) / 100,
      },
      overlap: {
        bm25_semantic_count: overlap.length,
        bm25_semantic_jaccard: Math.round((overlap.length / Math.max(unionSize, 1)) * 10000) / 10000,
        hybrid_from_both_count: hybridTop.filter((r) => (r.sources || []).length === 2).length,
      },
    };
  }

  _formatDoc(idx, score, rank, model, terms) {
    const d = this.docs[idx];
    return {
      rank,
      doc_id: d.id,
      title: d.t,
      url: d.u,
      publication_date: d.d || "",
      score: Number(score),
      model,
      snippet: makeSnippet(d.c, terms),
    };
  }
}

// ---------- Consistent Inline SVG Icons (Lucide 1.75 stroke) ----------
const svgIcon = (paths, size = 14, extraClass = "") =>
  `<svg class="icon${extraClass ? " " + extraClass : ""}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;

const ICONS = {
  calendar: svgIcon(`<rect width="18" height="18" x="3" y="4" rx="2"/><line x1="16" x2="16" y1="2" y2="6"/><line x1="8" x2="8" y1="2" y2="6"/><line x1="3" x2="21" y1="10" y2="10"/>`, 12),
  bookOpen: svgIcon(`<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>`, 13),
  copy: svgIcon(`<rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>`, 14),
  check: svgIcon(`<path d="M20 6 9 17l-5-5"/>`, 14),
  info: svgIcon(`<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>`, 16),
  search: svgIcon(`<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>`, 14),
  barChart: svgIcon(`<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>`, 14),
  layers: svgIcon(`<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>`, 14),
  disc: svgIcon(`<circle cx="12" cy="12" r="10"/><path d="M6 12c0-1.7.7-3.2 1.8-4.2"/><circle cx="12" cy="12" r="2"/><path d="M18 12c0 1.7-.7 3.2-1.8 4.2"/>`, 11, "icon-vinyl"),
  scale: svgIcon(`<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>`, 11),
  ticket: svgIcon(`<path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/><path d="M13 5v2"/><path d="M13 17v2"/><path d="M13 11v2"/>`, 11),
  waves: svgIcon(`<path d="M2 10v3"/><path d="M6 6v11"/><path d="M10 3v18"/><path d="M14 8v7"/><path d="M18 5v13"/><path d="M22 10v3"/>`, 11),
  music: svgIcon(`<circle cx="8" cy="18" r="4"/><path d="M12 18V2l7 4"/>`, 11),
  pause: `<svg class="icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`,
  play: `<svg class="icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>`,
};

const PLATFORM_BADGES = [
  { key: "spotify", label: "Spotify", src: "./assets/icons/spotify-icon.svg" },
  { key: "apple music", label: "Apple Music", src: "./assets/icons/applemusic.svg" },
  { key: "youtube", label: "YouTube", src: "./assets/icons/youtube-icon.svg" },
  { key: "tiktok", label: "TikTok", src: "./assets/icons/tiktok-icon.svg" },
];

function detectArticleBadge(title, snippetOrText = "") {
  const t = String(title || "").toLowerCase();
  for (const p of PLATFORM_BADGES) {
    if (t.includes(p.key)) {
      return {
        kind: "platform",
        label: p.label,
        html: `<img class="badge-img" src="${p.src}" width="12" height="12" alt="" aria-hidden="true" />`,
      };
    }
  }
  if (/\b(royalti|hak cipta|lmkn|wamik|lmi|uu hak cipta|pencipta lagu)\b/.test(t)) {
    return { kind: "domain", tone: "royalti", label: "Royalti", html: ICONS.scale };
  }
  if (/\b(konser|festival|tur |panggung|tiket|java jazz|pestapora|synchroniz)/.test(t)) {
    return { kind: "domain", tone: "konser", label: "Konser", html: ICONS.ticket };
  }
  if (/\b(album|single|ep|rilis|merilis|lagu baru|mini album|comeback)\b/.test(t)) {
    return { kind: "domain", tone: "rilisan", label: "Rilisan", html: ICONS.disc };
  }
  if (/\b(tradisional|gamelan|angklung|keroncong|dangdut|sasando|daerah|nusantara)\b/.test(t)) {
    return { kind: "domain", tone: "tradisi", label: "Tradisi", html: ICONS.waves };
  }
  const body = String(snippetOrText || "").toLowerCase();
  if (body) {
    for (const p of PLATFORM_BADGES) {
      if (body.includes(p.key)) {
        return {
          kind: "platform",
          label: p.label,
          html: `<img class="badge-img" src="${p.src}" width="12" height="12" alt="" aria-hidden="true" />`,
        };
      }
    }
  }
  return { kind: "domain", tone: "musik", label: "Musik", html: ICONS.music };
}

function renderArticleBadge(title, text = "") {
  const b = detectArticleBadge(title, text);
  const toneCls = b.tone ? ` tone-${b.tone}` : "";
  return `<span class="entity-badge entity-${b.kind}${toneCls}">${b.html}<span>${esc(b.label)}</span></span>`;
}

// ---------- UI State & DOM References ----------
const ROUTES = ["home", "search", "compare", "eval", "corpus"];
const SHOWCASE_QUERIES = {
  q11: "peluncuran karya perdana atau kembalinya penyanyi lokal ke panggung hiburan",
  q07: "sengketa hukum pembayaran hak cipta antara pencipta lagu dan penyanyi",
};

const engine = new StaticIREngine();
const state = {
  route: "home",
  model: "hybrid",
  topK: 10,
  lastQuery: "",
  lastSearchData: null,
  yearFilter: "all",
  evalLoaded: false,
  corpusLoaded: false,
  corpusYear: "all",
  corpusQuery: "",
  corpusPage: 1,
  corpusPageSize: 25,
  ready: false,
};

const els = {
  corpusMeta: document.getElementById("corpus-meta"),
  searchPanel: document.getElementById("search-panel"),
  modelGroup: document.getElementById("model-control-group"),
  heroForm: document.getElementById("hero-form"),
  heroInput: document.getElementById("hero-query-input"),
  form: document.getElementById("search-form"),
  input: document.getElementById("query-input"),
  clearBtn: document.getElementById("clear-query-btn"),
  submitBtn: document.getElementById("submit-btn"),
  topK: document.getElementById("topk-select"),
  sampleChips: document.getElementById("sample-chips"),
  railPresets: document.getElementById("rail-presets"),
  yearFilters: document.getElementById("year-filters"),
  scoreDist: document.getElementById("score-dist"),
  copyBtn: document.getElementById("copy-results-btn"),
  searchMeta: document.getElementById("search-meta"),
  searchMetaText: document.getElementById("search-meta-text"),
  searchMetaHint: document.getElementById("search-meta-hint"),
  searchResults: document.getElementById("search-results"),
  compareSummary: document.getElementById("compare-summary"),
  compareGrid: document.getElementById("compare-grid"),
  evalContent: document.getElementById("eval-content"),
  corpusContent: document.getElementById("corpus-content"),
  drawer: document.getElementById("doc-drawer"),
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  drawerClose: document.getElementById("drawer-close"),
  drawerDocId: document.getElementById("drawer-doc-id"),
  drawerTitle: document.getElementById("drawer-title"),
  drawerMeta: document.getElementById("drawer-meta"),
  drawerText: document.getElementById("drawer-text"),
  drawerLink: document.getElementById("drawer-link"),
};

const MODEL_LABELS = {
  tfidf: "TF-IDF + Cosine",
  bm25: "BM25",
  semantic: "Semantic (BGE-M3)",
  hybrid: "Hybrid (RRF)",
};

const EVAL_MODEL_LABELS = {
  tfidf: "TF-IDF + Cosine",
  bm25: "BM25",
  semantic: "Semantic (E5-base)",
  hybrid: "Hybrid (RRF)",
};

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

function fmtDate(raw) {
  if (!raw) return "";
  const m = String(raw).match(/^(\d{4}-\d{2}-\d{2})/);
  return m ? m[1] : String(raw);
}

function getYearBucket(pubDate) {
  const y = String(pubDate || "").slice(0, 4);
  if (y === "2026" || y === "2025" || y === "2024") return y;
  if (y >= "2020" && y <= "2023") return "2020-2023";
  return "other";
}

function highlightSnippet(snippet, queryText) {
  const safe = esc(snippet);
  const rawTokens = (String(queryText || "").match(/[a-zA-ZÀ-ÿ0-9]{3,}/g) || [])
    .map((t) => t.toLowerCase())
    .filter((t) => !STOPWORDS.has(t));
  const unique = [...new Set(rawTokens)].sort((a, b) => b.length - a.length).slice(0, 10);
  if (!unique.length) return safe;
  const escaped = unique.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  return safe.replace(re, `<mark class="kw-hl">$1</mark>`);
}

function defaultMetaLine() {
  const m = engine.meta;
  if (!m) return "MEMUAT METADATA KORPUS…";
  return `KORPUS: ${m.n_documents.toLocaleString("id-ID")} ARTIKEL · ${m.embedding_model.toUpperCase()} [${m.embedding_dim}D] · HYBRID RRF`;
}

function syncModelButtons(model) {
  state.model = model;
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.model === model);
  });
}

function syncClearBtn() {
  els.clearBtn.hidden = !els.input.value.trim();
}

function parseRouteFromHash() {
  const clean = window.location.hash.replace(/^#\/?/, "").split("?")[0].trim().toLowerCase();
  return ROUTES.includes(clean) ? clean : "home";
}

function navigate(route, options = {}) {
  const target = ROUTES.includes(route) ? route : "home";
  const desiredHash = target === "home" ? "#/" : `#/${target}`;
  if (!options.fromHash && window.location.hash !== desiredHash) {
    history.pushState(null, "", desiredHash);
  }
  applyRoute(target, options);
}

function applyRoute(route, options = {}) {
  state.route = route;
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.route === route;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-view").forEach((sec) => {
    const active = sec.id === `view-${route}`;
    sec.classList.toggle("is-active", active);
    sec.hidden = !active;
  });

  const isWorkspace = route === "search" || route === "compare";
  els.searchPanel.hidden = !isWorkspace;
  els.modelGroup.style.display = route === "compare" ? "none" : "flex";

  if (options.scrollTop !== false) {
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  if (route === "eval" && state.ready && !state.evalLoaded) {
    renderEvaluation();
  } else if (route === "corpus" && state.ready && !state.corpusLoaded) {
    renderCorpus();
  } else if (route === "compare" && state.lastQuery && state.ready && !options.skipRun) {
    runCompare(state.lastQuery);
  } else if (route === "search" && state.lastQuery && state.ready && !options.skipRun) {
    runSearch(state.lastQuery);
  }
}

function renderRrfStack(item) {
  if (!item.rrf_breakdown) return "";
  const b = item.rrf_breakdown.bm25;
  const s = item.rrf_breakdown.semantic;
  return `
    <div class="rrf-stack">
      <div class="rrf-chip"><span>BM25 RANK</span><strong>${b ? "#" + pad2(b.rank) : "—"}</strong></div>
      <div class="rrf-chip"><span>BGE-M3 SEM</span><strong>${s ? "#" + pad2(s.rank) + " · " + s.score.toFixed(3) : "—"}</strong></div>
    </div>`;
}

function meterScale(score, model, maxScore) {
  if (model === "semantic" || model === "tfidf") {
    return Math.max(0.08, Math.min(1, score));
  }
  if (maxScore > 0) return Math.max(0.1, Math.min(1, score / maxScore));
  return 0.5;
}

function updateYearFilterPills(results) {
  const counts = { all: results.length, "2026": 0, "2025": 0, "2024": 0, "2020-2023": 0 };
  for (const r of results) {
    const b = getYearBucket(r.publication_date);
    if (b in counts) counts[b]++;
  }
  els.yearFilters.querySelectorAll(".year-pill").forEach((pill) => {
    const y = pill.dataset.year;
    const baseLabel = y === "all" ? "Semua" : y === "2020-2023" ? "2020–23" : y;
    pill.innerHTML = results.length
      ? `${baseLabel} <span class="yp-count">(${counts[y] ?? 0})</span>`
      : baseLabel;
    pill.classList.toggle("is-active", y === state.yearFilter);
  });
}

function renderScoreDist(filteredResults, model) {
  if (!filteredResults.length) {
    els.scoreDist.innerHTML = `<div class="rail-empty">Tidak ada dokumen pada filter aktif.</div>`;
    els.copyBtn.disabled = true;
    return;
  }
  els.copyBtn.disabled = false;
  const top = filteredResults.slice(0, 6);
  const maxScore = Math.max(...top.map((r) => r.score), 0.0001);
  els.scoreDist.innerHTML = top
    .map((r) => {
      const ratio = meterScale(r.score, model, maxScore);
      return `
        <div class="score-dist-row">
          <span>${esc(r.doc_id)}</span>
          <div class="sd-bar"><div class="sd-fill ${esc(model)}" style="--scale:${ratio.toFixed(4)}"></div></div>
          <span class="sd-val">${r.score.toFixed(3)}</span>
        </div>`;
    })
    .join("");
}

function renderSearchResults() {
  const data = state.lastSearchData;
  if (!data) return;

  updateYearFilterPills(data.results);

  const filtered = state.yearFilter === "all"
    ? data.results
    : data.results.filter((r) => getYearBucket(r.publication_date) === state.yearFilter);

  const sourceBadge =
    data.encoder_source === "preset" ? "PRESET"
    : data.encoder_source === "cache" ? "CACHE"
    : data.encoder_source === "workers-ai" ? "LIVE"
    : "LEKSIKAL";

  els.searchMeta.hidden = false;
  const yearNote = state.yearFilter === "all" ? "" : ` · FILTER ${state.yearFilter}`;
  els.searchMetaText.textContent = `${pad2(filtered.length)}/${pad2(data.total)} HASIL · “${data.query}” · ${MODEL_LABELS[data.model].toUpperCase()} · ${data.latency_ms} MS${yearNote}`;
  els.searchMetaHint.textContent =
    data.model === "hybrid"
      ? `FUSI: RRF(k=60) BM25 + BGE-M3 (${sourceBadge})`
      : data.model === "semantic"
      ? `METRIK: COSINE SIMILARITY (${sourceBadge})`
      : "METRIK: PEMBOBOTAN LEKSIKAL";

  renderScoreDist(filtered, data.model);

  if (!filtered.length) {
    const emptyMsg = data.results.length
      ? `Tidak ada hasil di rentang tahun <strong>${esc(state.yearFilter)}</strong>. Klik filter <strong>Semua</strong> di panel kanan untuk menampilkan seluruh hasil.`
      : `Coba istilah berbeda atau aktifkan mode <strong>SEMANTIC AI</strong> / <strong>HYBRID RRF</strong> untuk pencocokan berbasis kedekatan vektor.`;
    els.searchResults.innerHTML = `<div class="empty-state"><div class="empty-kicker">0 HITS // NO MATCH</div><h2>Tidak ditemukan dokumen yang cocok.</h2><p>${emptyMsg}</p></div>`;
    return;
  }

  const maxScore = Math.max(...filtered.map((x) => x.score), 0.0001);
  const scoreLabel =
    data.model === "hybrid" ? "RRF SCORE"
    : data.model === "semantic" ? "COSINE SIM"
    : data.model === "bm25" ? "BM25 SCORE"
    : "TF-IDF COS";

  els.searchResults.innerHTML = filtered
    .map((r, i) => {
      const ratio = meterScale(r.score, data.model, maxScore);
      const delay = Math.min(i, 7) * 35;
      return `
        <article class="result-row" style="--stagger-delay:${delay}ms">
          <div class="row-index">
            <span class="rank-num">${pad2(r.rank)}</span>
            <span class="doc-code">${esc(r.doc_id)}</span>
          </div>
          <div class="row-main">
            <div class="row-kicker">
              ${renderArticleBadge(r.title, r.snippet)}
              <span>ANTARA NEWS</span>
              ${r.publication_date ? `<span>/</span>${ICONS.calendar}<span>${esc(fmtDate(r.publication_date))}</span>` : ""}
            </div>
            <h3 class="card-title"><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a></h3>
            <p class="card-snippet">${highlightSnippet(r.snippet, data.query)}</p>
            <div class="row-footer">
              <span class="url-mono">${esc(r.url.replace("https://www.antaranews.com/", "antaranews.com/"))}</span>
              <button type="button" class="btn-link" data-open-doc="${esc(r.doc_id)}">${ICONS.bookOpen}<span>BACA ARTIKEL</span></button>
            </div>
          </div>
          <div class="row-telemetry">
            <div>
              <div class="score-block-label">${scoreLabel}</div>
              <div class="score-readout ${esc(data.model)}">${r.score.toFixed(4)}</div>
              <div class="score-meter"><div class="score-meter-fill ${esc(data.model)}" style="--scale:${ratio.toFixed(4)}"></div></div>
            </div>
            ${renderRrfStack(r)}
          </div>
        </article>`;
    })
    .join("");

  bindDocButtons(els.searchResults);
}

async function runSearch(query) {
  if (!state.ready) return;
  state.lastQuery = query;
  els.input.value = query;
  els.heroInput.value = query;
  syncClearBtn();

  els.submitBtn.disabled = true;
  els.submitBtn.querySelector("span").textContent = "MENCARI…";
  document.body.classList.add("is-scanning");
  try {
    const data = await engine.search(query, state.model, state.topK);
    state.lastSearchData = data;
    els.corpusMeta.textContent = defaultMetaLine();
    renderSearchResults();
  } catch (err) {
    els.corpusMeta.textContent = defaultMetaLine();
    els.searchResults.innerHTML = `<div class="empty-state"><div class="empty-kicker">GANGGUAN ENCODER</div><h2>Gagal menjalankan Semantic encoder BGE-M3.</h2><p>${esc(err?.message || err)}. Coba mode <strong>BM25</strong> atau pilih salah satu <strong>Preset Query</strong>.</p></div>`;
  } finally {
    document.body.classList.remove("is-scanning");
    els.submitBtn.disabled = false;
    els.submitBtn.querySelector("span").textContent = "CARI";
  }
}

function renderDeltaBadge(docId, semRank, bm25RankMap) {
  const bRank = bm25RankMap ? bm25RankMap[docId] : undefined;
  if (!bRank) {
    return `<span class="delta-badge is-new" title="Tidak masuk Top-50 BM25">NEW</span>`;
  }
  const diff = bRank - semRank;
  if (diff > 0) return `<span class="delta-badge is-up" title="BM25 peringkat #${bRank}">↑ +${diff}</span>`;
  if (diff < 0) return `<span class="delta-badge is-down" title="BM25 peringkat #${bRank}">↓ ${diff}</span>`;
  return `<span class="delta-badge is-same" title="Peringkat sama dengan BM25">SAME</span>`;
}

async function runCompare(query) {
  if (!state.ready) return;
  state.lastQuery = query;
  els.input.value = query;
  els.heroInput.value = query;
  syncClearBtn();

  els.submitBtn.disabled = true;
  els.submitBtn.querySelector("span").textContent = "MEMUAT…";
  document.body.classList.add("is-scanning");
  try {
    const k = Math.min(state.topK, 10);
    const data = await engine.compare(query, k);
    els.corpusMeta.textContent = defaultMetaLine();

    const bm25Set = new Set(data.results.bm25.map((x) => x.doc_id));
    const semSet = new Set(data.results.semantic.map((x) => x.doc_id));
    const sharedCount = data.overlap.bm25_semantic_count;
    const lexOnlyCount = Math.max(0, data.results.bm25.length - sharedCount);
    const semOnlyCount = Math.max(0, data.results.semantic.length - sharedCount);
    const totalUnion = Math.max(lexOnlyCount + sharedCount + semOnlyCount, 1);

    els.compareSummary.hidden = false;
    els.compareSummary.innerHTML = `
      <div class="compare-summary-top">
        <div>QUERY // “${esc(data.query)}” (TOP-${pad2(data.top_k)})</div>
        <div class="compare-kpis">
          <span class="compare-kpi">OVERLAP: <strong>${sharedCount}/${data.top_k}</strong> (J=${data.overlap.bm25_semantic_jaccard})</span>
          <span class="compare-kpi">HYBRID (DUA MODEL): <strong>${data.overlap.hybrid_from_both_count}/${data.top_k}</strong></span>
          <span class="compare-kpi">LATENCY: <strong>BM25 ${data.latency_ms.bm25}ms · BGE-M3 ${data.latency_ms.semantic}ms</strong></span>
        </div>
      </div>
      <div class="overlap-track" role="img" aria-label="Distribusi overlap: ${lexOnlyCount} hanya BM25, ${sharedCount} ditemukan keduanya, ${semOnlyCount} hanya Semantic">
        <div class="overlap-seg lex" style="width:${(lexOnlyCount / totalUnion * 100).toFixed(1)}%"></div>
        <div class="overlap-seg shared" style="width:${(sharedCount / totalUnion * 100).toFixed(1)}%"></div>
        <div class="overlap-seg sem" style="width:${(semOnlyCount / totalUnion * 100).toFixed(1)}%"></div>
      </div>
      <div class="overlap-legend">
        <span class="ov-leg-item"><span class="ov-swatch lex"></span>Hanya BM25 (${lexOnlyCount})</span>
        <span class="ov-leg-item"><span class="ov-swatch shared"></span>Ditemukan keduanya (${sharedCount})</span>
        <span class="ov-leg-item"><span class="ov-swatch sem"></span>Hanya Semantic (${semOnlyCount})</span>
      </div>
    `;

    const cols = [
      { key: "bm25", title: "[A] BM25 KLASIK" },
      { key: "semantic", title: "[B] SEMANTIC BGE-M3" },
      { key: "hybrid", title: "[C] HYBRID RRF k=60" },
    ];

    els.compareGrid.innerHTML = cols
      .map((c) => {
        const list = data.results[c.key] || [];
        const itemsHtml = list.length
          ? list
              .map((r, i) => {
                const shared = bm25Set.has(r.doc_id) && semSet.has(r.doc_id);
                const semOnly = !bm25Set.has(r.doc_id) && semSet.has(r.doc_id);
                const cls = shared ? "is-shared" : semOnly ? "is-sem-only" : "";
                const tagHtml = shared
                  ? `<span class="tag-badge shared">KEDUANYA</span>`
                  : semOnly
                  ? `<span class="tag-badge sem-only">SEMANTIC</span>`
                  : `<span class="tag-badge bm25-only">BM25</span>`;
                const deltaHtml = c.key === "semantic"
                  ? renderDeltaBadge(r.doc_id, r.rank, data.bm25_rank_map)
                  : "";
                const delay = Math.min(i, 7) * 30;
                return `
                  <div class="compare-item ${cls}" style="--stagger-delay:${delay}ms">
                    <div class="compare-item-top">
                      <div class="row-kicker" style="margin:0">
                        <strong>#${pad2(r.rank)}</strong>
                        <span>${esc(r.doc_id)}</span>
                        ${tagHtml}
                        ${deltaHtml}
                        ${renderArticleBadge(r.title, r.snippet)}
                      </div>
                      <span class="score-chip ${c.key}">${r.score.toFixed(4)}</span>
                    </div>
                    <h4 class="compare-item-title"><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a></h4>
                    ${c.key === "hybrid" ? renderRrfStack(r) : ""}
                    <p class="compare-item-snippet">${esc(r.snippet)}</p>
                    <button type="button" class="btn-link" data-open-doc="${esc(r.doc_id)}">${ICONS.bookOpen}<span>LIHAT TEKS</span></button>
                  </div>`;
              })
              .join("")
          : `<div class="empty-state" style="padding:20px"><p>Tidak ada hasil.</p></div>`;

        return `
          <div class="compare-col">
            <div class="compare-col-head ${c.key}">
              <h3>${c.title}</h3>
              <span class="doc-code">${data.latency_ms[c.key]} MS</span>
            </div>
            <div class="compare-items">${itemsHtml}</div>
          </div>`;
      })
      .join("");

    bindDocButtons(els.compareGrid);
  } catch (err) {
    els.corpusMeta.textContent = defaultMetaLine();
    els.compareGrid.innerHTML = `<div class="empty-state full-span"><h2>Gagal membandingkan model</h2><p>${esc(err?.message || err)}</p></div>`;
  } finally {
    document.body.classList.remove("is-scanning");
    els.submitBtn.disabled = false;
    els.submitBtn.querySelector("span").textContent = "CARI";
  }
}

// ---------- Inline SVG Chart Builders (View 03 Evaluation) ----------
function buildGroupedBarSvg({ groups, series, yMax = 1.0, height = 230, width = 560 }) {
  const padL = 42, padR = 16, padT = 18, padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const nGroups = groups.length;
  const nSeries = series.length;
  const groupW = plotW / nGroups;
  const barGap = 4;
  const barW = Math.min(28, (groupW - 26 - barGap * (nSeries - 1)) / nSeries);

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0].map((v) => {
    const y = padT + plotH * (1 - v / yMax);
    const dash = v === 0 ? "" : `stroke-dasharray="3 3"`;
    return `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="${v === 0 ? "#0D0D0D" : "#CFCDC4"}" ${dash} />
      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="11" fill="#666560">${v.toFixed(2)}</text>`;
  }).join("");

  const bars = groups.map((g, gi) => {
    const totalW = nSeries * barW + (nSeries - 1) * barGap;
    const gx = padL + gi * groupW + (groupW - totalW) / 2;
    const rects = series.map((s, si) => {
      const val = Math.max(0, Math.min(yMax, s.values[gi] || 0));
      const bh = (val / yMax) * plotH;
      const x = gx + si * (barW + barGap);
      const y = padT + plotH - bh;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="${s.color}">
        <title>${esc(s.label)} — ${esc(g)}: ${val.toFixed(4)}</title>
      </rect>`;
    }).join("");
    const labelX = padL + gi * groupW + groupW / 2;
    return `${rects}<text x="${labelX.toFixed(1)}" y="${height - 14}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11.5" font-weight="600" fill="#0D0D0D">${esc(g)}</text>`;
  }).join("");

  return `<svg viewBox="0 0 ${width} ${height}" style="width:100%;min-width:340px;height:auto;display:block" role="img" aria-label="Grafik perbandingan metrik retrieval">${gridLines}${bars}</svg>`;
}

function renderEvaluation() {
  const data = engine.evalPayload;
  if (!data) {
    els.evalContent.innerHTML = `<div class="empty-state"><h2>Data evaluasi tidak ditemukan.</h2></div>`;
    return;
  }
  state.evalLoaded = true;
  const byModel = Object.fromEntries(data.overall.map((r) => [r.model, r]));
  const bestMap = [...data.overall].sort((a, b) => b["map@10"] - a["map@10"])[0];
  const rrfGain = byModel.hybrid["map@10"] - byModel.semantic["map@10"];

  const MODEL_COLORS = {
    tfidf: "#9CA3AF",
    bm25: "#27272A",
    semantic: "#FF3B1D",
    hybrid: "#1D4ED8",
  };
  const modelOrder = ["tfidf", "bm25", "semantic", "hybrid"];

  const overallChartSvg = buildGroupedBarSvg({
    groups: ["P@10", "R@10", "MRR@10", "MAP@10"],
    series: modelOrder.map((m) => ({
      label: EVAL_MODEL_LABELS[m],
      color: MODEL_COLORS[m],
      values: [
        byModel[m]["p@10"],
        byModel[m]["r@10"],
        byModel[m]["mrr@10"],
        byModel[m]["map@10"],
      ],
    })),
  });

  const catLookup = {};
  for (const row of data.by_category) {
    catLookup[`${row.category}:${row.model}`] = row;
  }
  const catChartSvg = buildGroupedBarSvg({
    groups: ["Topikal (Q01–Q06)", "Semantik (Q07–Q12)"],
    series: modelOrder.map((m) => ({
      label: EVAL_MODEL_LABELS[m],
      color: MODEL_COLORS[m],
      values: [
        catLookup[`topical:${m}`]?.["map@10"] || 0,
        catLookup[`semantic:${m}`]?.["map@10"] || 0,
      ],
    })),
  });

  const legendHtml = modelOrder
    .map((m) => `<span class="chart-leg-item"><span class="chart-swatch" style="background:${MODEL_COLORS[m]}"></span>${EVAL_MODEL_LABELS[m]}</span>`)
    .join("");

  const overallRows = data.overall
    .map(
      (r) => `
      <tr class="${r.model === bestMap.model ? "row-highlight" : ""}">
        <td><strong>${EVAL_MODEL_LABELS[r.model] || r.model}</strong></td>
        <td class="num">${r["p@5"].toFixed(4)}</td>
        <td class="num">${r["r@5"].toFixed(4)}</td>
        <td class="num">${r["mrr@5"].toFixed(4)}</td>
        <td class="num">${r["map@5"].toFixed(4)}</td>
        <td class="num">${r["p@10"].toFixed(4)}</td>
        <td class="num">${r["r@10"].toFixed(4)}</td>
        <td class="num">${r["mrr@10"].toFixed(4)}</td>
        <td class="num">${r["map@10"].toFixed(4)}</td>
      </tr>`
    )
    .join("");

  const catRows = data.by_category
    .map(
      (r) => `
      <tr>
        <td>${r.category === "topical" ? "Topikal / Leksikal (Q01–Q06)" : "Semantik / Parafrase (Q07–Q12)"}</td>
        <td><strong>${EVAL_MODEL_LABELS[r.model] || r.model}</strong></td>
        <td class="num">${r["p@5"].toFixed(4)}</td>
        <td class="num">${r["p@10"].toFixed(4)}</td>
        <td class="num">${r["r@10"].toFixed(4)}</td>
        <td class="num">${r["mrr@10"].toFixed(4)}</td>
        <td class="num">${r["map@10"].toFixed(4)}</td>
      </tr>`
    )
    .join("");

  const pqMap = {};
  for (const r of data.per_query) {
    if (!pqMap[r.query_id]) pqMap[r.query_id] = { query_id: r.query_id, category: r.category, query: r.query, rel: r.relevant_total };
    pqMap[r.query_id][r.model] = r["map@10"];
  }
  const pqRows = Object.values(pqMap)
    .map(
      (q) => `
      <tr>
        <td class="doc-code">${esc(q.query_id)}</td>
        <td><span class="chip-kind ${esc(q.category)}">${q.category === "topical" ? "TOP" : "SEM"}</span></td>
        <td><button type="button" class="q-link-btn" data-compare-q="${esc(q.query)}">${esc(q.query)}</button></td>
        <td class="num">${q.rel}</td>
        <td class="num">${(q.tfidf ?? 0).toFixed(3)}</td>
        <td class="num">${(q.bm25 ?? 0).toFixed(3)}</td>
        <td class="num">${(q.semantic ?? 0).toFixed(3)}</td>
        <td class="num">${(q.hybrid ?? 0).toFixed(3)}</td>
      </tr>`
    )
    .join("");

  els.evalContent.innerHTML = `
    <div class="transparency-banner">
      ${ICONS.info}
      <div><strong>Catatan Transparansi Model:</strong> Grafik &amp; tabel evaluasi offline di bawah ini bersumber dari benchmark laporan akhir dan notebook Colab menggunakan <code>intfloat/multilingual-e5-base</code> (768d). Sementara itu, pencarian langsung pada Tab 01 &amp; 02 menggunakan <code>BAAI/bge-m3</code> (1024d; inferensi melalui Cloudflare Workers AI dengan ID model <code>@cf/baai/bge-m3</code>).</div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card hero-enter" style="--delay: 0ms">
        <div class="kpi-label">01 / MAP@10 TERTINGGI</div>
        <div class="kpi-value">${bestMap["map@10"].toFixed(3)}</div>
        <div class="kpi-sub">${EVAL_MODEL_LABELS[bestMap.model]}</div>
      </div>
      <div class="kpi-card is-accent hero-enter" style="--delay: 40ms">
        <div class="kpi-label">02 / MRR@10 TERTINGGI</div>
        <div class="kpi-value">${Math.max(...data.overall.map((x) => x["mrr@10"])).toFixed(3)}</div>
        <div class="kpi-sub">Semantic E5-base (Rank #1)</div>
      </div>
      <div class="kpi-card hero-enter" style="--delay: 80ms">
        <div class="kpi-label">03 / GAIN RRF VS SEMANTIC</div>
        <div class="kpi-value">${rrfGain >= 0 ? "+" : ""}${rrfGain.toFixed(3)}</div>
        <div class="kpi-sub">Peningkatan MAP@10 fusi Hybrid</div>
      </div>
      <div class="kpi-card hero-enter" style="--delay: 120ms">
        <div class="kpi-label">04 / POOLED GROUND TRUTH</div>
        <div class="kpi-value">${data.n_relevant_labels}</div>
        <div class="kpi-sub">Relevan / ${data.n_judged_pairs} kandidat (${data.n_queries} query)</div>
      </div>
    </div>

    <div class="eval-charts-grid">
      <div class="chart-card">
        <div class="table-card-head">
          <h3>GRAFIK 01 // METRIK KESELURUHAN @K=10</h3>
          <span>12 QUERY BENCHMARK</span>
        </div>
        <div class="chart-card-body">${overallChartSvg}</div>
        <div class="chart-legend">${legendHtml}</div>
      </div>

      <div class="chart-card">
        <div class="table-card-head">
          <h3>GRAFIK 02 // MAP@10 TOPIKAL VS SEMANTIK</h3>
          <span>KONTRAS KATEGORI</span>
        </div>
        <div class="chart-card-body">${catChartSvg}</div>
        <div class="chart-legend">${legendHtml}</div>
      </div>
    </div>

    <div class="table-card">
      <div class="table-card-head">
        <h3>TABEL 01 // RINGKASAN EVALUASI KESELURUHAN (${data.n_queries} QUERY)</h3>
        <span>DATASET, QUERY, &amp; POOLED GROUND TRUTH IDENTIK</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">P@5</th><th class="num">R@5</th><th class="num">MRR@5</th><th class="num">MAP@5</th>
              <th class="num">P@10</th><th class="num">R@10</th><th class="num">MRR@10</th><th class="num">MAP@10</th>
            </tr>
          </thead>
          <tbody>${overallRows}</tbody>
        </table>
      </div>
    </div>

    <div class="table-card">
      <div class="table-card-head">
        <h3>TABEL 02 // KATEGORI QUERY (TOPIKAL VS SEMANTIK)</h3>
        <span>KONTRAS PRESISI LEKSIKAL VS KETEPATAN MRR@10</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Kategori Query</th><th>Model</th>
              <th class="num">P@5</th><th class="num">P@10</th><th class="num">R@10</th><th class="num">MRR@10</th><th class="num">MAP@10</th>
            </tr>
          </thead>
          <tbody>${catRows}</tbody>
        </table>
      </div>
    </div>

    <div class="table-card">
      <div class="table-card-head">
        <h3>TABEL 03 // MAP@10 PER QUERY (KLIK UNTUK BANDINGKAN)</h3>
        <span>TF-IDF · BM25 · SEMANTIC E5 · HYBRID RRF</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ID</th><th>Tipe</th><th>Query</th><th class="num">Rel</th>
              <th class="num">TF-IDF</th><th class="num">BM25</th><th class="num">Semantic</th><th class="num">Hybrid</th>
            </tr>
          </thead>
          <tbody>${pqRows}</tbody>
        </table>
      </div>
    </div>
  `;

  els.evalContent.querySelectorAll("[data-compare-q]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lastQuery = btn.dataset.compareQ;
      els.input.value = btn.dataset.compareQ;
      navigate("compare");
    });
  });
}

// ---------- View 04: Corpus Explorer ----------
function computeCorpusStats() {
  const yearCounts = {};
  const wordCounts = [];
  for (const d of engine.docs) {
    const y = String(d.d || "").slice(0, 4) || "N/A";
    yearCounts[y] = (yearCounts[y] || 0) + 1;
    wordCounts.push(String(d.c || "").trim().split(/\s+/).filter(Boolean).length);
  }
  wordCounts.sort((a, b) => a - b);
  const minW = wordCounts[0] || 0;
  const maxW = wordCounts[wordCounts.length - 1] || 0;
  const medW = wordCounts.length ? wordCounts[Math.floor(wordCounts.length / 2)] : 0;
  return { yearCounts, minW, maxW, medW };
}

function renderCorpusTable() {
  const tbody = document.getElementById("corpus-tbody");
  const pgInfo = document.getElementById("corpus-pg-info");
  const prevBtn = document.getElementById("corpus-prev");
  const nextBtn = document.getElementById("corpus-next");
  const metaBadge = document.getElementById("corpus-count-badge");
  if (!tbody) return;

  const q = state.corpusQuery.trim().toLowerCase();
  const filtered = engine.docs.filter((d) => {
    const y = String(d.d || "").slice(0, 4);
    if (state.corpusYear !== "all" && y !== state.corpusYear) return false;
    if (q && !d.t.toLowerCase().includes(q) && !d.id.toLowerCase().includes(q)) return false;
    return true;
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / state.corpusPageSize));
  state.corpusPage = Math.max(1, Math.min(state.corpusPage, totalPages));
  const start = (state.corpusPage - 1) * state.corpusPageSize;
  const slice = filtered.slice(start, start + state.corpusPageSize);

  metaBadge.textContent = `${filtered.length} DOKUMEN${state.corpusYear !== "all" ? ` · TAHUN ${state.corpusYear}` : ""}`;

  tbody.innerHTML = slice.length
    ? slice
        .map(
          (d) => `
          <tr>
            <td class="doc-code">${esc(d.id)}</td>
            <td class="num" style="text-align:left;white-space:nowrap">${esc(fmtDate(d.d))}</td>
            <td><span class="corpus-title-cell">${renderArticleBadge(d.t, "")}<span>${esc(d.t)}</span></span></td>
            <td class="num" style="white-space:nowrap">
              <button type="button" class="btn-link" data-open-doc="${esc(d.id)}">${ICONS.bookOpen}<span>Baca</span></button>
            </td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="4" style="padding:28px;text-align:center;color:var(--ink-muted)">Tidak ada artikel yang cocok dengan filter.</td></tr>`;

  bindDocButtons(tbody);
  pgInfo.textContent = `Halaman ${state.corpusPage} / ${totalPages} (${filtered.length} artikel)`;
  prevBtn.disabled = state.corpusPage <= 1;
  nextBtn.disabled = state.corpusPage >= totalPages;

  document.querySelectorAll(".year-bar-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.corpusYear === state.corpusYear);
  });
}

function renderCorpus() {
  state.corpusLoaded = true;
  const { yearCounts, minW, maxW, medW } = computeCorpusStats();
  const years = Object.keys(yearCounts).sort((a, b) => b.localeCompare(a));
  const maxCount = Math.max(...Object.values(yearCounts), 1);

  const barsHtml = years
    .map((y) => {
      const cnt = yearCounts[y];
      const ratio = cnt / maxCount;
      const isRecent = y === "2026" || y === "2025";
      return `
        <button type="button" class="year-bar-btn ${state.corpusYear === y ? "is-active" : ""}" data-corpus-year="${esc(y)}" title="Filter tahun ${esc(y)}">
          <span>${esc(y)}</span>
          <div class="yb-track"><div class="yb-fill ${isRecent ? "is-recent" : ""}" style="--scale:${ratio.toFixed(4)}"></div></div>
          <span class="yb-count">${cnt}</span>
        </button>`;
    })
    .join("");

  els.corpusContent.innerHTML = `
    <div class="table-card">
      <div class="table-card-head">
        <h3>DISTRIBUSI TAHUN (2020–2026)</h3>
        <span>KLIK UNTUK FILTER</span>
      </div>
      <div class="corpus-dist-list">${barsHtml}</div>
      <div class="corpus-stats-foot">
        <span>Median: <strong>${medW}</strong> kata</span>
        <span>Min <strong>${minW}</strong> · Maks <strong>${maxW.toLocaleString("id-ID")}</strong></span>
      </div>
    </div>

    <div class="table-card">
      <div class="table-card-head">
        <h3>EKSPLORASI ARSIP ANTARA NEWS</h3>
        <span id="corpus-count-badge">${engine.docs.length} DOKUMEN</span>
      </div>
      <div class="corpus-toolbar">
        <div class="corpus-search-wrap">
          ${ICONS.search}
          <input id="corpus-filter-input" type="text" placeholder="Filter judul atau ID artikel (mis. D454, jazz, royalti)…" value="${esc(state.corpusQuery)}" aria-label="Filter arsip" />
        </div>
        <button type="button" class="pg-btn" id="corpus-reset-year">Reset Tahun</button>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Tanggal</th>
              <th>Judul Artikel</th>
              <th class="num">Aksi</th>
            </tr>
          </thead>
          <tbody id="corpus-tbody"></tbody>
        </table>
      </div>
      <div class="corpus-pagination">
        <span id="corpus-pg-info"></span>
        <div class="pg-controls">
          <button type="button" class="pg-btn" id="corpus-prev">← Sebelumnya</button>
          <button type="button" class="pg-btn" id="corpus-next">Berikutnya →</button>
        </div>
      </div>
    </div>
  `;

  els.corpusContent.querySelectorAll(".year-bar-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const y = btn.dataset.corpusYear;
      state.corpusYear = state.corpusYear === y ? "all" : y;
      state.corpusPage = 1;
      renderCorpusTable();
    });
  });

  document.getElementById("corpus-reset-year").addEventListener("click", () => {
    state.corpusYear = "all";
    state.corpusQuery = "";
    state.corpusPage = 1;
    document.getElementById("corpus-filter-input").value = "";
    renderCorpusTable();
  });

  document.getElementById("corpus-filter-input").addEventListener("input", (e) => {
    state.corpusQuery = e.target.value;
    state.corpusPage = 1;
    renderCorpusTable();
  });

  document.getElementById("corpus-prev").addEventListener("click", () => {
    state.corpusPage = Math.max(1, state.corpusPage - 1);
    renderCorpusTable();
  });

  document.getElementById("corpus-next").addEventListener("click", () => {
    state.corpusPage += 1;
    renderCorpusTable();
  });

  renderCorpusTable();
}

// ---------- Drawer ----------
function bindDocButtons(root) {
  root.querySelectorAll("[data-open-doc]").forEach((btn) => {
    btn.addEventListener("click", () => openDocDrawer(btn.dataset.openDoc));
  });
}

function openDocDrawer(docId) {
  const doc = engine.docById.get(docId);
  els.drawerDocId.textContent = `DOC//${docId}`;
  els.drawerBackdrop.hidden = false;
  els.drawer.classList.add("is-open");
  els.drawer.setAttribute("aria-hidden", "false");
  if (!doc) {
    els.drawerTitle.textContent = "Dokumen tidak ditemukan";
    els.drawerMeta.textContent = "";
    els.drawerText.textContent = "";
    return;
  }
  els.drawerTitle.textContent = doc.t;
  els.drawerMeta.textContent = [fmtDate(doc.d), doc.a, "ANTARA NEWS"].filter(Boolean).join(" // ");
  els.drawerText.textContent = doc.c;
  els.drawerLink.href = doc.u;
}

function closeDrawer() {
  els.drawer.classList.remove("is-open");
  els.drawer.setAttribute("aria-hidden", "true");
  els.drawerBackdrop.hidden = true;
}

function executeActiveQuery(rawQuery) {
  const q = String(rawQuery ?? els.input.value).trim();
  if (!q) return;
  state.lastQuery = q;
  els.input.value = q;
  els.heroInput.value = q;
  syncClearBtn();

  if (state.route === "compare") {
    runCompare(q);
  } else {
    if (state.route !== "search") navigate("search", { skipRun: true });
    runSearch(q);
  }
}

// ---------- Event Bindings ----------
document.querySelectorAll("[data-route]").forEach((el) => {
  el.addEventListener("click", () => navigate(el.dataset.route));
});

document.querySelectorAll("[data-topic-query]").forEach((btn) => {
  btn.addEventListener("click", () => {
    syncModelButtons("hybrid");
    executeActiveQuery(btn.dataset.topicQuery);
  });
});

const eqToggleBtn = document.getElementById("eq-toggle-btn");
if (eqToggleBtn) {
  eqToggleBtn.addEventListener("click", () => {
    const pill = eqToggleBtn.closest(".hero-pill");
    if (!pill) return;
    const paused = pill.classList.toggle("is-paused");
    eqToggleBtn.setAttribute("aria-pressed", paused ? "true" : "false");
    eqToggleBtn.setAttribute("aria-label", paused ? "Putar animasi spektrum" : "Jeda animasi spektrum");
    eqToggleBtn.innerHTML = paused ? ICONS.play : ICONS.pause;
  });
}

document.querySelectorAll("[data-showcase]").forEach((card) => {
  card.addEventListener("click", () => {
    const key = card.dataset.showcase;
    if (key === "q11") {
      state.lastQuery = SHOWCASE_QUERIES.q11;
      els.input.value = SHOWCASE_QUERIES.q11;
      navigate("compare");
    } else if (key === "q07") {
      syncModelButtons("hybrid");
      state.lastQuery = SHOWCASE_QUERIES.q07;
      els.input.value = SHOWCASE_QUERIES.q07;
      navigate("search");
    } else if (key === "eval") {
      navigate("eval");
    }
  });
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    syncModelButtons(btn.dataset.model);
    if (state.lastQuery && state.route === "search") runSearch(state.lastQuery);
  });
});

els.topK.addEventListener("change", () => {
  state.topK = Number(els.topK.value);
  if (state.lastQuery && (state.route === "search" || state.route === "compare")) {
    executeActiveQuery(state.lastQuery);
  }
});

els.heroForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = els.heroInput.value.trim();
  if (!q) return;
  executeActiveQuery(q);
});

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  executeActiveQuery(els.input.value);
});

els.input.addEventListener("input", syncClearBtn);
els.clearBtn.addEventListener("click", () => {
  els.input.value = "";
  syncClearBtn();
  els.input.focus();
});

els.yearFilters.querySelectorAll(".year-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    state.yearFilter = pill.dataset.year;
    if (state.lastSearchData) {
      renderSearchResults();
    } else {
      updateYearFilterPills([]);
    }
  });
});

els.copyBtn.addEventListener("click", async () => {
  const data = state.lastSearchData;
  if (!data || !data.results.length) return;
  const filtered = state.yearFilter === "all"
    ? data.results
    : data.results.filter((r) => getYearBucket(r.publication_date) === state.yearFilter);
  const text = [
    `Query: ${data.query} | Model: ${MODEL_LABELS[data.model]} | Tahun: ${state.yearFilter}`,
    ...filtered.slice(0, 10).map((r) => `#${r.rank} [${r.doc_id}] (${r.score.toFixed(4)}) ${r.title} — ${r.url}`),
  ].join("\n");
  try {
    await navigator.clipboard.writeText(text);
    els.copyBtn.classList.add("is-copied");
    els.copyBtn.innerHTML = `${ICONS.check}<span>Tersalin!</span>`;
    setTimeout(() => {
      els.copyBtn.classList.remove("is-copied");
      els.copyBtn.innerHTML = `${ICONS.copy}<span>Salin Ringkasan</span>`;
    }, 1600);
  } catch {
    els.copyBtn.querySelector("span").textContent = "Gagal menyalin";
  }
});

els.drawerClose.addEventListener("click", closeDrawer);
els.drawerBackdrop.addEventListener("click", closeDrawer);

window.addEventListener("hashchange", () => {
  applyRoute(parseRouteFromHash(), { fromHash: true });
});

document.addEventListener("keydown", (e) => {
  const activeTag = document.activeElement?.tagName;
  if (e.key === "/" && activeTag !== "INPUT" && activeTag !== "TEXTAREA" && !els.drawer.classList.contains("is-open")) {
    e.preventDefault();
    const targetInput = state.route === "home" ? els.heroInput : els.input;
    targetInput.focus();
    targetInput.select();
  } else if (e.key === "Escape" && els.drawer.classList.contains("is-open")) {
    closeDrawer();
  }
});

async function bootstrap() {
  try {
    await engine.init((msg) => {
      els.corpusMeta.textContent = msg;
    });
    state.ready = true;
    els.corpusMeta.textContent = defaultMetaLine();

    const picks = [
      ...engine.presets.filter((s) => s.category === "topical").slice(0, 3),
      ...engine.presets.filter((s) => s.category === "semantic").slice(0, 4),
    ];

    const chipHtml = picks
      .map(
        (s) => `
        <button type="button" class="sample-chip" data-query="${esc(s.query)}" title="${esc(s.relevance_criteria)}">
          <span class="chip-kind ${esc(s.category)}">${s.category === "topical" ? "TOP" : "SEM"}</span>
          <span>${esc(s.query)}</span>
        </button>`
      )
      .join("");
    els.sampleChips.innerHTML = chipHtml;

    els.railPresets.innerHTML = picks
      .slice(0, 5)
      .map(
        (s) => `
        <button type="button" class="rail-preset-btn" data-query="${esc(s.query)}">
          <span class="chip-kind ${esc(s.category)}">${s.category === "topical" ? "TOP" : "SEM"}</span>
          <span>${esc(s.query)}</span>
        </button>`
      )
      .join("");

    document.querySelectorAll("[data-query]").forEach((btn) => {
      btn.addEventListener("click", () => executeActiveQuery(btn.dataset.query));
    });

    // Support legacy ?tab=&q=&model= query params as well as hash routes
    const urlParams = new URLSearchParams(window.location.search);
    const legacyTab = urlParams.get("tab");
    const q = urlParams.get("q");
    const model = urlParams.get("model");
    if (model && ["hybrid", "semantic", "bm25", "tfidf"].includes(model)) {
      syncModelButtons(model);
    }
    if (q) {
      state.lastQuery = q;
      els.input.value = q;
      els.heroInput.value = q;
      syncClearBtn();
    }

    const initialRoute = window.location.hash
      ? parseRouteFromHash()
      : legacyTab && ROUTES.includes(legacyTab)
      ? legacyTab
      : q
      ? "search"
      : "home";

    applyRoute(initialRoute, { fromHash: true, scrollTop: false });
  } catch (err) {
    els.corpusMeta.textContent = `ERROR // ${err?.message || "GAGAL MEMUAT DATA STATIS"}`;
  }
}

bootstrap();
