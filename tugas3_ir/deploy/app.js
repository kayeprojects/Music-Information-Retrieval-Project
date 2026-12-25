/**
 * Tugas 3 — Static Browser IR Engine (BM25 + TF-IDF + Precomputed/Live ONNX E5-base + Hybrid RRF)
 * Zero backend required: deployable on Cloudflare Pages, Vercel, or GitHub Pages.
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
    this.dim = 768;
    this.meta = null;
    this.presets = [];
    this.presetVecMap = new Map();
    this.queryVecCache = new Map();
    this.serverApiDisabled = false;
    this.evalPayload = null;
    this.onnxExtractor = null;
    this.onnxLoading = null;
  }

  async init(onStatus) {
    onStatus("MEMUAT KORPUS & VEKTOR STATIS…");
    const [docsRes, classicRes, embRes, presetRes, metaRes, evalRes] = await Promise.all([
      fetch("./data/docs.json"),
      fetch("./data/classic_index.json"),
      fetch("./data/embeddings.f16.bin"),
      fetch("./data/preset_queries.json"),
      fetch("./data/meta.json"),
      fetch("./data/eval_payload.json"),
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
    this.dim = this.meta.embedding_dim || 768;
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

  async _encodeViaServerApi(query) {
    if (this.serverApiDisabled) return null;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const res = await fetch("./api/embed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
        signal: controller.signal,
      });
      if (!res.ok) {
        // Permanently skip server API during this session if pure static host (404/405) or unconfigured (503)
        if (res.status === 404 || res.status === 405 || res.status === 503) {
          this.serverApiDisabled = true;
        }
        return null;
      }
      const data = await res.json();
      if (!Array.isArray(data?.vector) || data.vector.length !== this.dim) {
        return null;
      }
      return new Float32Array(data.vector);
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  async encodeQueryVector(query, onProgress) {
    const key = normalizeQueryKey(query);
    if (this.presetVecMap.has(key)) {
      return { vec: this.presetVecMap.get(key), source: "preset" };
    }
    if (this.queryVecCache.has(key)) {
      return { vec: this.queryVecCache.get(key), source: "cache" };
    }

    // Tier 2: Fast server-side HF Inference API via Cloudflare Worker (0 MB browser download)
    const serverVec = await this._encodeViaServerApi(query);
    if (serverVec) {
      this.queryVecCache.set(key, serverVec);
      return { vec: serverVec, source: "hf-api" };
    }

    // Tier 3: Automatic browser ONNX fallback if server API is unavailable or quota-limited
    if (!this.onnxExtractor) {
      if (!this.onnxLoading) {
        this.onnxLoading = (async () => {
          try {
            const TF_DIST = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1/dist/";
            onProgress?.("SERVER API TIDAK TERSEDIA — FALLBACK BROWSER ONNX (1× CACHE)…", 5);
            const { pipeline, env } = await import(`${TF_DIST}transformers.min.js`);
            env.allowLocalModels = false;
            env.useBrowserCache = true;
            if (env.backends?.onnx?.wasm) {
              env.backends.onnx.wasm.wasmPaths = TF_DIST;
              env.backends.onnx.wasm.numThreads = 1;
            }
            const modelId = this.meta.onnx_model || "Xenova/multilingual-e5-base";
            this.onnxExtractor = await pipeline("feature-extraction", modelId, {
              dtype: "q8",
              device: "wasm",
              progress_callback: (p) => {
                if (p && typeof p.progress === "number") {
                  const pct = Math.round(p.progress);
                  onProgress?.(`LOADING E5-BASE ONNX [${pct}%] — ${p.file || ""}`, pct);
                }
              },
            });
            return this.onnxExtractor;
          } catch (err) {
            this.onnxLoading = null;
            throw err;
          }
        })();
      }
      await this.onnxLoading;
    }
    const clean = String(query).replace(/\s+/g, " ").trim();
    const out = await this.onnxExtractor(`query: ${clean}`, { pooling: "mean", normalize: true });
    const vec = new Float32Array(out.data);
    this.queryVecCache.set(key, vec);
    return { vec, source: "browser-onnx" };
  }

  searchByVector(qVec, topK = 10, queryText = "") {
    const N = this.docs.length;
    const D = this.dim;
    const embs = this.embeddings;
    // Normalize query vector defensively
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

  async search(query, model = "hybrid", topK = 10, onProgress) {
    const t0 = performance.now();
    let results = [];
    let encoderSource = "lexical";
    if (model === "tfidf") {
      results = this.searchTfidf(query, topK);
    } else if (model === "bm25") {
      results = this.searchBm25(query, topK);
    } else if (model === "semantic") {
      const { vec, source } = await this.encodeQueryVector(query, onProgress);
      encoderSource = source;
      results = this.searchByVector(vec, topK, query);
    } else {
      const poolK = Math.max(this.meta.rrf_params?.candidate_k || 50, topK * 3);
      const bm25Pool = this.searchBm25(query, poolK);
      const { vec, source } = await this.encodeQueryVector(query, onProgress);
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

  async compare(query, topK = 5, onProgress) {
    const poolK = Math.max(this.meta.rrf_params?.candidate_k || 50, topK * 3);
    const t0 = performance.now();
    const { vec } = await this.encodeQueryVector(query, onProgress);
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

// ---------- UI Controller (Editorial + Swiss/Y2K) ----------
const engine = new StaticIREngine();
const state = {
  tab: "search",
  model: "hybrid",
  topK: 10,
  lastQuery: "",
  evalLoaded: false,
  ready: false,
};

const els = {
  corpusMeta: document.getElementById("corpus-meta"),
  searchPanel: document.getElementById("search-panel"),
  modelGroup: document.getElementById("model-control-group"),
  form: document.getElementById("search-form"),
  input: document.getElementById("query-input"),
  submitBtn: document.getElementById("submit-btn"),
  topK: document.getElementById("topk-select"),
  sampleChips: document.getElementById("sample-chips"),
  searchMeta: document.getElementById("search-meta"),
  searchMetaText: document.getElementById("search-meta-text"),
  searchMetaHint: document.getElementById("search-meta-hint"),
  searchResults: document.getElementById("search-results"),
  compareSummary: document.getElementById("compare-summary"),
  compareGrid: document.getElementById("compare-grid"),
  evalContent: document.getElementById("eval-content"),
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

function defaultMetaLine() {
  const m = engine.meta;
  if (!m) return "MEMUAT METADATA KORPUS…";
  return `CORPUS: ${m.n_documents.toLocaleString("id-ID")} DOCS · ${m.embedding_model.toUpperCase()} [${m.embedding_dim}D] · ${m.runtime}`;
}

function switchTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-view").forEach((sec) => {
    const active = sec.id === `view-${tab}`;
    sec.classList.toggle("is-active", active);
    sec.hidden = !active;
  });
  els.searchPanel.hidden = tab === "eval";
  els.modelGroup.style.display = tab === "compare" ? "none" : "flex";

  if (tab === "eval" && !state.evalLoaded) {
    renderEvaluation();
  } else if (tab === "compare" && state.lastQuery && state.ready) {
    runCompare(state.lastQuery);
  } else if (tab === "search" && state.lastQuery && state.ready) {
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
      <div class="rrf-chip"><span>E5 SEMANTIC</span><strong>${s ? "#" + pad2(s.rank) + " · " + s.score.toFixed(3) : "—"}</strong></div>
    </div>`;
}

function meterPercent(score, model, maxScore) {
  if (model === "semantic" || model === "tfidf") {
    return Math.max(8, Math.min(100, Math.round(score * 100)));
  }
  if (maxScore > 0) return Math.max(10, Math.min(100, Math.round((score / maxScore) * 100)));
  return 50;
}

async function runSearch(query) {
  if (!state.ready) return;
  state.lastQuery = query;
  els.submitBtn.disabled = true;
  els.submitBtn.textContent = "SCAN…";
  try {
    const data = await engine.search(query, state.model, state.topK, (msg, pct) => {
      els.corpusMeta.textContent = msg;
      els.searchResults.innerHTML = `<div class="empty-state"><div class="empty-kicker">INITIALIZING BROWSER ONNX // 1× CACHE</div><h2>Memuat encoder <em>multilingual-e5-base</em> (quantized int8)…</h2><p>${esc(msg)}${typeof pct === "number" ? ` (${pct}%)` : ""}</p><div class="score-meter" style="max-width:420px;margin-top:14px;height:8px"><div class="score-meter-fill semantic" style="width:${Math.max(5, pct || 5)}%"></div></div></div>`;
    });
    els.corpusMeta.textContent = defaultMetaLine();

    els.searchMeta.hidden = false;
    els.searchMetaText.innerHTML = `HIT ${pad2(data.total)} // QUERY “${esc(data.query)}” · ${MODEL_LABELS[data.model].toUpperCase()} · ${data.latency_ms} MS`;
    const sourceBadge =
      data.encoder_source === "preset" ? "INSTANT"
      : data.encoder_source === "cache" ? "CACHED"
      : data.encoder_source === "hf-api" ? "HF API · 0 MB"
      : "BROWSER ONNX";
    els.searchMetaHint.textContent =
      data.model === "hybrid"
        ? `FUSION: RRF(k=60) BM25 + E5-BASE (${sourceBadge})`
        : data.model === "semantic"
        ? `METRIC: COSINE SIMILARITY (${sourceBadge})`
        : "METRIC: LEXICAL TOKEN WEIGHTING";

    if (!data.results.length) {
      els.searchResults.innerHTML = `<div class="empty-state"><div class="empty-kicker">0 HITS // NO MATCH</div><h2>Tidak ditemukan dokumen yang cocok.</h2><p>Coba istilah berbeda atau aktifkan mode <strong>SEMANTIC E5</strong> / <strong>HYBRID RRF</strong> untuk pencocokan berbasis kedekatan vektor.</p></div>`;
      return;
    }

    const maxScore = Math.max(...data.results.map((x) => x.score), 0.0001);
    els.searchResults.innerHTML = data.results
      .map((r) => {
        const pct = meterPercent(r.score, data.model, maxScore);
        const scoreLabel =
          data.model === "hybrid" ? "RRF SCORE"
          : data.model === "semantic" ? "COSINE SIM"
          : data.model === "bm25" ? "BM25 SCORE"
          : "TF-IDF COS";
        return `
          <article class="result-row">
            <div class="row-index">
              <span class="rank-num">${pad2(r.rank)}</span>
              <span class="doc-code">${esc(r.doc_id)}</span>
            </div>
            <div class="row-main">
              <div class="row-kicker">
                <span>ANTARA NEWS</span>
                ${r.publication_date ? `<span>/</span><span>${esc(fmtDate(r.publication_date))}</span>` : ""}
              </div>
              <h3 class="card-title"><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a></h3>
              <p class="card-snippet">${esc(r.snippet)}</p>
              <div class="row-footer">
                <span class="url-mono">${esc(r.url.replace("https://www.antaranews.com/", "antaranews.com/"))}</span>
                <button type="button" class="btn-link" data-open-doc="${esc(r.doc_id)}">BACA ARTIKEL →</button>
              </div>
            </div>
            <div class="row-telemetry">
              <div>
                <div class="score-block-label">${scoreLabel}</div>
                <div class="score-readout ${esc(data.model)}">${r.score.toFixed(4)}</div>
                <div class="score-meter"><div class="score-meter-fill ${esc(data.model)}" style="width:${pct}%"></div></div>
              </div>
              ${renderRrfStack(r)}
            </div>
          </article>`;
      })
      .join("");

    bindDocButtons(els.searchResults);
  } catch (err) {
    els.corpusMeta.textContent = defaultMetaLine();
    els.searchResults.innerHTML = `<div class="empty-state"><div class="empty-kicker">ENCODER ERROR</div><h2>Gagal menjalankan Semantic encoder di browser.</h2><p>${esc(err?.message || err)}. Coba mode <strong>BM25</strong> atau pilih salah satu <strong>Preset Query</strong>.</p></div>`;
  } finally {
    els.submitBtn.disabled = false;
    els.submitBtn.textContent = "CARI ↗";
  }
}

async function runCompare(query) {
  if (!state.ready) return;
  state.lastQuery = query;
  els.submitBtn.disabled = true;
  els.submitBtn.textContent = "DIFF…";
  try {
    const k = Math.min(state.topK, 10);
    const data = await engine.compare(query, k, (msg, pct) => {
      els.corpusMeta.textContent = msg;
      els.compareGrid.innerHTML = `<div class="empty-state full-span"><div class="empty-kicker">INITIALIZING BROWSER ONNX // 1× CACHE</div><h2>Memuat encoder <em>multilingual-e5-base</em> (quantized int8)…</h2><p>${esc(msg)}${typeof pct === "number" ? ` (${pct}%)` : ""}</p><div class="score-meter" style="max-width:420px;margin-top:14px;height:8px"><div class="score-meter-fill semantic" style="width:${Math.max(5, pct || 5)}%"></div></div></div>`;
    });
    els.corpusMeta.textContent = defaultMetaLine();

    const bm25Set = new Set(data.results.bm25.map((x) => x.doc_id));
    const semSet = new Set(data.results.semantic.map((x) => x.doc_id));

    els.compareSummary.hidden = false;
    els.compareSummary.innerHTML = `
      <div>QUERY // “${esc(data.query)}” (TOP-${pad2(data.top_k)})</div>
      <div class="compare-kpis">
        <span class="compare-kpi">OVERLAP BM25∩SEM: <strong>${data.overlap.bm25_semantic_count}/${data.top_k}</strong> (J=${data.overlap.bm25_semantic_jaccard})</span>
        <span class="compare-kpi">HYBRID DUAL-HIT: <strong>${data.overlap.hybrid_from_both_count}/${data.top_k}</strong></span>
        <span class="compare-kpi">LATENCY: <strong>BM25 ${data.latency_ms.bm25}ms · E5 ${data.latency_ms.semantic}ms</strong></span>
      </div>
    `;

    const cols = [
      { key: "bm25", title: "[A] BM25 KLASIK" },
      { key: "semantic", title: "[B] SEMANTIC E5-BASE" },
      { key: "hybrid", title: "[C] HYBRID RRF k=60" },
    ];

    els.compareGrid.innerHTML = cols
      .map((c) => {
        const list = data.results[c.key] || [];
        const itemsHtml = list.length
          ? list
              .map((r) => {
                const shared = bm25Set.has(r.doc_id) && semSet.has(r.doc_id);
                const semOnly = !bm25Set.has(r.doc_id) && semSet.has(r.doc_id);
                const cls = shared ? "is-shared" : semOnly ? "is-sem-only" : "";
                const tagHtml = shared
                  ? `<span class="tag-badge shared">SHARED</span>`
                  : semOnly
                  ? `<span class="tag-badge sem-only">SEM ONLY</span>`
                  : `<span class="tag-badge bm25-only">LEXICAL</span>`;
                return `
                  <div class="compare-item ${cls}">
                    <div class="compare-item-top">
                      <div class="row-kicker" style="margin:0">
                        <strong>#${pad2(r.rank)}</strong>
                        <span>${esc(r.doc_id)}</span>
                        ${tagHtml}
                      </div>
                      <span class="score-chip ${c.key}">${r.score.toFixed(4)}</span>
                    </div>
                    <h4 class="compare-item-title"><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a></h4>
                    ${c.key === "hybrid" ? renderRrfStack(r) : ""}
                    <p class="compare-item-snippet">${esc(r.snippet)}</p>
                    <button type="button" class="btn-link" data-open-doc="${esc(r.doc_id)}">LIHAT TEKS →</button>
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
    els.submitBtn.disabled = false;
    els.submitBtn.textContent = "CARI ↗";
  }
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

  const overallRows = data.overall
    .map(
      (r) => `
      <tr class="${r.model === bestMap.model ? "row-highlight" : ""}">
        <td><strong>${MODEL_LABELS[r.model] || r.model}</strong></td>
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
        <td><strong>${MODEL_LABELS[r.model] || r.model}</strong></td>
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
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">01 / MAP@10 TERTINGGI</div>
        <div class="kpi-value">${bestMap["map@10"].toFixed(3)}</div>
        <div class="kpi-sub">${MODEL_LABELS[bestMap.model]}</div>
      </div>
      <div class="kpi-card is-accent">
        <div class="kpi-label">02 / MRR@10 TERTINGGI</div>
        <div class="kpi-value">${Math.max(...data.overall.map((x) => x["mrr@10"])).toFixed(3)}</div>
        <div class="kpi-sub">Semantic E5-base (Rank #1)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">03 / GAIN RRF VS SEMANTIC</div>
        <div class="kpi-value">${rrfGain >= 0 ? "+" : ""}${rrfGain.toFixed(3)}</div>
        <div class="kpi-sub">Peningkatan MAP@10 fusi Hybrid</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">04 / POOLED GROUND TRUTH</div>
        <div class="kpi-value">${data.n_relevant_labels}</div>
        <div class="kpi-sub">Relevan / ${data.n_judged_pairs} kandidat (${data.n_queries} query)</div>
      </div>
    </div>

    <div class="table-card">
      <div class="table-card-head">
        <h3>TABEL 01 // RINGKASAN EVALUASI KESELURUHAN (${data.n_queries} QUERY)</h3>
        <span>DATASET, QUERY, & POOLED GROUND TRUTH IDENTIK</span>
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
      els.input.value = btn.dataset.compareQ;
      state.lastQuery = btn.dataset.compareQ;
      switchTab("compare");
    });
  });
}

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

function executeActiveQuery() {
  const q = els.input.value.trim();
  if (!q) return;
  if (state.tab === "compare") {
    runCompare(q);
  } else {
    if (state.tab !== "search") switchTab("search");
    runSearch(q);
  }
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});
document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.model = btn.dataset.model;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
    if (state.lastQuery && state.tab === "search") runSearch(state.lastQuery);
  });
});
els.topK.addEventListener("change", () => {
  state.topK = Number(els.topK.value);
  if (state.lastQuery) executeActiveQuery();
});
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  executeActiveQuery();
});
els.drawerClose.addEventListener("click", closeDrawer);
els.drawerBackdrop.addEventListener("click", closeDrawer);

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== els.input && !els.drawer.classList.contains("is-open")) {
    e.preventDefault();
    els.input.focus();
    els.input.select();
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
    els.sampleChips.innerHTML = picks
      .map(
        (s) => `
        <button type="button" class="sample-chip" data-query="${esc(s.query)}" title="${esc(s.relevance_criteria)}">
          <span class="chip-kind ${esc(s.category)}">${s.category === "topical" ? "TOP" : "SEM"}</span>
          <span>${esc(s.query)}</span>
        </button>`
      )
      .join("");
    els.sampleChips.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        els.input.value = chip.dataset.query;
        executeActiveQuery();
      });
    });

    const urlParams = new URLSearchParams(window.location.search);
    const tab = urlParams.get("tab");
    const q = urlParams.get("q");
    const model = urlParams.get("model");
    if (model && ["hybrid", "semantic", "bm25", "tfidf"].includes(model)) {
      state.model = model;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.model === model));
    }
    if (q) {
      els.input.value = q;
      state.lastQuery = q;
    }
    if (tab && ["search", "compare", "eval"].includes(tab)) {
      switchTab(tab);
    } else if (q) {
      runSearch(q);
    }
  } catch (err) {
    els.corpusMeta.textContent = `ERROR // ${err?.message || "GAGAL MEMUAT DATA STATIS"}`;
  }
}

bootstrap();
