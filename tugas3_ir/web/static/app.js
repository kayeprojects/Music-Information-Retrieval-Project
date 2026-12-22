(() => {
  const state = {
    tab: "search",
    model: "hybrid",
    topK: 10,
    lastQuery: "",
    evalLoaded: false,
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
      loadEvaluation();
    } else if (tab === "compare" && state.lastQuery) {
      runCompare(state.lastQuery);
    } else if (tab === "search" && state.lastQuery) {
      runSearch(state.lastQuery);
    }
  }

  async function initStats() {
    try {
      const res = await fetch("/api/stats");
      const data = await res.json();
      const e = data.engine;
      const dim = e.embedding_shape ? `${e.embedding_shape[1]}D` : "";
      els.corpusMeta.textContent = `CORPUS: ${e.n_documents.toLocaleString("id-ID")} DOCS · ${e.embedding_model.toUpperCase()} [${dim}] · ${e.device.toUpperCase()}`;

      const samples = data.sample_queries || [];
      const picks = [
        ...samples.filter((s) => s.category === "topical").slice(0, 3),
        ...samples.filter((s) => s.category === "semantic").slice(0, 4),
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
    } catch {
      els.corpusMeta.textContent = "ERROR // GAGAL MEMUAT METADATA KORPUS";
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
    if (model === "semantic") return Math.max(8, Math.min(100, Math.round(score * 100)));
    if (model === "tfidf") return Math.max(8, Math.min(100, Math.round(score * 100)));
    if (maxScore > 0) return Math.max(10, Math.min(100, Math.round((score / maxScore) * 100)));
    return 50;
  }

  async function runSearch(query) {
    state.lastQuery = query;
    els.submitBtn.disabled = true;
    els.submitBtn.textContent = "SCAN…";
    try {
      const params = new URLSearchParams({ q: query, model: state.model, top_k: String(state.topK) });
      const res = await fetch(`/api/search?${params}`);
      const data = await res.json();

      els.searchMeta.hidden = false;
      els.searchMetaText.innerHTML = `HIT ${pad2(data.total)} // QUERY “${esc(data.query)}” · ${MODEL_LABELS[data.model].toUpperCase()} · ${data.latency_ms} MS`;
      els.searchMetaHint.textContent =
        data.model === "hybrid"
          ? "FUSION: RRF(k=60) BM25 + E5-BASE"
          : data.model === "semantic"
          ? "METRIC: COSINE SIMILARITY (L2-NORM)"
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
            data.model === "hybrid"
              ? "RRF SCORE"
              : data.model === "semantic"
              ? "COSINE SIM"
              : data.model === "bm25"
              ? "BM25 SCORE"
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
    } finally {
      els.submitBtn.disabled = false;
      els.submitBtn.textContent = "CARI ↗";
    }
  }

  async function runCompare(query) {
    state.lastQuery = query;
    els.submitBtn.disabled = true;
    els.submitBtn.textContent = "DIFF…";
    try {
      const k = Math.min(state.topK, 10);
      const params = new URLSearchParams({ q: query, top_k: String(k) });
      const res = await fetch(`/api/compare?${params}`);
      const data = await res.json();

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
    } finally {
      els.submitBtn.disabled = false;
      els.submitBtn.textContent = "CARI ↗";
    }
  }

  async function loadEvaluation() {
    try {
      const res = await fetch("/api/eval");
      const data = await res.json();
      if (!data.available) {
        els.evalContent.innerHTML = `<div class="empty-state"><h2>Data evaluasi belum tersedia</h2><p>${esc(data.message)}</p></div>`;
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
    } catch {
      els.evalContent.innerHTML = `<div class="empty-state"><h2>Gagal memuat data evaluasi</h2></div>`;
    }
  }

  function bindDocButtons(root) {
    root.querySelectorAll("[data-open-doc]").forEach((btn) => {
      btn.addEventListener("click", () => openDocDrawer(btn.dataset.openDoc));
    });
  }

  async function openDocDrawer(docId) {
    els.drawerDocId.textContent = `DOC//${docId}`;
    els.drawerTitle.textContent = "Memuat artikel…";
    els.drawerMeta.textContent = "";
    els.drawerText.textContent = "";
    els.drawerBackdrop.hidden = false;
    els.drawer.classList.add("is-open");
    els.drawer.setAttribute("aria-hidden", "false");

    const res = await fetch(`/api/doc/${encodeURIComponent(docId)}`);
    if (!res.ok) {
      els.drawerTitle.textContent = "Dokumen tidak ditemukan";
      return;
    }
    const doc = await res.json();
    els.drawerTitle.textContent = doc.title;
    els.drawerMeta.textContent = [fmtDate(doc.publication_date), doc.author, "ANTARA NEWS"].filter(Boolean).join(" // ");
    els.drawerText.textContent = doc.content;
    els.drawerLink.href = doc.url;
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

  async function init() {
    await initStats();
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
  }

  init();
})();
