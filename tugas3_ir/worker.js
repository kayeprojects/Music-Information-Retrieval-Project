/**
 * Cloudflare Worker — Server-Side Query Embedding Proxy (intfloat/multilingual-e5-base)
 *
 * Eliminates the ~280 MB browser ONNX download by encoding custom user queries via
 * Hugging Face's warm `hf-inference` endpoint, while serving static dashboard assets
 * from `./deploy` and caching repeated queries at Cloudflare Edge for 24 hours.
 *
 * Required secret on Cloudflare Workers:
 *   HF_TOKEN — Free Hugging Face User Access Token with "Make calls to Inference Providers" permission.
 */

const HF_MODEL_ID = "intfloat/multilingual-e5-base";
const HF_EMBED_URL = `https://router.huggingface.co/hf-inference/models/${HF_MODEL_ID}/pipeline/feature-extraction`;
const EXPECTED_DIM = 768;
const CACHE_TTL_SECONDS = 86400; // 24 hours

function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

/**
 * Extract a single 768-dim embedding vector from Hugging Face feature-extraction output.
 * Handles [D], [[D]], [seq_len, D], and [[seq_len, D]] defensively via mean pooling.
 */
export function extractAndNormalizeVector(raw) {
  let vec = null;

  if (Array.isArray(raw) && raw.length > 0) {
    if (typeof raw[0] === "number") {
      vec = raw;
    } else if (Array.isArray(raw[0])) {
      if (raw.length === 1 && typeof raw[0][0] === "number") {
        vec = raw[0];
      } else if (typeof raw[0][0] === "number") {
        vec = meanPool(raw);
      } else if (Array.isArray(raw[0][0]) && typeof raw[0][0][0] === "number") {
        vec = meanPool(raw[0]);
      }
    }
  }

  if (!vec || vec.length !== EXPECTED_DIM) {
    throw new Error(`Unexpected embedding shape (length=${vec ? vec.length : "null"}, expected=${EXPECTED_DIM})`);
  }

  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) throw new Error("Non-finite value in embedding vector");
    normSq += v * v;
  }
  if (normSq === 0) throw new Error("Zero-norm embedding vector");
  const invNorm = 1.0 / Math.sqrt(normSq);

  const normalized = new Array(EXPECTED_DIM);
  for (let i = 0; i < EXPECTED_DIM; i++) {
    normalized[i] = Math.round(vec[i] * invNorm * 1e6) / 1e6;
  }
  return normalized;
}

function meanPool(tokenMatrix) {
  const seqLen = tokenMatrix.length;
  const dim = tokenMatrix[0].length;
  const out = new Array(dim).fill(0);
  for (let t = 0; t < seqLen; t++) {
    const row = tokenMatrix[t];
    for (let d = 0; d < dim; d++) out[d] += row[d];
  }
  for (let d = 0; d < dim; d++) out[d] /= seqLen;
  return out;
}

async function handleEmbed(request, env, ctx) {
  if (request.method === "OPTIONS") {
    return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
      },
    });
  }

  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed. Use POST." }, 405);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "Invalid JSON body." }, 400);
  }

  const rawQuery = typeof body?.query === "string" ? body.query.trim().replace(/\s+/g, " ") : "";
  if (!rawQuery) {
    return jsonResponse({ error: "Field 'query' is required." }, 400);
  }
  if (rawQuery.length > 300) {
    return jsonResponse({ error: "Query exceeds maximum length of 300 characters." }, 400);
  }

  // 1. Check Cloudflare Edge Cache first (0 HF quota used on repeated queries)
  const normalizedKey = rawQuery.toLowerCase();
  const cacheUrl = `https://embed-cache.internal/v1/e5-base?q=${encodeURIComponent(normalizedKey)}`;
  const cacheReq = new Request(cacheUrl, { method: "GET" });
  const cache = typeof caches !== "undefined" ? caches.default : null;

  if (cache) {
    const cached = await cache.match(cacheReq);
    if (cached) {
      const hitHeaders = new Headers(cached.headers);
      hitHeaders.set("X-Embed-Cache", "HIT");
      return new Response(cached.body, { status: cached.status, headers: hitHeaders });
    }
  }

  // 2. Verify HF_TOKEN secret
  if (!env?.HF_TOKEN) {
    return jsonResponse(
      { error: "HF_TOKEN secret is not configured on this Cloudflare Worker." },
      503
    );
  }

  // 3. Call Hugging Face Inference Providers (warm intfloat/multilingual-e5-base)
  let hfRes;
  try {
    hfRes = await fetch(HF_EMBED_URL, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.HF_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        inputs: `query: ${rawQuery}`,
        options: { wait_for_model: true },
      }),
    });
  } catch (err) {
    return jsonResponse({ error: `Upstream network error: ${err?.message || err}` }, 502);
  }

  if (!hfRes.ok) {
    const detail = (await hfRes.text().catch(() => "")).slice(0, 300);
    return jsonResponse(
      {
        error: `Hugging Face Inference API error (${hfRes.status})`,
        status: hfRes.status,
        detail,
      },
      hfRes.status === 429 || hfRes.status === 402 ? hfRes.status : 502
    );
  }

  let vector;
  try {
    const raw = await hfRes.json();
    vector = extractAndNormalizeVector(raw);
  } catch (err) {
    return jsonResponse({ error: `Failed to parse embedding vector: ${err?.message || err}` }, 502);
  }

  const payload = {
    vector,
    dim: EXPECTED_DIM,
    model: HF_MODEL_ID,
    source: "hf-api",
  };

  const response = new Response(JSON.stringify(payload), {
    status: 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": `public, max-age=${CACHE_TTL_SECONDS}`,
      "X-Embed-Cache": "MISS",
    },
  });

  if (cache && ctx?.waitUntil) {
    ctx.waitUntil(cache.put(cacheReq, response.clone()));
  }

  return response;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    if (url.pathname === "/api/health") {
      return jsonResponse({
        ok: true,
        model: HF_MODEL_ID,
        dim: EXPECTED_DIM,
        hf_configured: Boolean(env?.HF_TOKEN),
        runtime: "cloudflare-worker",
      });
    }

    if (url.pathname === "/api/embed") {
      return handleEmbed(request, env, ctx);
    }

    return env.ASSETS.fetch(request);
  },
};
