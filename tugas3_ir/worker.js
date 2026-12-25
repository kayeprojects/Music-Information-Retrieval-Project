/**
 * Cloudflare Worker — Zero-Download Server-Side Query Embedding via Cloudflare Workers AI
 *
 * Uses built-in `@cf/baai/bge-m3` (1024-dim multilingual embeddings, 10,000 free Neurons/day,
 * no credit card or external API tokens required), with 24-hour Cloudflare Edge caching.
 */

const AI_MODEL_ID = "@cf/baai/bge-m3";
const EXPECTED_DIM = 1024;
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

export function normalizeVector(vec) {
  if (!Array.isArray(vec) || vec.length !== EXPECTED_DIM) {
    throw new Error(`Unexpected embedding length: ${vec ? vec.length : "null"} (expected ${EXPECTED_DIM})`);
  }
  let normSq = 0;
  for (let i = 0; i < EXPECTED_DIM; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) throw new Error("Non-finite embedding value");
    normSq += v * v;
  }
  if (normSq === 0) throw new Error("Zero-norm embedding vector");
  const invNorm = 1.0 / Math.sqrt(normSq);
  const out = new Array(EXPECTED_DIM);
  for (let i = 0; i < EXPECTED_DIM; i++) {
    out[i] = Math.round(vec[i] * invNorm * 1e6) / 1e6;
  }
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

  if (!env?.AI) {
    return jsonResponse({ error: "Cloudflare Workers AI binding (env.AI) is not configured." }, 503);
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

  // 1. Check Cloudflare Edge Cache first (0 Neurons used on repeated queries)
  const normalizedKey = rawQuery.toLowerCase();
  const cacheUrl = `https://embed-cache.internal/v1/bge-m3?q=${encodeURIComponent(normalizedKey)}`;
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

  // 2. Run @cf/baai/bge-m3 directly on Cloudflare Workers AI
  let vector;
  try {
    const aiRes = await env.AI.run(AI_MODEL_ID, { text: [rawQuery] });
    const first = Array.isArray(aiRes?.data) ? aiRes.data[0] : null;
    vector = normalizeVector(first);
  } catch (err) {
    return jsonResponse({ error: `Workers AI inference error: ${err?.message || err}` }, 502);
  }

  const payload = {
    vector,
    dim: EXPECTED_DIM,
    model: AI_MODEL_ID,
    source: "workers-ai",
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
        model: AI_MODEL_ID,
        dim: EXPECTED_DIM,
        ai_configured: Boolean(env?.AI),
        runtime: "cloudflare-workers-ai",
      });
    }

    if (url.pathname === "/api/embed") {
      return handleEmbed(request, env, ctx);
    }

    return env.ASSETS.fetch(request);
  },
};
