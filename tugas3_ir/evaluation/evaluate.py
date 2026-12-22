"""Evaluate TF-IDF, BM25, Semantic Search, and Hybrid RRF on shared queries & ground truth.

Computes Precision@K, Recall@K, MRR, and MAP at K=5 and K=10, broken down overall
and by query type (topical vs semantic), and exports CSVs + publication charts.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.engine import ModernIREngine

ROOT = Path(__file__).resolve().parents[1]
QUERIES_CSV = ROOT / "evaluation" / "queries.csv"
GT_CSV = ROOT / "evaluation" / "ground_truth.csv"
RESULTS_DIR = ROOT / "evaluation" / "results"
MODELS = ["tfidf", "bm25", "semantic", "hybrid"]
MODEL_LABELS = {
    "tfidf": "TF-IDF + Cosine",
    "bm25": "BM25",
    "semantic": "Semantic (E5-base)",
    "hybrid": "Hybrid (RRF)",
}


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    return sum(1 for d in top if d in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = retrieved[:k]
    return sum(1 for d in top if d in relevant) / len(relevant)


def reciprocal_rank_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    for idx, d in enumerate(retrieved[:k], 1):
        if d in relevant:
            return 1.0 / idx
    return 0.0


def average_precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for idx, d in enumerate(retrieved[:k], 1):
        if d in relevant:
            hits += 1
            prec_sum += hits / idx
    denom = min(len(relevant), k)
    return prec_sum / denom if denom > 0 else 0.0


def evaluate_all(engine: ModernIREngine | None = None) -> dict:
    engine = engine or ModernIREngine()
    if engine.semantic.embeddings is None:
        raise RuntimeError("Embeddings not loaded. Run run_pipeline.py first.")
    # Warm up query encoder once so per-query latency excludes cold model-load time.
    _ = engine.semantic.encode_query("musik Indonesia")

    queries_df = pd.read_csv(QUERIES_CSV, keep_default_na=False)
    gt_df = pd.read_csv(GT_CSV, keep_default_na=False)
    gt_df["label"] = gt_df["label"].astype(int)
    rel_map: dict[str, set[str]] = {
        qid: set(g[g["label"] == 1]["doc_id"])
        for qid, g in gt_df.groupby("query_id")
    }

    per_query_rows: list[dict] = []
    comparison_rows: list[dict] = []

    for q in queries_df.to_dict(orient="records"):
        qid = q["query_id"]
        qtext = q["query"]
        qcat = q["category"]
        relevant = rel_map.get(qid, set())

        model_ids: dict[str, list[str]] = {}
        model_top5_titles: dict[str, list[str]] = {}
        for m in MODELS:
            res, latency_ms = engine.search(qtext, model=m, top_k=10)
            ids = [r["doc_id"] for r in res]
            model_ids[m] = ids
            model_top5_titles[m] = [f"{r['doc_id']}:{r['title'][:55]}" for r in res[:5]]
            per_query_rows.append({
                "query_id": qid,
                "category": qcat,
                "query": qtext,
                "model": m,
                "relevant_total": len(relevant),
                "p@5": precision_at_k(ids, relevant, 5),
                "r@5": recall_at_k(ids, relevant, 5),
                "mrr@5": reciprocal_rank_at_k(ids, relevant, 5),
                "map@5": average_precision_at_k(ids, relevant, 5),
                "p@10": precision_at_k(ids, relevant, 10),
                "r@10": recall_at_k(ids, relevant, 10),
                "mrr@10": reciprocal_rank_at_k(ids, relevant, 10),
                "map@10": average_precision_at_k(ids, relevant, 10),
                "latency_ms": latency_ms,
            })

        bm25_10, sem_10, hyb_10 = set(model_ids["bm25"][:10]), set(model_ids["semantic"][:10]), set(model_ids["hybrid"][:10])
        comparison_rows.append({
            "query_id": qid,
            "category": qcat,
            "query": qtext,
            "relevant_total": len(relevant),
            "bm25_sem_overlap@10": len(bm25_10 & sem_10),
            "bm25_sem_jaccard@10": round(len(bm25_10 & sem_10) / max(len(bm25_10 | sem_10), 1), 4),
            "bm25_top5": "|".join(model_ids["bm25"][:5]),
            "semantic_top5": "|".join(model_ids["semantic"][:5]),
            "hybrid_top5": "|".join(model_ids["hybrid"][:5]),
            "bm25_hits@10": len(bm25_10 & relevant),
            "semantic_hits@10": len(sem_10 & relevant),
            "hybrid_hits@10": len(hyb_10 & relevant),
        })

    per_q_df = pd.DataFrame(per_query_rows)
    comp_df = pd.DataFrame(comparison_rows)

    metric_cols = ["p@5", "r@5", "mrr@5", "map@5", "p@10", "r@10", "mrr@10", "map@10", "latency_ms"]
    overall_df = (
        per_q_df.groupby("model")[metric_cols]
        .mean()
        .reindex(MODELS)
        .reset_index()
    )
    by_cat_df = (
        per_q_df.groupby(["category", "model"])[metric_cols]
        .mean()
        .reset_index()
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_q_df.to_csv(RESULTS_DIR / "metrics_per_query.csv", index=False, encoding="utf-8-sig")
    overall_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    by_cat_df.to_csv(RESULTS_DIR / "metrics_by_category.csv", index=False, encoding="utf-8-sig")
    comp_df.to_csv(RESULTS_DIR / "ranking_comparison.csv", index=False, encoding="utf-8-sig")

    payload = {
        "n_queries": int(len(queries_df)),
        "n_relevant_labels": int((gt_df["label"] == 1).sum()),
        "n_judged_pairs": int(len(gt_df)),
        "overall": overall_df.round(4).to_dict(orient="records"),
        "by_category": by_cat_df.round(4).to_dict(orient="records"),
        "per_query": per_q_df.round(4).to_dict(orient="records"),
        "comparison": comp_df.to_dict(orient="records"),
    }
    (RESULTS_DIR / "eval_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    generate_charts(overall_df, by_cat_df, per_q_df)
    return payload


def generate_charts(overall_df: pd.DataFrame, by_cat_df: pd.DataFrame, per_q_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#D6D3CD",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })
    palette = {
        "tfidf": "#9CA3AF",
        "bm25": "#52606D",
        "semantic": "#B45309",
        "hybrid": "#0F766E",
    }

    # Chart 1: Overall Metrics @10 (P@10, R@10, MRR@10, MAP@10)
    metrics = ["p@10", "r@10", "mrr@10", "map@10"]
    labels = ["Precision@10", "Recall@10", "MRR@10", "MAP@10"]
    x = np.arange(len(metrics))
    width = 0.19

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=180)
    for i, m in enumerate(MODELS):
        row = overall_df[overall_df["model"] == m].iloc[0]
        vals = [row[col] for col in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=MODEL_LABELS[m], color=palette[m], edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1F2937")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color="#141413")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Skor Metrik (0 – 1)", fontsize=9.5, color="#374151")
    ax.set_title("Perbandingan Performa Retrieval (Rata-Rata 12 Query @K=10)", fontsize=11, fontweight="bold", pad=12, color="#141413")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_overall_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Topical vs Semantic Query Breakdown (MAP@10)
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=180)
    cats = ["topical", "semantic"]
    cat_labels = ["Query Topikal / Leksikal (Q01–Q06)", "Query Semantik / Parafrase (Q07–Q12)"]
    xc = np.arange(len(cats))
    width = 0.18
    for i, m in enumerate(MODELS):
        vals = []
        for c in cats:
            sub = by_cat_df[(by_cat_df["category"] == c) & (by_cat_df["model"] == m)]
            vals.append(float(sub["map@10"].iloc[0]) if not sub.empty else 0.0)
        bars = ax.bar(xc + (i - 1.5) * width, vals, width, label=MODEL_LABELS[m], color=palette[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="#1F2937")

    ax.set_xticks(xc)
    ax.set_xticklabels(cat_labels, fontsize=9.5, fontweight="bold", color="#141413")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("MAP@10", fontsize=9.5, color="#374151")
    ax.set_title("MAP@10 Berdasarkan Jenis Query: Topikal vs Semantik", fontsize=11, fontweight="bold", pad=12, color="#141413")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_category_map10.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Per-query MAP@10 heatmap/grouped lines (BM25 vs Semantic vs Hybrid)
    fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=180)
    qids = list(per_q_df["query_id"].drop_duplicates())
    xq = np.arange(len(qids))
    for m, marker in [("bm25", "o"), ("semantic", "s"), ("hybrid", "^")]:
        sub = per_q_df[per_q_df["model"] == m].set_index("query_id").reindex(qids)
        ax.plot(xq, sub["map@10"], marker=marker, linewidth=2.0, markersize=6, label=MODEL_LABELS[m], color=palette[m])
    ax.axvline(5.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax.text(2.5, 1.02, "Query Topikal", ha="center", fontsize=8.5, color="#475569")
    ax.text(8.5, 1.02, "Query Semantik / Parafrase", ha="center", fontsize=8.5, color="#475569")
    ax.set_xticks(xq)
    ax.set_xticklabels(qids, fontsize=8.5)
    ax.set_ylim(-0.02, 1.09)
    ax.set_ylabel("MAP@10", fontsize=9.5)
    ax.set_title("Profil MAP@10 per Query: BM25 vs Semantic vs Hybrid RRF", fontsize=11, fontweight="bold", pad=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_per_query_map10.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    payload = evaluate_all()
    print("=== OVERALL EVALUATION SUMMARY ===")
    df = pd.DataFrame(payload["overall"])
    print(df.to_string(index=False))
    print("\n=== BY CATEGORY (MAP@10 & P@10) ===")
    cat = pd.DataFrame(payload["by_category"])
    print(cat[["category", "model", "p@5", "p@10", "mrr@10", "map@10"]].to_string(index=False))


if __name__ == "__main__":
    main()
