"""Build Tugas 3 curated dataset, classical index summary, and Transformer embeddings."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.corpus import curate_dataset
from src.engine import (
    DEFAULT_CLASSIC_SUMMARY,
    DEFAULT_CLEAN_CSV,
    DEFAULT_EMB_PATH,
    DEFAULT_META_PATH,
    ModernIREngine,
)
from src.semantic import DEFAULT_MODEL_NAME

ROOT = Path(__file__).resolve().parent
RAW_CSV_CANDIDATES = [
    ROOT.parent / "dataset_musik_indonesia_antaranews.csv",
    ROOT.parent / "tugas2_ir" / "data" / "dataset_crawling_ir.csv",
]
EXCLUDED_CSV = ROOT / "data" / "excluded_docs.csv"


def resolve_raw_csv(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Raw CSV not found: {p}")
        return p
    for candidate in RAW_CSV_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate Tugas 1 CSV. Pass --raw-csv explicitly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tugas 3 dataset and embeddings")
    parser.add_argument("--raw-csv", type=str, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Recompute embeddings even if cached")
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw_csv = resolve_raw_csv(args.raw_csv)
    clean_df, excluded_df = curate_dataset(raw_csv, DEFAULT_CLEAN_CSV, EXCLUDED_CSV)
    print(f"[1/3] Curated dataset: {len(clean_df)} kept, {len(excluded_df)} excluded (log: {EXCLUDED_CSV.name})")

    engine = ModernIREngine(
        clean_csv=DEFAULT_CLEAN_CSV,
        emb_path=DEFAULT_EMB_PATH,
        meta_path=DEFAULT_META_PATH,
        model_name=args.model,
    )
    engine.classic.save_index_summary(DEFAULT_CLASSIC_SUMMARY)
    print(f"[2/3] Classical index ready: {len(engine.classic.index):,} terms, avgdl={engine.classic.avgdl:.1f}")

    engine.ensure_embeddings(batch_size=args.batch_size, force=args.force)
    elapsed = time.perf_counter() - t0
    print(f"[3/3] Embeddings ready: shape={engine.semantic.embeddings.shape}, device={engine.semantic.device}, total={elapsed:.1f}s")


if __name__ == "__main__":
    main()
