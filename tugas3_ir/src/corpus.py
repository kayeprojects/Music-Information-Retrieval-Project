"""Non-destructive dataset curation and embedding-text preparation for Tugas 3.

Reads the Tugas 1 ANTARA News Indonesian Music dataset, removes verified general
news roundups and audited off-topic articles without modifying original files,
writes an audit log (`excluded_docs.csv`), and strips repetitive ANTARA datelines
only for Transformer embedding inputs.
"""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ["doc_id", "title", "url", "content", "crawl_date"]
DATELINE_RE = re.compile(
    r"^[A-Za-zÀ-ÿ\s,.'-]{2,45}\s*\(ANTARA(?:\s+News)?\)\s*[-–—:]\s*",
    re.IGNORECASE,
)
ROUNDUP_TITLE_RE = re.compile(r"\bkemarin\b", re.IGNORECASE)

# Explicitly audited off-topic / non-music articles surfaced during QA inspection.
AUDITED_NON_MUSIC: dict[str, str] = {
    "D084": "Non-music gadget brand ambassador advertorial (UGREEN)",
    "D201": "Celebrity academic news unrelated to musical work (doctoral exam)",
    "D285": "Non-music consumer tech news (Apple smart home device)",
    "D430": "Non-music diplomacy news (Ambassador credentials to Oman)",
    "D498": "Non-music general social media feature update (TikTok comments)",
    "D648": "Non-music multi-topic roundup (caffeine sleep & Galaxy S26 FE)",
    "D696": "Non-music multi-topic roundup (coffee effects & holiday train)",
}


def strip_dateline(text: str) -> str:
    """Remove leading ANTARA city/agency dateline so early Transformer tokens carry signal."""
    cleaned = " ".join(str(text).split())
    return DATELINE_RE.sub("", cleaned, count=1).strip()


def build_embedding_text(title: str, content: str) -> str:
    clean_title = " ".join(str(title).split())
    clean_body = strip_dateline(content)
    return f"{clean_title}. {clean_body}"


def curate_dataset(
    raw_csv: str | Path,
    clean_csv: str | Path,
    excluded_csv: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_path = Path(raw_csv)
    df = pd.read_csv(raw_path, keep_default_na=False)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset lacks required columns: {sorted(missing)}")

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].fillna("").astype(str).map(lambda x: x.replace("\ufffd", " ").strip())

    # Structural validity & deduplication guard
    df = df[(df["doc_id"] != "") & (df["title"] != "") & (df["url"] != "") & (df["content"] != "")]
    df = df.drop_duplicates(subset="url", keep="first")
    df = df.drop_duplicates(subset="doc_id", keep="first")
    df = df.drop_duplicates(subset=["title", "content"], keep="first").reset_index(drop=True)

    excluded_rows: list[dict] = []
    keep_mask: list[bool] = []
    for row in df.to_dict(orient="records"):
        doc_id = row["doc_id"]
        title = row["title"]
        if ROUNDUP_TITLE_RE.search(title):
            keep_mask.append(False)
            excluded_rows.append({
                "doc_id": doc_id,
                "title": title,
                "url": row["url"],
                "reason_code": "general_news_roundup",
                "reason_detail": "Multi-topic ANTARA 'Kemarin' roundup mixing unrelated news",
            })
        elif doc_id in AUDITED_NON_MUSIC:
            keep_mask.append(False)
            excluded_rows.append({
                "doc_id": doc_id,
                "title": title,
                "url": row["url"],
                "reason_code": "audited_off_topic",
                "reason_detail": AUDITED_NON_MUSIC[doc_id],
            })
        else:
            keep_mask.append(True)

    clean_df = df[keep_mask].reset_index(drop=True)
    excluded_df = pd.DataFrame(
        excluded_rows,
        columns=["doc_id", "title", "url", "reason_code", "reason_detail"],
    )

    clean_path = Path(clean_csv)
    excl_path = Path(excluded_csv)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    excl_path.parent.mkdir(parents=True, exist_ok=True)

    clean_df.to_csv(clean_path, index=False, encoding="utf-8-sig")
    excluded_df.to_csv(excl_path, index=False, encoding="utf-8-sig")
    return clean_df, excluded_df


def load_documents(clean_csv: str | Path) -> list[dict]:
    df = pd.read_csv(clean_csv, keep_default_na=False)
    docs: list[dict] = []
    for row in df.to_dict(orient="records"):
        row["embedding_text"] = build_embedding_text(row["title"], row["content"])
        docs.append(row)
    return docs
