"""Stage 6 output: CSV export for Tier A/B results and feedback import."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from engine.db import save_feedback
from engine.normalize import clean_domain

EXPORT_COLUMNS = [
    "rank",
    "tier",
    "score",
    "company_name",
    "domain",
    "country",
    "employees",
    "industry",
    "matched_seeds",
    "overlapping_capabilities",
    "reason",
    "feedback",
]


def build_output_path(output_dir: Path, now: datetime | None = None) -> Path:
    """Create non-clobbering path data/output/lookalikes_<date>.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = now or datetime.now()
    date_str = dt.strftime("%Y-%m-%d")
    candidate_path = output_dir / f"lookalikes_{date_str}.csv"
    if not candidate_path.exists():
        return candidate_path
    timestamp_str = dt.strftime("%Y-%m-%d_%H%M%S")
    return output_dir / f"lookalikes_{timestamp_str}.csv"


def export_lookalikes_csv(
    candidates: list[dict[str, Any]],
    output_path: Path,
) -> tuple[Path, int]:
    """Write Tier A and Tier B lookalikes to CSV.

    Returns (written_path, exported_row_count).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    qualified = [c for c in candidates if c.get("tier") in ("Tier A", "Tier B")]

    rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(qualified, start=1):
        matched_seeds = cand.get("matched_seeds") or []
        if isinstance(matched_seeds, list):
            matched_str = ", ".join(str(s) for s in matched_seeds)
        else:
            matched_str = str(matched_seeds)

        overlaps = cand.get("overlapping_capabilities") or []
        if isinstance(overlaps, list):
            overlaps_str = ", ".join(str(o) for o in overlaps)
        else:
            overlaps_str = str(overlaps)

        rows.append(
            {
                "rank": idx,
                "tier": cand.get("tier", ""),
                "score": round(float(cand.get("final_score") or 0.0), 4),
                "company_name": cand.get("company_name") or cand.get("domain", ""),
                "domain": cand.get("domain", ""),
                "country": cand.get("country") or "",
                "employees": cand.get("employees") or "",
                "industry": cand.get("industry") or "",
                "matched_seeds": matched_str,
                "overlapping_capabilities": overlaps_str,
                "reason": cand.get("reason") or "",
                "feedback": "",
            }
        )

    df = pd.DataFrame(rows, columns=EXPORT_COLUMNS)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path, len(rows)


def import_feedback_csv(
    conn: sqlite3.Connection, csv_path: Path
) -> tuple[int, int]:
    """Load good/bad marks from an exported CSV into the SQLite feedback table.

    Returns (saved_count, skipped_count).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Feedback CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df.columns = [str(col).strip().lower() for col in df.columns]
    if "domain" not in df.columns or "feedback" not in df.columns:
        raise ValueError(
            "Feedback CSV must contain 'domain' and 'feedback' columns."
        )

    saved = 0
    skipped = 0
    for _, row in df.iterrows():
        raw_label = str(row.get("feedback", "")).strip().lower()
        if raw_label not in ("good", "bad"):
            skipped += 1
            continue

        cleaned_domain, _ = clean_domain(row.get("domain", ""))
        domain_val = cleaned_domain or str(row.get("domain", "")).strip().lower()
        if not domain_val:
            skipped += 1
            continue

        cand_row = conn.execute(
            "SELECT run_id FROM candidates WHERE domain = ? ORDER BY run_id DESC LIMIT 1",
            (domain_val,),
        ).fetchone()
        run_id = int(cand_row["run_id"]) if cand_row else 0

        save_feedback(
            conn,
            domain=domain_val,
            label=raw_label,
            run_id=run_id,
            source_file=str(csv_path),
        )
        saved += 1

    return saved, skipped


def append_exclusions_csv(exclude_path: Path, domains: list[str] | set[str]) -> int:
    """Append cleaned domains to exclude.csv without duplicates.

    Returns the count of newly added domains.
    """
    existing: set[str] = set()
    if exclude_path.exists():
        try:
            df = pd.read_csv(exclude_path, dtype=str, keep_default_na=False)
            df.columns = [str(col).strip().lower() for col in df.columns]
            if "domain" in df.columns:
                for raw in df["domain"]:
                    cleaned, _ = clean_domain(raw)
                    if cleaned:
                        existing.add(cleaned)
        except pd.errors.EmptyDataError:
            pass

    to_add: set[str] = set()
    for raw in domains:
        cleaned, _ = clean_domain(raw)
        if cleaned and cleaned not in existing:
            to_add.add(cleaned)

    if not to_add and exclude_path.exists():
        return 0

    merged = sorted(existing | to_add)
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"domain": merged}).to_csv(exclude_path, index=False, encoding="utf-8")
    return len(to_add)
