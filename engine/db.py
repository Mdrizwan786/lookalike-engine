"""SQLite storage, caching, and configuration/environment loading."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cache.db"

PLACEHOLDER_PREFIXES = ("paste-your-", "your-", "<your")


class ConfigError(RuntimeError):
    """Raised when configuration or required API keys are missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from config.yaml and .env."""

    config: dict[str, Any]
    companyenrich_api_key: str
    anthropic_api_key: str
    db_path: Path
    project_root: Path


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return utc_now().isoformat()


def is_fresh(timestamp_iso: str | None, max_age_days: int) -> bool:
    """Return True if timestamp_iso exists and is younger than max_age_days."""
    if not timestamp_iso or max_age_days <= 0:
        return False
    try:
        ts = datetime.fromisoformat(timestamp_iso)
    except ValueError:
        return False
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return utc_now() - ts < timedelta(days=max_age_days)


def _is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    cleaned = value.strip().lower()
    return not cleaned or cleaned.startswith(PLACEHOLDER_PREFIXES)


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML settings from config.yaml with safe defaults."""
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid YAML structure in {config_path}; expected a mapping.")
    return data


def load_settings(
    config_path: Path = DEFAULT_CONFIG_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    require_keys: bool = True,
) -> Settings:
    """Load config.yaml and .env keys, validating API keys when required."""
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)
    else:
        load_dotenv(override=False)

    config = load_config(config_path)
    ce_key = os.getenv("COMPANYENRICH_API_KEY", "").strip()
    ant_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    if require_keys:
        missing: list[str] = []
        if _is_placeholder(ce_key):
            missing.append("COMPANYENRICH_API_KEY")
        if _is_placeholder(ant_key):
            missing.append("ANTHROPIC_API_KEY")
        if missing:
            raise ConfigError(
                "Missing or placeholder API key(s) in .env: "
                + ", ".join(missing)
                + f". Edit {env_path} and add your real API keys."
            )

    return Settings(
        config=config,
        companyenrich_api_key=ce_key,
        anthropic_api_key=ant_key,
        db_path=db_path,
        project_root=config_path.parent,
    )


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open SQLite connection with row factory and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create the five MVP tables if they do not exist and return the connection."""
    conn = get_connection(db_path)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS companies (
            domain TEXT PRIMARY KEY,
            name TEXT,
            country TEXT,
            employees TEXT,
            employees_min INTEGER,
            employees_max INTEGER,
            industry TEXT,
            description TEXT,
            raw_json TEXT,
            fetched_at TEXT
        );

        CREATE TABLE IF NOT EXISTS cards (
            domain TEXT PRIMARY KEY,
            website_text TEXT,
            text_fetched_at TEXT,
            card_json TEXT,
            card_model TEXT,
            card_created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            seeds_json TEXT NOT NULL,
            anchors_json TEXT,
            settings_json TEXT,
            credits_used INTEGER DEFAULT 0,
            estimated_cost_usd REAL DEFAULT 0.0,
            status TEXT DEFAULT 'started'
        );

        CREATE TABLE IF NOT EXISTS candidates (
            run_id INTEGER NOT NULL,
            domain TEXT NOT NULL,
            company_name TEXT,
            country TEXT,
            employees TEXT,
            industry TEXT,
            matched_seeds_json TEXT,
            vote_count INTEGER DEFAULT 1,
            provider_score REAL DEFAULT 0.0,
            keyword_score REAL DEFAULT 0.0,
            fit_score REAL DEFAULT 0.0,
            pre_score REAL DEFAULT 0.0,
            judge_passed INTEGER,
            judge_confidence REAL,
            overlapping_capabilities_json TEXT,
            reason TEXT,
            final_score REAL,
            tier TEXT,
            PRIMARY KEY (run_id, domain),
            FOREIGN KEY (run_id) REFERENCES runs(id)
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            domain TEXT NOT NULL,
            label TEXT NOT NULL CHECK(label IN ('good', 'bad')),
            source_file TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(run_id, domain)
        );
        """
    )
    conn.commit()
    return conn


def get_cached_company(
    conn: sqlite3.Connection, domain: str, max_age_days: int
) -> dict[str, Any] | None:
    """Return cached company record if present and fresh."""
    row = conn.execute(
        "SELECT * FROM companies WHERE domain = ?", (domain,)
    ).fetchone()
    if not row or not is_fresh(row["fetched_at"], max_age_days):
        return None
    record = dict(row)
    if record.get("raw_json"):
        try:
            record["raw"] = json.loads(record["raw_json"])
        except json.JSONDecodeError:
            record["raw"] = {}
    else:
        record["raw"] = {}
    return record


def upsert_company(conn: sqlite3.Connection, company: dict[str, Any]) -> None:
    """Insert or update a company record in the cache."""
    conn.execute(
        """
        INSERT INTO companies (
            domain, name, country, employees, employees_min, employees_max,
            industry, description, raw_json, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(domain) DO UPDATE SET
            name = excluded.name,
            country = excluded.country,
            employees = excluded.employees,
            employees_min = excluded.employees_min,
            employees_max = excluded.employees_max,
            industry = excluded.industry,
            description = excluded.description,
            raw_json = excluded.raw_json,
            fetched_at = excluded.fetched_at
        """,
        (
            company["domain"],
            company.get("name"),
            company.get("country"),
            company.get("employees"),
            company.get("employees_min"),
            company.get("employees_max"),
            company.get("industry"),
            company.get("description"),
            json.dumps(company.get("raw") or {}),
            company.get("fetched_at") or utc_now_iso(),
        ),
    )
    conn.commit()


def get_cached_text(
    conn: sqlite3.Connection, domain: str, max_age_days: int
) -> str | None:
    """Return cached website text if present and fresh."""
    row = conn.execute(
        "SELECT website_text, text_fetched_at FROM cards WHERE domain = ?",
        (domain,),
    ).fetchone()
    if not row or row["website_text"] is None:
        return None
    if not is_fresh(row["text_fetched_at"], max_age_days):
        return None
    return row["website_text"]


def upsert_website_text(
    conn: sqlite3.Connection, domain: str, website_text: str
) -> None:
    """Insert or update cached website text for a domain."""
    conn.execute(
        """
        INSERT INTO cards (domain, website_text, text_fetched_at)
        VALUES (?, ?, ?)
        ON CONFLICT(domain) DO UPDATE SET
            website_text = excluded.website_text,
            text_fetched_at = excluded.text_fetched_at
        """,
        (domain, website_text, utc_now_iso()),
    )
    conn.commit()


def get_cached_card(
    conn: sqlite3.Connection, domain: str, max_age_days: int
) -> dict[str, Any] | None:
    """Return cached Claude company card JSON if fresh."""
    row = conn.execute(
        "SELECT card_json, card_created_at FROM cards WHERE domain = ?",
        (domain,),
    ).fetchone()
    if not row or not row["card_json"]:
        return None
    if not is_fresh(row["card_created_at"], max_age_days):
        return None
    try:
        return json.loads(row["card_json"])
    except json.JSONDecodeError:
        return None


def upsert_card(
    conn: sqlite3.Connection,
    domain: str,
    card: dict[str, Any],
    model_name: str,
) -> None:
    """Insert or update a Claude company card for a domain."""
    conn.execute(
        """
        INSERT INTO cards (domain, card_json, card_model, card_created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(domain) DO UPDATE SET
            card_json = excluded.card_json,
            card_model = excluded.card_model,
            card_created_at = excluded.card_created_at
        """,
        (domain, json.dumps(card), model_name, utc_now_iso()),
    )
    conn.commit()


def create_run(
    conn: sqlite3.Connection,
    seeds: list[dict[str, Any]],
    settings_snapshot: dict[str, Any],
) -> int:
    """Insert a new run row and return its run_id."""
    cur = conn.execute(
        """
        INSERT INTO runs (created_at, seeds_json, settings_json, status)
        VALUES (?, ?, ?, 'started')
        """,
        (utc_now_iso(), json.dumps(seeds), json.dumps(settings_snapshot)),
    )
    conn.commit()
    return int(cur.lastrowid)


def update_run(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    anchors: list[dict[str, Any]] | None = None,
    credits_used: int | None = None,
    estimated_cost_usd: float | None = None,
    status: str | None = None,
) -> None:
    """Update run metadata fields."""
    fields: list[str] = []
    values: list[Any] = []
    if anchors is not None:
        fields.append("anchors_json = ?")
        values.append(json.dumps(anchors))
    if credits_used is not None:
        fields.append("credits_used = ?")
        values.append(credits_used)
    if estimated_cost_usd is not None:
        fields.append("estimated_cost_usd = ?")
        values.append(estimated_cost_usd)
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if not fields:
        return
    values.append(run_id)
    conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id = ?", values)
    conn.commit()


def upsert_candidate(
    conn: sqlite3.Connection, run_id: int, candidate: dict[str, Any]
) -> None:
    """Insert or update a candidate row for a specific run."""
    conn.execute(
        """
        INSERT INTO candidates (
            run_id, domain, company_name, country, employees, industry,
            matched_seeds_json, vote_count, provider_score, keyword_score,
            fit_score, pre_score, judge_passed, judge_confidence,
            overlapping_capabilities_json, reason, final_score, tier
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id, domain) DO UPDATE SET
            company_name = excluded.company_name,
            country = excluded.country,
            employees = excluded.employees,
            industry = excluded.industry,
            matched_seeds_json = excluded.matched_seeds_json,
            vote_count = excluded.vote_count,
            provider_score = excluded.provider_score,
            keyword_score = excluded.keyword_score,
            fit_score = excluded.fit_score,
            pre_score = excluded.pre_score,
            judge_passed = excluded.judge_passed,
            judge_confidence = excluded.judge_confidence,
            overlapping_capabilities_json = excluded.overlapping_capabilities_json,
            reason = excluded.reason,
            final_score = excluded.final_score,
            tier = excluded.tier
        """,
        (
            run_id,
            candidate["domain"],
            candidate.get("company_name"),
            candidate.get("country"),
            candidate.get("employees"),
            candidate.get("industry"),
            json.dumps(candidate.get("matched_seeds") or []),
            int(candidate.get("vote_count", 1)),
            float(candidate.get("provider_score", 0.0)),
            float(candidate.get("keyword_score", 0.0)),
            float(candidate.get("fit_score", 0.0)),
            float(candidate.get("pre_score", 0.0)),
            candidate.get("judge_passed"),
            candidate.get("judge_confidence"),
            json.dumps(candidate.get("overlapping_capabilities") or []),
            candidate.get("reason"),
            candidate.get("final_score"),
            candidate.get("tier"),
        ),
    )
    conn.commit()


def save_feedback(
    conn: sqlite3.Connection,
    domain: str,
    label: str,
    run_id: int | None = None,
    source_file: str | None = None,
) -> None:
    """Save good/bad feedback for a candidate domain."""
    normalized_label = label.strip().lower()
    if normalized_label not in ("good", "bad"):
        raise ValueError(f"Feedback label must be 'good' or 'bad', got {label!r}")
    effective_run_id = 0 if run_id is None else int(run_id)
    conn.execute(
        """
        INSERT INTO feedback (run_id, domain, label, source_file, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(run_id, domain) DO UPDATE SET
            label = excluded.label,
            source_file = excluded.source_file,
            created_at = excluded.created_at
        """,
        (effective_run_id, domain, normalized_label, source_file, utc_now_iso()),
    )
    conn.commit()


if __name__ == "__main__":
    conn = init_db()
    conn.close()
    settings = load_settings(require_keys=False)
    print("database ready")
    if _is_placeholder(settings.companyenrich_api_key) or _is_placeholder(
        settings.anthropic_api_key
    ):
        print(
            "Note: Update COMPANYENRICH_API_KEY and ANTHROPIC_API_KEY in .env before running live API calls."
        )
