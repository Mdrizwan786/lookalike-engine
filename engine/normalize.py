"""Stage 1: Clean and validate seed and exclusion domains."""

from __future__ import annotations

import ipaddress
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import tldextract

FREE_EMAIL_AND_ISP_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "googlemail.com",
        "yahoo.com",
        "yahoo.co.uk",
        "yahoo.co.in",
        "ymail.com",
        "rocketmail.com",
        "outlook.com",
        "hotmail.com",
        "live.com",
        "msn.com",
        "icloud.com",
        "me.com",
        "mac.com",
        "aol.com",
        "proton.me",
        "protonmail.com",
        "pm.me",
        "rediffmail.com",
        "zohomail.com",
        "yandex.com",
        "yandex.ru",
        "mail.com",
        "gmx.com",
        "gmx.net",
        "fastmail.com",
        "tutanota.com",
        "tuta.io",
        "comcast.net",
        "verizon.net",
        "att.net",
        "sbcglobal.net",
        "cox.net",
        "charter.net",
        "earthlink.net",
        "btinternet.com",
        "sky.com",
        "virginmedia.com",
        "web.de",
        "qq.com",
        "163.com",
        "126.com",
        "hey.com",
    }
)

# Avoid network calls on every import when parsing suffixes offline.
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


@dataclass(frozen=True)
class SeedCompany:
    """Cleaned seed company entry."""

    company_name: str
    domain: str


@dataclass(frozen=True)
class RejectedRow:
    """Seed or exclusion row rejected during cleaning."""

    raw_value: str
    reason: str


@dataclass
class SeedLoadResult:
    """Result of loading and cleaning seeds.csv."""

    kept: list[SeedCompany] = field(default_factory=list)
    rejected: list[RejectedRow] = field(default_factory=list)


def _is_ip_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def clean_domain(raw_value: object) -> tuple[str | None, str | None]:
    """Normalize a URL, email, or domain string to its root domain.

    Returns (clean_domain, rejection_reason). If valid, rejection_reason is None.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None, "missing domain"

    raw = str(raw_value).strip().lower()
    if not raw or raw in {"nan", "none", "null"}:
        return None, "missing domain"

    if "@" in raw and "://" not in raw:
        raw = raw.split("@", 1)[1].strip()

    if "://" not in raw:
        raw_for_parse = f"https://{raw}"
    else:
        raw_for_parse = raw

    parsed = urlparse(raw_for_parse)
    host = (parsed.hostname or "").strip().strip(".")
    if not host:
        return None, "invalid domain format"

    if _is_ip_address(host) or host == "localhost":
        return None, "ip or localhost not allowed"

    ext = _EXTRACTOR(host)
    if not ext.domain or not ext.suffix:
        return None, "invalid root domain"

    root = f"{ext.domain}.{ext.suffix}".lower()
    if root in FREE_EMAIL_AND_ISP_DOMAINS:
        return None, f"free-mail/ISP domain ({root})"

    return root, None


def load_seeds_csv(
    csv_path: Path, max_seeds: int = 20
) -> SeedLoadResult:
    """Read seeds.csv, clean domains, reject free-mail/invalid rows, and deduplicate."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Seeds file not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"Seeds CSV is empty: {csv_path}. Add 'company_name,domain' rows and save the file."
        ) from exc
    df.columns = [str(col).strip().lower() for col in df.columns]
    if "domain" not in df.columns:
        raise ValueError(
            f"Seeds CSV must contain a 'domain' column; found {list(df.columns)}"
        )

    result = SeedLoadResult()
    seen_domains: set[str] = set()

    for _, row in df.iterrows():
        raw_domain = row.get("domain", "")
        raw_name = str(row.get("company_name", "")).strip()

        cleaned, reason = clean_domain(raw_domain)
        if not cleaned:
            result.rejected.append(
                RejectedRow(raw_value=str(raw_domain), reason=reason or "invalid")
            )
            continue

        if cleaned in seen_domains:
            result.rejected.append(
                RejectedRow(raw_value=str(raw_domain), reason=f"duplicate ({cleaned})")
            )
            continue

        seen_domains.add(cleaned)
        name = raw_name if raw_name else cleaned
        result.kept.append(SeedCompany(company_name=name, domain=cleaned))

    if max_seeds and len(result.kept) > max_seeds:
        raise ValueError(
            f"Too many valid seeds ({len(result.kept)}). MVP supports at most {max_seeds} seeds per run."
        )

    return result


def load_exclude_csv(csv_path: Path | None) -> tuple[set[str], list[RejectedRow]]:
    """Read optional exclude.csv and return cleaned exclusion domains and rejected rows."""
    if csv_path is None or not csv_path.exists():
        return set(), []

    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return set(), []
    df.columns = [str(col).strip().lower() for col in df.columns]
    if "domain" not in df.columns:
        raise ValueError(
            f"Exclude CSV must contain a 'domain' column; found {list(df.columns)}"
        )

    excluded: set[str] = set()
    rejected: list[RejectedRow] = []
    for _, row in df.iterrows():
        raw_domain = row.get("domain", "")
        cleaned, reason = clean_domain(raw_domain)
        if not cleaned:
            if str(raw_domain).strip():
                rejected.append(
                    RejectedRow(raw_value=str(raw_domain), reason=reason or "invalid")
                )
            continue
        excluded.add(cleaned)

    return excluded, rejected


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_path = Path(sys.argv[1])
        res = load_seeds_csv(target_path, max_seeds=100)
    else:
        default_csv = Path(__file__).resolve().parent.parent / "data" / "input" / "seeds.csv"
        res = load_seeds_csv(default_csv, max_seeds=100)

    print(f"Kept ({len(res.kept)}):")
    for seed in res.kept:
        print(f"  + {seed.company_name}: {seed.domain}")
    print(f"Rejected ({len(res.rejected)}):")
    for item in res.rejected:
        print(f"  - {item.raw_value!r}: {item.reason}")
