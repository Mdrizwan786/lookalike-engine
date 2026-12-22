"""Stage 4: CompanyEnrich lookalike search, dry-run estimation, and candidate merging."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from engine.db import upsert_company
from engine.normalize import clean_domain
from engine.profile import AnchorGroup

BASE_URL = "https://api.companyenrich.com"
MAX_SEEDS_PER_REQUEST = 10
MAX_RESULTS_PER_REQUEST = 100
CREDITS_PER_LOOKALIKE_RESULT = 5
CREDITS_PER_SEMANTIC_RESULT = 2

EMPLOYEE_BUCKETS: tuple[tuple[int, int | None, str], ...] = (
    (1, 10, "1-10"),
    (11, 50, "11-50"),
    (51, 200, "51-200"),
    (201, 500, "201-500"),
    (501, 1000, "501-1K"),
    (1001, 5000, "1K-5K"),
    (5001, 10000, "5K-10K"),
    (10001, None, "over-10K"),
)


class CompanyEnrichError(RuntimeError):
    """Raised on fatal CompanyEnrich API errors such as bad keys or empty credits."""


class _RetryableHttpError(RuntimeError):
    """Transient HTTP error eligible for retry."""


@dataclass
class DryRunSummary:
    """Summary returned by --dry-run using free count and preview endpoints."""

    batches: int
    total_available: int
    estimated_results: int
    estimated_credits: int
    previews: list[dict[str, Any]] = field(default_factory=list)
    preview_note: str = ""
    search_mode: str = "lookalike"
    credits_per_result: int = CREDITS_PER_LOOKALIKE_RESULT


def chunk_domains(domains: list[str], chunk_size: int = MAX_SEEDS_PER_REQUEST) -> list[list[str]]:
    """Split a list of seed domains into batches of at most chunk_size."""
    return [domains[i : i + chunk_size] for i in range(0, len(domains), chunk_size)]


def map_employee_filters(
    min_employees: int | None, max_employees: int | None
) -> list[str]:
    """Translate numeric min/max employee bounds into CompanyEnrich enum range strings."""
    if min_employees is None and max_employees is None:
        return []
    low = 1 if min_employees is None else int(min_employees)
    high = float("inf") if max_employees is None else int(max_employees)

    buckets: list[str] = []
    for b_min, b_max, label in EMPLOYEE_BUCKETS:
        upper = float("inf") if b_max is None else b_max
        if upper >= low and b_min <= high:
            buckets.append(label)
    return buckets


def parse_employee_range(value: Any) -> tuple[str | None, int | None, int | None]:
    """Normalize CompanyEnrich employee field into (label, min_int, max_int)."""
    if value is None:
        return None, None, None
    if isinstance(value, int):
        return str(value), value, value
    text = str(value).strip()
    if not text:
        return None, None, None

    for b_min, b_max, label in EMPLOYEE_BUCKETS:
        if text.lower() == label.lower():
            return label, b_min, b_max

    cleaned = text.upper().replace(",", "").replace("+", "")
    if "-" in cleaned:
        parts = cleaned.split("-", 1)
        try:
            return text, _parse_k_number(parts[0]), _parse_k_number(parts[1])
        except ValueError:
            return text, None, None
    try:
        num = _parse_k_number(cleaned)
        return text, num, num
    except ValueError:
        return text, None, None


def _parse_k_number(token: str) -> int:
    t = token.strip().upper()
    if t.endswith("K"):
        return int(float(t[:-1]) * 1000)
    return int(float(t))


def build_search_payload(
    seed_domains: list[str],
    exclude_domains: set[str],
    *,
    page_size: int = 100,
    countries: list[str] | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    include_page_size: bool = True,
    search_mode: str = "lookalike",
    semantic_query: str | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Build JSON payload for CompanyEnrich v2 lookalike/semantic search, count, or preview."""
    mode = (search_mode or "lookalike").strip().lower()
    if mode == "semantic":
        query_text = (semantic_query or "").strip()[:500]
        if not query_text:
            raise ValueError(
                "semantic_query must be non-empty when search_mode='semantic'."
            )
        payload: dict[str, Any] = {"semantic": {"query": query_text}}
    else:
        lookalike_obj: dict[str, Any] = {
            "domains": seed_domains[:MAX_SEEDS_PER_REQUEST]
        }
        if min_score is not None and float(min_score) > 0.0:
            lookalike_obj["minScore"] = max(0.0, min(1.0, round(float(min_score), 4)))
        payload = {"lookalike": lookalike_obj}

    filter_obj: dict[str, Any] = {}
    not_in = sorted(exclude_domains | set(seed_domains))
    if not_in:
        filter_obj["domain"] = {"notIn": not_in}

    if countries:
        normalized_countries = [c.strip().upper() for c in countries if c.strip()]
        if len(normalized_countries) == 1:
            filter_obj["country"] = normalized_countries[0]
        elif normalized_countries:
            filter_obj["country"] = {"in": normalized_countries}

    emp_buckets = map_employee_filters(min_employees, max_employees)
    if emp_buckets:
        filter_obj["employees"] = emp_buckets

    if filter_obj:
        payload["filter"] = filter_obj

    if include_page_size:
        payload["pageSize"] = max(1, min(int(page_size), MAX_RESULTS_PER_REQUEST))

    return payload


def _clean_api_key(api_key: str) -> str:
    cleaned = api_key.strip().strip('"').strip("'").strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    return cleaned


@retry(
    retry=retry_if_exception_type((httpx.RequestError, _RetryableHttpError)),
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(4),
    reraise=True,
)
def _post_companyenrich(
    client: httpx.Client,
    api_key: str,
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    token = _clean_api_key(api_key)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    resp = client.post(f"{BASE_URL}{endpoint}", headers=headers, json=payload)

    if resp.status_code == 401:
        detail = resp.text.strip()[:200]
        raise CompanyEnrichError(
            f"401 Unauthorized from CompanyEnrich ({detail or 'invalid or inactive key'}). "
            "Check COMPANYENRICH_API_KEY in .env (paste the raw active key without quotes or 'Bearer ')."
        )
    if resp.status_code == 402:
        raise CompanyEnrichError(
            "402 Payment Required from CompanyEnrich. Out of credits or upgrade required."
        )
    if resp.status_code in (429, 500, 502, 503, 504):
        raise _RetryableHttpError(
            f"Transient HTTP {resp.status_code} from CompanyEnrich: {resp.text[:200]}"
        )
    if resp.status_code >= 400:
        raise CompanyEnrichError(
            f"CompanyEnrich API error HTTP {resp.status_code}: {resp.text[:300]}"
        )
    return resp.json()


def _extract_country_code(item: dict[str, Any]) -> str:
    loc = item.get("location")
    if isinstance(loc, dict):
        country = loc.get("country")
        if isinstance(country, dict):
            code = country.get("code") or country.get("name") or ""
            return str(code).strip().upper()
        if isinstance(country, str):
            return country.strip().upper()
    country_top = item.get("country")
    if isinstance(country_top, dict):
        return str(country_top.get("code") or country_top.get("name") or "").strip().upper()
    return str(country_top or "").strip().upper()


def _extract_industry(item: dict[str, Any]) -> str:
    industry = item.get("industry")
    if industry:
        return str(industry).strip()
    industries = item.get("industries") or item.get("categories")
    if isinstance(industries, list) and industries:
        return str(industries[0]).strip()
    return ""


def _extract_score(item: dict[str, Any], scores_map: dict[str, Any]) -> float:
    cid = str(item.get("id") or "")
    raw_score = scores_map.get(cid)
    if raw_score is None:
        raw_score = item.get("score", 0.0)
    try:
        val = float(raw_score)
    except (TypeError, ValueError):
        return 0.0
    if val > 1.0:
        val = min(val / 100.0, 1.0)
    return max(0.0, min(1.0, val))


def _credits_rate_for_mode(search_mode: str) -> tuple[str, int]:
    mode = (search_mode or "lookalike").strip().lower()
    if mode == "semantic":
        return "semantic", CREDITS_PER_SEMANTIC_RESULT
    return "lookalike", CREDITS_PER_LOOKALIKE_RESULT


def _build_batch_jobs(
    groups: list[AnchorGroup], mode: str
) -> list[tuple[AnchorGroup, list[str], str | None]]:
    jobs: list[tuple[AnchorGroup, list[str], str | None]] = []
    if mode == "semantic":
        for grp in groups:
            jobs.append((grp, list(grp.seed_domains), grp.anchor))
    else:
        for grp in groups:
            for batch in chunk_domains(grp.seed_domains, MAX_SEEDS_PER_REQUEST):
                jobs.append((grp, batch, None))
    return jobs


def dry_run_estimate(
    api_key: str,
    groups: list[AnchorGroup],
    exclude_domains: set[str],
    *,
    results_per_request: int = 100,
    countries: list[str] | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    requests_per_second: float = 5.0,
    search_mode: str = "lookalike",
    min_score: float | None = None,
    client: httpx.Client | None = None,
) -> DryRunSummary:
    """Use free count and preview endpoints to estimate search credits."""
    mode, rate = _credits_rate_for_mode(search_mode)
    all_seed_domains = {d for g in groups for d in g.seed_domains}
    combined_exclude = exclude_domains | all_seed_domains

    jobs = _build_batch_jobs(groups, mode)

    total_available = 0
    estimated_results = 0
    previews: list[dict[str, Any]] = []
    seen_preview_domains: set[str] = set()
    preview_allowed = True
    preview_note = ""
    delay = 1.0 / max(requests_per_second, 0.5)

    own_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(20.0))
    try:
        for idx, (_grp, batch, sem_query) in enumerate(jobs):
            if idx > 0:
                time.sleep(delay)

            count_payload = build_search_payload(
                batch,
                combined_exclude,
                countries=countries,
                min_employees=min_employees,
                max_employees=max_employees,
                include_page_size=False,
                search_mode=mode,
                semantic_query=sem_query,
                min_score=min_score,
            )
            count_resp = _post_companyenrich(
                active_client, api_key, "/v2/companies/search/count", count_payload
            )
            batch_count = int(
                count_resp.get("count")
                or count_resp.get("total")
                or count_resp.get("totalCount")
                or 0
            )
            total_available += batch_count
            estimated_results += min(batch_count, results_per_request)

            if preview_allowed:
                try:
                    preview_resp = _post_companyenrich(
                        active_client,
                        api_key,
                        "/v2/companies/search/preview",
                        count_payload,
                    )
                except CompanyEnrichError as exc:
                    if "HTTP 403" in str(exc):
                        preview_allowed = False
                        preview_note = (
                            "Preview endpoint is not included in your CompanyEnrich plan; "
                            "showing count & credit estimate only."
                        )
                        continue
                    raise

                for item in preview_resp.get("items") or []:
                    dom, _ = clean_domain(item.get("domain") or item.get("website"))
                    if (
                        dom
                        and dom not in combined_exclude
                        and dom not in seen_preview_domains
                    ):
                        seen_preview_domains.add(dom)
                        previews.append(
                            {
                                "name": item.get("name") or dom,
                                "domain": dom,
                                "country": _extract_country_code(item),
                                "employees": item.get("employees") or "",
                                "industry": _extract_industry(item),
                            }
                        )
    finally:
        if own_client:
            active_client.close()

    return DryRunSummary(
        batches=len(jobs),
        total_available=total_available,
        estimated_results=estimated_results,
        estimated_credits=estimated_results * rate,
        previews=previews[:25],
        preview_note=preview_note,
        search_mode=mode,
        credits_per_result=rate,
    )


def find_candidates(
    api_key: str,
    groups: list[AnchorGroup],
    exclude_domains: set[str],
    conn: sqlite3.Connection | None = None,
    *,
    results_per_request: int = 100,
    countries: list[str] | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    requests_per_second: float = 5.0,
    search_mode: str = "lookalike",
    min_score: float | None = None,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Query CompanyEnrich lookalike or semantic search across groups and merge candidates.

    Returns (merged_candidates, estimated_credits_spent).
    """
    mode, rate = _credits_rate_for_mode(search_mode)
    all_seed_domains = {d for g in groups for d in g.seed_domains}
    combined_exclude = exclude_domains | all_seed_domains

    batch_jobs = _build_batch_jobs(groups, mode)

    merged: dict[str, dict[str, Any]] = {}
    total_returned = 0
    delay = 1.0 / max(requests_per_second, 0.5)

    own_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(30.0))
    try:
        for idx, (grp, batch, sem_query) in enumerate(batch_jobs):
            if idx > 0:
                time.sleep(delay)

            payload = build_search_payload(
                batch,
                combined_exclude,
                page_size=results_per_request,
                countries=countries,
                min_employees=min_employees,
                max_employees=max_employees,
                include_page_size=True,
                search_mode=mode,
                semantic_query=sem_query,
                min_score=min_score,
            )
            data = _post_companyenrich(
                active_client, api_key, "/v2/companies/search", payload
            )
            items = data.get("items") or []
            scores_map = data.get("scores") or {}
            total_returned += len(items)

            for item in items:
                dom, _ = clean_domain(item.get("domain") or item.get("website"))
                if not dom or dom in combined_exclude:
                    continue

                emp_label, emp_min, emp_max = parse_employee_range(
                    item.get("employees") or item.get("reportedEmployees")
                )
                country = _extract_country_code(item)
                industry = _extract_industry(item)
                description = str(
                    item.get("description") or item.get("shortDescription") or ""
                ).strip()
                name = str(item.get("name") or dom).strip()
                score = _extract_score(item, scores_map)

                if conn is not None:
                    upsert_company(
                        conn,
                        {
                            "domain": dom,
                            "name": name,
                            "country": country,
                            "employees": emp_label,
                            "employees_min": emp_min,
                            "employees_max": emp_max,
                            "industry": industry,
                            "description": description,
                            "raw": item,
                        },
                    )

                if dom not in merged:
                    merged[dom] = {
                        "domain": dom,
                        "company_name": name,
                        "country": country,
                        "employees": emp_label or "",
                        "employees_min": emp_min,
                        "employees_max": emp_max,
                        "industry": industry,
                        "description": description,
                        "matched_seeds": list(batch),
                        "anchor_group": grp.group_name,
                        "anchor": grp.anchor,
                        "vote_count": 1,
                        "provider_score": score,
                    }
                else:
                    entry = merged[dom]
                    entry["vote_count"] += 1
                    entry["provider_score"] = max(entry["provider_score"], score)
                    for seed_dom in batch:
                        if seed_dom not in entry["matched_seeds"]:
                            entry["matched_seeds"].append(seed_dom)
                    if not entry["description"] and description:
                        entry["description"] = description
                    if not entry["industry"] and industry:
                        entry["industry"] = industry
                    if not entry["employees"] and emp_label:
                        entry["employees"] = emp_label
                        entry["employees_min"] = emp_min
                        entry["employees_max"] = emp_max
    finally:
        if own_client:
            active_client.close()

    candidates = list(merged.values())
    candidates.sort(
        key=lambda c: (c["vote_count"], c["provider_score"]),
        reverse=True,
    )
    return candidates, total_returned * rate
