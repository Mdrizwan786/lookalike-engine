"""Stage 2 helper: polite, robots.txt-aware website crawler with SQLite caching."""

from __future__ import annotations

import sqlite3
import sys
import time
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura

from engine.db import (
    DEFAULT_DB_PATH,
    get_cached_text,
    init_db,
    load_settings,
    upsert_website_text,
)

DEFAULT_PATHS: tuple[str, ...] = (
    "/",
    "/about",
    "/product",
    "/solutions",
    "/customers",
    "/pricing",
)


@dataclass
class CrawlResult:
    """Result of crawling a company's website."""

    domain: str
    text: str
    from_cache: bool
    pages_fetched: int
    blocked_or_failed: bool
    note: str = ""


def _load_robots_parser(
    client: httpx.Client, base_url: str, user_agent: str
) -> RobotFileParser | None:
    robots_url = urljoin(base_url, "/robots.txt")
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        resp = client.get(
            robots_url,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
        )
        if resp.status_code == 200 and resp.text:
            rp.parse(resp.text.splitlines())
            return rp
        if resp.status_code in (401, 403):
            # Treat explicit forbidden on robots.txt conservatively as disallowed.
            rp.disallow_all = True
            return rp
    except httpx.HTTPError:
        return None
    return None


def _is_allowed(rp: RobotFileParser | None, user_agent: str, url: str) -> bool:
    if rp is None:
        return True
    if getattr(rp, "disallow_all", False):
        return False
    return rp.can_fetch(user_agent, url)


def extract_clean_text(html: str) -> str:
    """Extract clean readable text from HTML using trafilatura."""
    if not html or not html.strip():
        return ""
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_precision=False,
    )
    return (extracted or "").strip()


def crawl_company_site(
    domain: str,
    conn: sqlite3.Connection | None = None,
    *,
    cache_days: int = 90,
    timeout_seconds: float = 10.0,
    delay_seconds: float = 1.0,
    max_chars: int = 6000,
    max_extra_pages: int = 5,
    user_agent: str = "LookalikeEngine/1.0 (automated company research)",
    paths: Iterable[str] = DEFAULT_PATHS,
    force_refresh: bool = False,
) -> CrawlResult:
    """Fetch homepage + up to 5 key pages, respect robots.txt, extract and cache text."""
    if conn is not None and not force_refresh:
        cached = get_cached_text(conn, domain, cache_days)
        if cached is not None:
            return CrawlResult(
                domain=domain,
                text=cached,
                from_cache=True,
                pages_fetched=0,
                blocked_or_failed=(len(cached.strip()) == 0),
                note="loaded from cache",
            )

    path_list = list(paths)[: 1 + max_extra_pages]
    base_url = f"https://{domain}"
    chunks: list[str] = []
    seen_snippets: set[str] = set()
    pages_fetched = 0
    errors: list[str] = []

    with httpx.Client(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=True,
        headers={"User-Agent": user_agent},
    ) as client:
        rp = _load_robots_parser(client, base_url, user_agent)

        for idx, path in enumerate(path_list):
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            url = urljoin(base_url, path)
            if not _is_allowed(rp, user_agent, url):
                errors.append(f"robots.txt disallowed {path}")
                continue

            try:
                resp = client.get(url)
            except httpx.HTTPError as exc:
                errors.append(f"{path}: {exc.__class__.__name__}")
                continue

            if resp.status_code >= 400:
                errors.append(f"{path}: HTTP {resp.status_code}")
                continue

            content_type = resp.headers.get("content-type", "").lower()
            if content_type and "html" not in content_type and "text" not in content_type:
                continue

            text = extract_clean_text(resp.text)
            if not text:
                continue

            pages_fetched += 1
            snippet_key = text[:300]
            if snippet_key in seen_snippets:
                continue
            seen_snippets.add(snippet_key)
            chunks.append(f"[{path or '/'}]\n{text}")

            joined_len = sum(len(c) for c in chunks)
            if joined_len >= max_chars:
                break

    combined = "\n\n".join(chunks).strip()
    if len(combined) > max_chars:
        combined = combined[:max_chars].rsplit(" ", 1)[0].strip()

    blocked_or_failed = len(combined) == 0
    note = "; ".join(errors[:3]) if blocked_or_failed and errors else ""

    if conn is not None:
        upsert_website_text(conn, domain, combined)

    return CrawlResult(
        domain=domain,
        text=combined,
        from_cache=False,
        pages_fetched=pages_fetched,
        blocked_or_failed=blocked_or_failed,
        note=note,
    )


if __name__ == "__main__":
    target_domain = sys.argv[1] if len(sys.argv) > 1 else "gusto.com"
    settings = load_settings(require_keys=False)
    crawl_cfg = settings.config.get("crawl", {})
    cache_cfg = settings.config.get("cache_days", {})
    db_conn = init_db(DEFAULT_DB_PATH)
    try:
        res = crawl_company_site(
            target_domain,
            db_conn,
            cache_days=int(cache_cfg.get("website_text", 90)),
            timeout_seconds=float(crawl_cfg.get("timeout_seconds", 10)),
            delay_seconds=float(crawl_cfg.get("delay_seconds", 1.0)),
            max_chars=int(crawl_cfg.get("max_chars", 6000)),
            max_extra_pages=int(crawl_cfg.get("max_extra_pages", 5)),
            user_agent=str(
                crawl_cfg.get(
                    "user_agent",
                    "LookalikeEngine/1.0 (automated company research)",
                )
            ),
        )
    finally:
        db_conn.close()

    print(
        f"Domain: {res.domain} | cached={res.from_cache} | pages={res.pages_fetched} | chars={len(res.text)}"
    )
    if res.note:
        print(f"Note: {res.note}")
    print("-" * 60)
    print(res.text[:500])
