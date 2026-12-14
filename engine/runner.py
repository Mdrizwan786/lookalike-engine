"""Shared parallel execution helpers for Stage 2 (seed profiling) and Stage 5 (candidate verification)."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import anthropic

from engine.crawl import CrawlResult, crawl_company_site
from engine.db import (
    get_cached_card,
    get_cached_text,
    upsert_card,
    upsert_website_text,
)
from engine.judge import judge_candidate
from engine.normalize import SeedCompany
from engine.profile import AnchorGroup, build_company_card

DEFAULT_USER_AGENT = "LookalikeEngine/1.0 (automated company research)"


def _crawl_args(crawl_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "timeout_seconds": float(crawl_cfg.get("timeout_seconds", 5.0)),
        "delay_seconds": float(crawl_cfg.get("delay_seconds", 0.4)),
        "max_chars": int(crawl_cfg.get("max_chars", 3500)),
        "max_extra_pages": int(crawl_cfg.get("max_extra_pages", 3)),
        "user_agent": str(crawl_cfg.get("user_agent", DEFAULT_USER_AGENT)),
    }


def _profile_one_seed(
    seed: SeedCompany,
    *,
    cached_text: str | None,
    cached_card: dict[str, Any] | None,
    claude_client: anthropic.Anthropic,
    card_model: str,
    crawl_params: dict[str, Any],
    crawl_fn: Callable[..., CrawlResult] = crawl_company_site,
) -> tuple[SeedCompany, CrawlResult | None, dict[str, Any], bool]:
    crawl_res: CrawlResult | None = None
    if cached_card is not None:
        return seed, None, cached_card, True

    if cached_text is None:
        crawl_res = crawl_fn(seed.domain, conn=None, **crawl_params)
        text = crawl_res.text
    else:
        text = cached_text

    card, _ = build_company_card(
        claude_client,
        card_model,
        seed.domain,
        seed.company_name,
        text,
        conn=None,
    )
    return seed, crawl_res, card, False


def profile_seeds_parallel(
    conn: sqlite3.Connection,
    claude_client: anthropic.Anthropic,
    card_model: str,
    seeds: list[SeedCompany],
    *,
    crawl_cfg: dict[str, Any],
    website_cache_days: int = 90,
    max_workers: int = 6,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_crawl_failed: Callable[[str, str], None] | None = None,
    crawl_fn: Callable[..., CrawlResult] = crawl_company_site,
) -> list[dict[str, Any]]:
    """Crawl and profile seed companies in parallel while keeping SQLite writes on the main thread."""
    crawl_params = _crawl_args(crawl_cfg)
    total = len(seeds)
    results_by_domain: dict[str, dict[str, Any]] = {}

    cached_texts: dict[str, str | None] = {
        s.domain: get_cached_text(conn, s.domain, website_cache_days) for s in seeds
    }
    cached_cards: dict[str, dict[str, Any] | None] = {
        s.domain: get_cached_card(conn, s.domain, website_cache_days) for s in seeds
    }

    def _finalize(
        seed: SeedCompany,
        crawl_res: CrawlResult | None,
        card: dict[str, Any],
        from_cache: bool,
        completed_count: int,
    ) -> None:
        if crawl_res is not None:
            upsert_website_text(conn, seed.domain, crawl_res.text)
            if crawl_res.blocked_or_failed and on_crawl_failed is not None:
                on_crawl_failed(seed.domain, crawl_res.note)
        elif cached_texts[seed.domain] == "" and on_crawl_failed is not None:
            on_crawl_failed(seed.domain, "loaded from cache")

        if not from_cache:
            upsert_card(conn, seed.domain, card, card_model)

        results_by_domain[seed.domain] = {
            "company_name": seed.company_name,
            "domain": seed.domain,
            "card": card,
        }
        if on_progress is not None:
            on_progress(completed_count, total, seed.domain)

    workers = max(1, min(int(max_workers), total or 1))
    if workers == 1 or total <= 1:
        for idx, seed in enumerate(seeds, start=1):
            s_out, c_res, card, from_cache = _profile_one_seed(
                seed,
                cached_text=cached_texts[seed.domain],
                cached_card=cached_cards[seed.domain],
                claude_client=claude_client,
                card_model=card_model,
                crawl_params=crawl_params,
                crawl_fn=crawl_fn,
            )
            _finalize(s_out, c_res, card, from_cache, idx)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _profile_one_seed,
                    seed,
                    cached_text=cached_texts[seed.domain],
                    cached_card=cached_cards[seed.domain],
                    claude_client=claude_client,
                    card_model=card_model,
                    crawl_params=crawl_params,
                    crawl_fn=crawl_fn,
                )
                for seed in seeds
            ]
            for fut in as_completed(futures):
                completed += 1
                s_out, c_res, card, from_cache = fut.result()
                _finalize(s_out, c_res, card, from_cache, completed)

    return [results_by_domain[s.domain] for s in seeds]


def _dominant_b2b_mode(seed_cards: list[dict[str, Any]]) -> str | None:
    """Return 'B2B' or 'B2C' only if all known seed cards share that model."""
    modes: set[str] = set()
    for item in seed_cards:
        card = item.get("card") or item
        val = str(card.get("b2b_or_b2c") or "").strip().upper()
        if val in ("B2B", "B2C"):
            modes.add(val)
        elif val == "BOTH":
            return None
    if len(modes) == 1:
        return next(iter(modes))
    return None


def _verify_one_candidate(
    cand: dict[str, Any],
    *,
    cached_text: str | None,
    cached_card: dict[str, Any] | None,
    claude_client: anthropic.Anthropic,
    card_model: str,
    judge_model: str,
    anchor: str,
    grp_seed_cards: list[dict[str, Any]],
    crawl_params: dict[str, Any],
    skip_crawl: bool,
    crawl_fn: Callable[..., CrawlResult] = crawl_company_site,
) -> tuple[dict[str, Any], CrawlResult | None, dict[str, Any], bool, dict[str, Any]]:
    dom = cand["domain"]
    crawl_res: CrawlResult | None = None

    if cached_card is not None:
        cand_card = cached_card
        card_from_cache = True
    else:
        if cached_text is not None:
            src_text = cached_text
        elif skip_crawl and cand.get("description"):
            src_text = ""
        else:
            crawl_res = crawl_fn(dom, conn=None, **crawl_params)
            src_text = crawl_res.text

        if not src_text and cand.get("description"):
            src_text = (
                f"CompanyEnrich summary: {cand['description']}\n"
                f"Industry: {cand.get('industry', '')}\n"
                f"Employees: {cand.get('employees', '')}\n"
                f"Country: {cand.get('country', '')}"
            )

        cand_card, _ = build_company_card(
            claude_client,
            card_model,
            dom,
            cand.get("company_name") or dom,
            src_text,
            conn=None,
        )
        card_from_cache = False

    expected_mode = _dominant_b2b_mode(grp_seed_cards)
    cand_mode = str(cand_card.get("b2b_or_b2c") or "").strip().upper()
    if expected_mode and cand_mode in ("B2B", "B2C") and cand_mode != expected_mode:
        verdict = {
            "same_core_business": "no",
            "same_buyer": "no",
            "passed": False,
            "overlapping_capabilities": [],
            "confidence": 0.1,
            "reason": (
                f"Skipped Sonnet judge: candidate is {cand_mode} while seed companies are {expected_mode}."
            ),
        }
        return cand, crawl_res, cand_card, card_from_cache, verdict

    verdict = judge_candidate(
        claude_client,
        judge_model,
        anchor=anchor,
        seed_cards=grp_seed_cards,
        candidate_name=cand.get("company_name") or dom,
        candidate_domain=dom,
        candidate_card=cand_card,
    )
    return cand, crawl_res, cand_card, card_from_cache, verdict


def verify_candidates_parallel(
    conn: sqlite3.Connection,
    claude_client: anthropic.Anthropic,
    card_model: str,
    judge_model: str,
    to_verify: list[dict[str, Any]],
    *,
    seed_profiles: list[dict[str, Any]],
    groups: list[AnchorGroup],
    crawl_cfg: dict[str, Any],
    website_cache_days: int = 90,
    max_workers: int = 6,
    skip_crawl: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
    crawl_fn: Callable[..., CrawlResult] = crawl_company_site,
) -> None:
    """Crawl, profile, and judge candidates in parallel with SQLite writes on the main thread."""
    if not to_verify:
        return

    crawl_params = _crawl_args(crawl_cfg)
    total = len(to_verify)
    seed_by_dom = {sp["domain"]: sp for sp in seed_profiles}
    anchor_by_grp = {g.group_name: g for g in groups}

    cached_texts: dict[str, str | None] = {
        c["domain"]: get_cached_text(conn, c["domain"], website_cache_days)
        for c in to_verify
    }
    cached_cards: dict[str, dict[str, Any] | None] = {
        c["domain"]: get_cached_card(conn, c["domain"], website_cache_days)
        for c in to_verify
    }

    def _grp_for(cand: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        grp = anchor_by_grp.get(cand.get("anchor_group", "")) or groups[0]
        grp_seeds = [
            seed_by_dom[sd] for sd in grp.seed_domains if sd in seed_by_dom
        ]
        return grp.anchor, (grp_seeds or seed_profiles)

    def _finalize(
        cand: dict[str, Any],
        crawl_res: CrawlResult | None,
        cand_card: dict[str, Any],
        card_from_cache: bool,
        verdict: dict[str, Any],
        completed_count: int,
    ) -> None:
        dom = cand["domain"]
        if crawl_res is not None:
            upsert_website_text(conn, dom, crawl_res.text)
        if not card_from_cache:
            upsert_card(conn, dom, cand_card, card_model)
        cand["judge_passed"] = 1 if verdict["passed"] else 0
        cand["judge_confidence"] = verdict["confidence"]
        cand["overlapping_capabilities"] = verdict["overlapping_capabilities"]
        cand["reason"] = verdict["reason"]
        cand["feedback"] = ""
        if on_progress is not None:
            on_progress(completed_count, total, dom)

    workers = max(1, min(int(max_workers), total))
    if workers == 1 or total <= 1:
        for idx, cand in enumerate(to_verify, start=1):
            anchor, grp_seeds = _grp_for(cand)
            c_out, c_res, c_card, from_cache, verdict = _verify_one_candidate(
                cand,
                cached_text=cached_texts[cand["domain"]],
                cached_card=cached_cards[cand["domain"]],
                claude_client=claude_client,
                card_model=card_model,
                judge_model=judge_model,
                anchor=anchor,
                grp_seed_cards=grp_seeds,
                crawl_params=crawl_params,
                skip_crawl=skip_crawl,
                crawl_fn=crawl_fn,
            )
            _finalize(c_out, c_res, c_card, from_cache, verdict, idx)
        return

    # Warm the Anthropic prompt cache on candidate #1 before parallel fan-out.
    completed = 0
    first_cand = to_verify[0]
    anchor0, grp_seeds0 = _grp_for(first_cand)
    c_out, c_res, c_card, from_cache, verdict = _verify_one_candidate(
        first_cand,
        cached_text=cached_texts[first_cand["domain"]],
        cached_card=cached_cards[first_cand["domain"]],
        claude_client=claude_client,
        card_model=card_model,
        judge_model=judge_model,
        anchor=anchor0,
        grp_seed_cards=grp_seeds0,
        crawl_params=crawl_params,
        skip_crawl=skip_crawl,
        crawl_fn=crawl_fn,
    )
    completed += 1
    _finalize(c_out, c_res, c_card, from_cache, verdict, completed)

    remaining = to_verify[1:]
    if not remaining:
        return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for cand in remaining:
            anchor, grp_seeds = _grp_for(cand)
            futures.append(
                pool.submit(
                    _verify_one_candidate,
                    cand,
                    cached_text=cached_texts[cand["domain"]],
                    cached_card=cached_cards[cand["domain"]],
                    claude_client=claude_client,
                    card_model=card_model,
                    judge_model=judge_model,
                    anchor=anchor,
                    grp_seed_cards=grp_seeds,
                    crawl_params=crawl_params,
                    skip_crawl=skip_crawl,
                    crawl_fn=crawl_fn,
                )
            )
        for fut in as_completed(futures):
            completed += 1
            c_out, c_res, c_card, from_cache, verdict = fut.result()
            _finalize(c_out, c_res, c_card, from_cache, verdict, completed)
