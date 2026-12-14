"""Stage 2 & 3: Company card extraction and ICP anchor synthesis via Claude."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import anthropic
from rich.console import Console
from rich.panel import Panel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from engine.db import get_cached_card, upsert_card

CARD_REQUIRED_KEYS = (
    "core_business",
    "buyer",
    "business_model",
    "capabilities",
    "industries_served",
    "b2b_or_b2c",
)

CARD_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "core_business": {"type": "string"},
        "buyer": {"type": "string"},
        "business_model": {"type": "string"},
        "capabilities": {"type": "array", "items": {"type": "string"}},
        "industries_served": {"type": "array", "items": {"type": "string"}},
        "b2b_or_b2c": {
            "type": "string",
            "enum": ["B2B", "B2C", "Both", "Unknown"],
        },
    },
    "required": list(CARD_REQUIRED_KEYS),
    "additionalProperties": False,
}

ANCHOR_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "group_name": {"type": "string"},
                    "anchor": {"type": "string"},
                    "seed_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["group_name", "anchor", "seed_domains"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["groups"],
    "additionalProperties": False,
}


class AnchorRejectedError(RuntimeError):
    """Raised when the user stops the run at the anchor approval step."""


@dataclass
class AnchorGroup:
    """An ICP anchor covering one coherent group of seed domains."""

    group_name: str
    anchor: str
    seed_domains: list[str]


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping markdown code fences if present."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from model response.")
    return data


def _normalize_card(raw: dict[str, Any]) -> dict[str, Any]:
    capabilities = raw.get("capabilities") or []
    if isinstance(capabilities, str):
        capabilities = [c.strip() for c in capabilities.split(",") if c.strip()]
    industries = raw.get("industries_served") or []
    if isinstance(industries, str):
        industries = [i.strip() for i in industries.split(",") if i.strip()]

    return {
        "core_business": str(raw.get("core_business", "")).strip(),
        "buyer": str(raw.get("buyer", "")).strip(),
        "business_model": str(raw.get("business_model", "")).strip(),
        "capabilities": [str(c).strip() for c in capabilities if str(c).strip()],
        "industries_served": [str(i).strip() for i in industries if str(i).strip()],
        "b2b_or_b2c": str(raw.get("b2b_or_b2c", "Unknown")).strip(),
    }


def _retryable_anthropic_error(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            anthropic.RateLimitError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
        ),
    )


class _ClaudeJSONError(ValueError):
    """Raised when Claude returns malformed or truncated JSON."""


@retry(
    retry=retry_if_exception_type(
        (
            anthropic.RateLimitError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
            _ClaudeJSONError,
        )
    ),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _call_claude_json(
    client: anthropic.Anthropic,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 4096,
    json_schema: dict[str, Any] | None = None,
    effort: str | None = None,
    system_blocks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_blocks if system_blocks is not None else system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    output_cfg: dict[str, Any] = {}
    if json_schema is not None:
        output_cfg["format"] = {"type": "json_schema", "schema": json_schema}
    if effort is not None:
        output_cfg["effort"] = effort
    if output_cfg:
        kwargs["output_config"] = output_cfg

    try:
        response = client.messages.create(**kwargs)
    except anthropic.BadRequestError:
        retried = False
        if "output_config" in kwargs:
            kwargs.pop("output_config")
            retried = True
        if isinstance(kwargs.get("system"), list):
            kwargs["system"] = system_prompt
            retried = True
        if not retried:
            raise
        response = client.messages.create(**kwargs)

    text_parts = [
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ]
    raw_text = "\n".join(text_parts)
    try:
        return _extract_json_object(raw_text)
    except json.JSONDecodeError as exc:
        stop_reason = getattr(response, "stop_reason", "unknown")
        raise _ClaudeJSONError(
            f"Invalid JSON from Claude (stop_reason={stop_reason}): {exc}. Preview: {raw_text[:200]!r}"
        ) from exc


def build_company_card(
    client: anthropic.Anthropic,
    model: str,
    domain: str,
    company_name: str,
    source_text: str,
    conn: sqlite3.Connection | None = None,
    *,
    cache_days: int = 90,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Generate or load a cached company card from website text or fallback description.

    Returns (card_dict, from_cache).
    """
    if conn is not None and not force_refresh:
        cached = get_cached_card(conn, domain, cache_days)
        if cached is not None:
            return _normalize_card(cached), True

    text_for_prompt = (source_text or "").strip()
    if not text_for_prompt:
        text_for_prompt = f"Company name: {company_name}. Domain: {domain}. No website text available."

    system_prompt = (
        "You are an analyst summarizing B2B/B2C companies into a compact, factual JSON card. "
        "Reply ONLY with valid JSON and no extra prose."
    )
    user_prompt = f"""Analyze the following company information and produce a JSON object with these exact keys:
- "core_business": concise 1-sentence description of what the company sells
- "buyer": who buys or uses it (role/department and typical company size if mentioned)
- "business_model": e.g. "B2B SaaS subscription", "Usage-based API", "Marketplace", "Services"
- "capabilities": list of 3 to 7 main product/service capabilities
- "industries_served": list of 1 to 5 industries served (or ["Cross-industry"])
- "b2b_or_b2c": one of "B2B", "B2C", "Both", or "Unknown"

Company: {company_name} ({domain})
Source text:
{text_for_prompt}
"""

    raw_card = _call_claude_json(
        client,
        model,
        system_prompt,
        user_prompt,
        max_tokens=4096,
        json_schema=CARD_JSON_SCHEMA,
        effort="low",
    )
    card = _normalize_card(raw_card)

    if conn is not None:
        upsert_card(conn, domain, card, model)

    return card, False


def generate_icp_anchors(
    client: anthropic.Anthropic,
    model: str,
    seed_profiles: list[dict[str, Any]],
) -> list[AnchorGroup]:
    """Synthesize seed cards into one ICP anchor, or split into 2-3 groups if clearly distinct."""
    if not seed_profiles:
        raise ValueError("Cannot generate ICP anchor with zero seed profiles.")

    compact_seeds = [
        {
            "company_name": item["company_name"],
            "domain": item["domain"],
            "card": item["card"],
        }
        for item in seed_profiles
    ]

    system_prompt = (
        "You are a B2B market strategist writing precise Ideal Customer Profile (ICP) anchors. "
        "Reply ONLY with valid JSON."
    )
    user_prompt = f"""Read these seed company cards and write a clear 1-sentence ICP anchor describing their shared business, buyer, and typical company size.
Only split the seeds into 2 or 3 groups if they clearly operate in fundamentally different businesses or sell to different buyers. Otherwise keep all seeds in 1 group.
Every input seed domain must appear in exactly one group.

Return JSON in this exact structure:
{{
  "groups": [
    {{
      "group_name": "Short label for the group",
      "anchor": "One clear sentence naming the product category, target buyer, and company size/segment",
      "seed_domains": ["domain1.com", "domain2.com"]
    }}
  ]
}}

Seed profiles:
{json.dumps(compact_seeds, separators=(",", ":"))}
"""

    data = _call_claude_json(
        client,
        model,
        system_prompt,
        user_prompt,
        max_tokens=4096,
        json_schema=ANCHOR_JSON_SCHEMA,
        effort="medium",
    )
    raw_groups = data.get("groups") or []
    all_domains = [item["domain"] for item in seed_profiles]

    groups: list[AnchorGroup] = []
    assigned: set[str] = set()
    for idx, grp in enumerate(raw_groups, start=1):
        anchor_text = str(grp.get("anchor", "")).strip()
        domains = [
            str(d).strip().lower()
            for d in (grp.get("seed_domains") or [])
            if str(d).strip().lower() in all_domains
        ]
        # Avoid duplicates across groups
        unique_domains: list[str] = []
        for d in domains:
            if d not in assigned:
                assigned.add(d)
                unique_domains.append(d)
        if anchor_text and unique_domains:
            groups.append(
                AnchorGroup(
                    group_name=str(grp.get("group_name") or f"Group {idx}").strip(),
                    anchor=anchor_text,
                    seed_domains=unique_domains,
                )
            )

    missing = [d for d in all_domains if d not in assigned]
    if not groups:
        return [
            AnchorGroup(
                group_name="Primary ICP",
                anchor="Companies matching the shared business model and buyer profile of the seed list.",
                seed_domains=all_domains,
            )
        ]
    if missing:
        groups[0].seed_domains.extend(missing)

    return groups


def prompt_anchor_approval(
    groups: list[AnchorGroup],
    console: Console | None = None,
    auto_approve: bool = False,
) -> list[AnchorGroup]:
    """Show generated ICP anchor(s) in terminal and let the user approve, edit, or stop."""
    con = console or Console()
    for idx, grp in enumerate(groups, start=1):
        con.print(
            Panel(
                f"[bold]Seeds:[/bold] {', '.join(grp.seed_domains)}\n"
                f"[bold]Anchor:[/bold] {grp.anchor}",
                title=f"ICP Anchor {idx}/{len(groups)}: {grp.group_name}",
                border_style="cyan",
            )
        )

    if auto_approve:
        con.print("[green]Auto-approving anchor(s) (--yes).[/green]")
        return groups

    while True:
        choice = input("Approve anchor(s)? [a]pprove / [e]dit / [s]top (default: a): ").strip().lower()
        if choice in ("", "a", "approve", "y", "yes"):
            return groups
        if choice in ("s", "stop", "q", "quit", "n", "no"):
            raise AnchorRejectedError("Run stopped by user at anchor approval.")
        if choice in ("e", "edit"):
            updated: list[AnchorGroup] = []
            for idx, grp in enumerate(groups, start=1):
                con.print(f"\n[bold]Editing Group {idx} ({', '.join(grp.seed_domains)})[/bold]")
                con.print(f"Current: {grp.anchor}")
                new_anchor = input("New anchor (leave blank to keep current): ").strip()
                updated.append(
                    AnchorGroup(
                        group_name=grp.group_name,
                        anchor=new_anchor if new_anchor else grp.anchor,
                        seed_domains=grp.seed_domains,
                    )
                )
            groups = updated
            for idx, grp in enumerate(groups, start=1):
                con.print(
                    Panel(
                        f"[bold]Seeds:[/bold] {', '.join(grp.seed_domains)}\n"
                        f"[bold]Anchor:[/bold] {grp.anchor}",
                        title=f"Updated ICP Anchor {idx}/{len(groups)}: {grp.group_name}",
                        border_style="green",
                    )
                )
            continue
        con.print("[yellow]Please enter 'a' (approve), 'e' (edit), or 's' (stop).[/yellow]")
