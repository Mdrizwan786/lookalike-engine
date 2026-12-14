"""Stage 5: Verify top candidates against the ICP anchor and seed cards using Claude."""

from __future__ import annotations

import json
from typing import Any

import anthropic

from engine.profile import _call_claude_json

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "same_core_business": {"type": "string", "enum": ["yes", "no"]},
        "same_buyer": {"type": "string", "enum": ["yes", "no"]},
        "overlapping_capabilities": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": [
        "same_core_business",
        "same_buyer",
        "overlapping_capabilities",
        "confidence",
        "reason",
    ],
    "additionalProperties": False,
}


def _to_yes_no(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value or "").strip().lower()
    if text in ("yes", "true", "y", "1"):
        return "yes"
    return "no"


MAX_REFERENCE_SEED_CARDS = 4


def _compact_seed_examples(seed_cards: list[dict[str, Any]]) -> str:
    """Keep at most MAX_REFERENCE_SEED_CARDS compactly serialized to save judge tokens."""
    sample = []
    for item in seed_cards[:MAX_REFERENCE_SEED_CARDS]:
        if "card" in item:
            sample.append(
                {
                    "company_name": item.get("company_name", ""),
                    "domain": item.get("domain", ""),
                    "card": item["card"],
                }
            )
        else:
            sample.append(item)
    return json.dumps(sample, separators=(",", ":"))


def judge_candidate(
    client: anthropic.Anthropic,
    model: str,
    *,
    anchor: str,
    seed_cards: list[dict[str, Any]],
    candidate_name: str,
    candidate_domain: str,
    candidate_card: dict[str, Any],
) -> dict[str, Any]:
    """Compare a candidate card against the ICP anchor and seed cards.

    Returns normalized verdict dict with:
      same_core_business ("yes"|"no"),
      same_buyer ("yes"|"no"),
      passed (bool),
      overlapping_capabilities (list[str]),
      confidence (float 0..1),
      reason (str)
    """
    base_instructions = (
        "You are a strict B2B market analyst verifying lookalike companies. "
        "Reject companies that merely operate in the same broad industry if they sell a different core product or target a different buyer. "
        "Reply ONLY with valid JSON with keys: same_core_business ('yes'|'no'), same_buyer ('yes'|'no'), "
        "overlapping_capabilities (list), confidence (0.0..1.0), reason (one concise sentence)."
    )
    shared_context = (
        f"ICP Anchor:\n{anchor}\n\n"
        f"Reference Seed Cards (sample):\n{_compact_seed_examples(seed_cards)}"
    )
    system_prompt = f"{base_instructions}\n\n{shared_context}"
    system_blocks = [
        {"type": "text", "text": base_instructions},
        {
            "type": "text",
            "text": shared_context,
            "cache_control": {"type": "ephemeral"},
        },
    ]

    user_prompt = (
        f"Candidate Company: {candidate_name} ({candidate_domain})\n"
        f"Candidate Card:\n{json.dumps(candidate_card, separators=(',', ':'))}"
    )

    raw = _call_claude_json(
        client,
        model,
        system_prompt,
        user_prompt,
        max_tokens=4096,
        json_schema=JUDGE_JSON_SCHEMA,
        effort="medium",
        system_blocks=system_blocks,
    )
    same_business = _to_yes_no(raw.get("same_core_business"))
    same_buyer = _to_yes_no(raw.get("same_buyer"))

    caps = raw.get("overlapping_capabilities") or []
    if isinstance(caps, str):
        caps = [c.strip() for c in caps.split(",") if c.strip()]
    caps = [str(c).strip() for c in caps if str(c).strip()]

    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    reason = str(raw.get("reason", "")).strip()
    if not reason:
        reason = "Evaluated against ICP anchor."

    passed = (same_business == "yes") and (same_buyer == "yes")

    return {
        "same_core_business": same_business,
        "same_buyer": same_buyer,
        "passed": passed,
        "overlapping_capabilities": caps,
        "confidence": confidence,
        "reason": reason,
    }
