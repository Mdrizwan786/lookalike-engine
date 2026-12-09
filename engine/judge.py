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
    system_prompt = (
        "You are a strict B2B market analyst verifying lookalike companies. "
        "Reject companies that merely operate in the same broad industry if they sell a different core product or target a different buyer. "
        "Reply ONLY with valid JSON."
    )

    user_prompt = f"""Compare the candidate company against the ICP anchor and seed company cards.

ICP Anchor:
{anchor}

Seed Company Cards (reference examples):
{json.dumps(seed_cards, indent=2)}

Candidate Company: {candidate_name} ({candidate_domain})
Candidate Card:
{json.dumps(candidate_card, indent=2)}

Return ONLY JSON with these exact keys:
- "same_core_business": "yes" or "no"
- "same_buyer": "yes" or "no"
- "overlapping_capabilities": list of specific overlapping capabilities (empty list if none)
- "confidence": number between 0.0 and 1.0 representing how strong a lookalike this is
- "reason": one concise sentence explaining why it passes or fails
"""

    raw = _call_claude_json(
        client,
        model,
        system_prompt,
        user_prompt,
        max_tokens=4096,
        json_schema=JUDGE_JSON_SCHEMA,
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
