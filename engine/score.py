"""Stage 6: Pre-scoring (TF-IDF + fit) and final weighted scoring + tier assignment."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_WEIGHTS: dict[str, float] = {
    "judge": 0.35,
    "provider": 0.25,
    "keywords": 0.15,
    "fit": 0.15,
    "votes": 0.10,
}


def _seed_card_to_text(seed_profile: dict[str, Any]) -> str:
    card = seed_profile.get("card") or seed_profile
    parts = [
        str(card.get("core_business") or ""),
        str(card.get("buyer") or ""),
        str(card.get("business_model") or ""),
        " ".join(card.get("capabilities") or []),
        " ".join(card.get("industries_served") or []),
    ]
    return " ".join(p for p in parts if p).strip()


def _candidate_to_text(candidate: dict[str, Any]) -> str:
    parts = [
        str(candidate.get("company_name") or ""),
        str(candidate.get("industry") or ""),
        str(candidate.get("description") or ""),
    ]
    return " ".join(p for p in parts if p).strip()


def compute_keyword_scores(
    seed_profiles: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[float]:
    """Compute TF-IDF cosine similarity between each candidate and the seed cards."""
    if not candidates:
        return []

    seed_docs = [_seed_card_to_text(sp) for sp in seed_profiles]
    seed_docs = [doc for doc in seed_docs if doc]
    if not seed_docs:
        return [0.0] * len(candidates)

    cand_docs = [_candidate_to_text(c) for c in candidates]
    if not any(cand_docs):
        return [0.0] * len(candidates)

    corpus = seed_docs + cand_docs
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return [0.0] * len(candidates)

    seed_matrix = matrix[: len(seed_docs)]
    cand_matrix = matrix[len(seed_docs) :]
    sims = cosine_similarity(cand_matrix, seed_matrix)

    results: list[float] = []
    for idx in range(len(candidates)):
        if not cand_docs[idx]:
            results.append(0.0)
        else:
            row_max = float(sims[idx].max()) if sims.shape[1] > 0 else 0.0
            results.append(max(0.0, min(1.0, row_max)))
    return results


def compute_fit_score(
    candidate: dict[str, Any],
    *,
    target_countries: set[str],
    min_employees: int | None,
    max_employees: int | None,
) -> float:
    """Compute [0, 1] size and country fit score."""
    # Country fit
    cand_country = str(candidate.get("country") or "").strip().upper()
    if not target_countries:
        country_fit = 1.0
    elif not cand_country:
        country_fit = 0.5
    elif cand_country in target_countries:
        country_fit = 1.0
    else:
        country_fit = 0.2

    # Employee size fit
    c_min = candidate.get("employees_min")
    c_max = candidate.get("employees_max")
    if min_employees is None and max_employees is None:
        size_fit = 1.0
    elif c_min is None and c_max is None:
        size_fit = 0.5
    else:
        c_low = float(c_min if c_min is not None else c_max)
        c_high = float(c_max if c_max is not None else c_min)
        t_low = float(min_employees if min_employees is not None else 1)
        t_high = float(max_employees if max_employees is not None else 10**9)

        if c_high >= t_low and c_low <= t_high:
            size_fit = 1.0
        elif c_high < t_low:
            ratio = (t_low - c_high) / max(t_low, 1.0)
            size_fit = max(0.1, 1.0 - min(ratio, 0.9))
        else:
            ratio = (c_low - t_high) / max(c_low, 1.0)
            size_fit = max(0.1, 1.0 - min(ratio, 0.9))

    return round(0.5 * country_fit + 0.5 * size_fit, 4)


def pre_score_candidates(
    candidates: list[dict[str, Any]],
    seed_profiles: list[dict[str, Any]],
    *,
    target_countries: list[str] | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    max_to_verify: int = 150,
    min_pre_score: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score all candidates cheaply using provider score, TF-IDF, fit, and vote count.

    Returns (all_scored_sorted, top_candidates_to_verify).
    """
    if not candidates:
        return [], []

    countries_set = {c.strip().upper() for c in (target_countries or []) if c.strip()}
    kw_scores = compute_keyword_scores(seed_profiles, candidates)
    max_votes = max(int(c.get("vote_count", 1)) for c in candidates)

    for idx, cand in enumerate(candidates):
        kw = kw_scores[idx]
        fit = compute_fit_score(
            cand,
            target_countries=countries_set,
            min_employees=min_employees,
            max_employees=max_employees,
        )
        vote_norm = float(cand.get("vote_count", 1)) / max(max_votes, 1)
        prov = float(cand.get("provider_score", 0.0))

        # Re-normalize non-judge weights (0.25 + 0.15 + 0.15 + 0.10 = 0.65)
        pre = (0.25 * prov + 0.15 * kw + 0.15 * fit + 0.10 * vote_norm) / 0.65

        cand["keyword_score"] = round(kw, 4)
        cand["fit_score"] = round(fit, 4)
        cand["vote_score"] = round(vote_norm, 4)
        cand["pre_score"] = round(pre, 4)

    ranked = sorted(candidates, key=lambda c: c["pre_score"], reverse=True)
    eligible = [c for c in ranked if c["pre_score"] >= float(min_pre_score)]
    to_verify = eligible[: max(0, int(max_to_verify))]
    return ranked, to_verify


def score_and_classify(
    candidates: list[dict[str, Any]],
    *,
    tier_a_min: float = 0.80,
    tier_b_min: float = 0.60,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Compute final weighted score and assign Tier A, Tier B, or Rejected."""
    w = weights or DEFAULT_WEIGHTS
    max_votes = max((int(c.get("vote_count", 1)) for c in candidates), default=1)

    for cand in candidates:
        passed = bool(cand.get("judge_passed"))
        judge_val = float(cand.get("judge_confidence") or 0.0) if passed else 0.0
        prov_val = float(cand.get("provider_score") or 0.0)
        kw_val = float(cand.get("keyword_score") or 0.0)
        fit_val = float(cand.get("fit_score") or 0.0)
        vote_val = float(cand.get("vote_count", 1)) / max(max_votes, 1)

        final = (
            w["judge"] * judge_val
            + w["provider"] * prov_val
            + w["keywords"] * kw_val
            + w["fit"] * fit_val
            + w["votes"] * vote_val
        )
        final = round(max(0.0, min(1.0, final)), 4)
        cand["final_score"] = final

        if passed and final >= tier_a_min:
            cand["tier"] = "Tier A"
        elif passed and final >= tier_b_min:
            cand["tier"] = "Tier B"
        else:
            cand["tier"] = "Rejected"

    tier_order = {"Tier A": 0, "Tier B": 1, "Rejected": 2}
    return sorted(
        candidates,
        key=lambda c: (tier_order.get(c["tier"], 9), -float(c.get("final_score") or 0.0)),
    )
