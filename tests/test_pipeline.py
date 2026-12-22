"""Mocked unit and end-to-end tests for all stages of the Lookalike Engine MVP."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anthropic
import httpx
import pandas as pd
import pytest

import lookalike
from engine.candidates import (
    CompanyEnrichError,
    chunk_domains,
    dry_run_estimate,
    find_candidates,
    map_employee_filters,
)
from engine.crawl import crawl_company_site
from engine.db import (
    ConfigError,
    init_db,
    load_settings,
)
from engine.export import EXPORT_COLUMNS, export_lookalikes_csv, import_feedback_csv
from engine.judge import judge_candidate
from engine.normalize import clean_domain, load_exclude_csv, load_seeds_csv
from engine.profile import (
    AnchorGroup,
    AnchorRejectedError,
    build_company_card,
    generate_icp_anchors,
    prompt_anchor_approval,
)
from engine.score import pre_score_candidates, score_and_classify


class FakeAnthropicClient:
    """Minimal fake Anthropic client returning queued JSON payloads."""

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self._responses.pop(0)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(payload))]
        )


def test_db_creates_five_tables_and_validates_keys(tmp_path: Path):
    db_path = tmp_path / "cache.db"
    conn = init_db(db_path)
    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert {"companies", "cards", "runs", "candidates", "feedback"}.issubset(tables)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("models:\n  card_writer: claude-haiku-5-5\n", encoding="utf-8")
    env_path = tmp_path / ".env"
    env_path.write_text(
        "COMPANYENRICH_API_KEY=paste-your-key\nANTHROPIC_API_KEY=\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_settings(config_path=cfg_path, env_path=env_path, db_path=db_path, require_keys=True)


def test_normalize_domains_and_seed_csv(tmp_path: Path):
    assert clean_domain("https://www.Gusto.com/about")[0] == "gusto.com"
    assert clean_domain("shop.acme.co.uk/pricing")[0] == "acme.co.uk"
    assert clean_domain("gmail.com")[0] is None
    assert clean_domain("user@rediffmail.com")[0] is None
    assert clean_domain("zoho.com")[0] == "zoho.com"
    assert clean_domain("zohomail.com")[0] is None
    assert clean_domain("")[0] is None

    seeds_csv = tmp_path / "seeds.csv"
    seeds_csv.write_text(
        "company_name,domain\n"
        "Gusto,https://www.Gusto.com/about\n"
        "Gusto Dup,gusto.com\n"
        "Personal,gmail.com\n"
        "Blank,\n"
        "Deel,deel.com\n",
        encoding="utf-8",
    )
    res = load_seeds_csv(seeds_csv)
    assert [s.domain for s in res.kept] == ["gusto.com", "deel.com"]
    assert len(res.rejected) == 3

    excl_csv = tmp_path / "exclude.csv"
    excl_csv.write_text("domain\nhttps://www.rippling.com/login\n", encoding="utf-8")
    excluded, _ = load_exclude_csv(excl_csv)
    assert excluded == {"rippling.com"}


def test_crawl_respects_robots_and_caches(tmp_path: Path):
    db_path = tmp_path / "cache.db"
    conn = init_db(db_path)

    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /pricing\n")
        if request.url.path == "/":
            html = "<html><body><main><h1>Acme Payroll</h1><p>Cloud payroll software for HR teams at growing businesses with automated tax filings and benefits.</p></main></body></html>"
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if request.url.path == "/about":
            html = "<html><body><main><p>Founded to simplify payroll, compliance, and onboarding for small and mid-sized employers.</p></main></body></html>"
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="Not found")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    with patch("engine.crawl.httpx.Client", side_effect=client_factory):
        res1 = crawl_company_site(
            "acme.com",
            conn,
            delay_seconds=0.0,
            max_chars=500,
        )

    assert not res1.from_cache
    assert "/pricing" not in requests_seen
    assert "Acme Payroll" in res1.text or "payroll" in res1.text.lower()

    # Second call should load from SQLite cache without hitting network
    requests_seen.clear()
    res2 = crawl_company_site("acme.com", conn, delay_seconds=0.0)
    assert res2.from_cache
    assert requests_seen == []
    conn.close()


def test_profile_cards_anchors_and_approval(tmp_path: Path, monkeypatch):
    conn = init_db(tmp_path / "cache.db")
    fake_claude = FakeAnthropicClient(
        [
            {
                "core_business": "Cloud payroll and HR platform for SMBs.",
                "buyer": "HR Manager at 20-500 person companies",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll", "benefits", "tax compliance"],
                "industries_served": ["Cross-industry"],
                "b2b_or_b2c": "B2B",
            },
            {
                "groups": [
                    {
                        "group_name": "SMB Payroll",
                        "anchor": "B2B payroll SaaS sold to HR teams at 20 to 500-person companies.",
                        "seed_domains": ["gusto.com"],
                    }
                ]
            },
        ]
    )

    card, from_cache = build_company_card(
        fake_claude, "claude-haiku-5-5", "gusto.com", "Gusto", "Payroll software", conn
    )
    assert not from_cache
    assert card["b2b_or_b2c"] == "B2B"
    sig_params = set(
        inspect.signature(anthropic.resources.messages.Messages.create).parameters
    )
    assert set(fake_claude.calls[0]).issubset(sig_params)

    # Cached card on second call
    card2, from_cache2 = build_company_card(
        fake_claude, "claude-haiku-5-5", "gusto.com", "Gusto", "Payroll software", conn
    )
    assert from_cache2
    assert card2 == card

    groups = generate_icp_anchors(
        fake_claude,
        "claude-haiku-5-5",
        [{"company_name": "Gusto", "domain": "gusto.com", "card": card}],
    )
    assert len(groups) == 1
    assert "payroll" in groups[0].anchor.lower()

    # Edit flow
    inputs = iter(["e", "Payroll & HR SaaS for US SMBs", "a"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    approved = prompt_anchor_approval(groups)
    assert approved[0].anchor == "Payroll & HR SaaS for US SMBs"

    # Stop flow
    monkeypatch.setattr("builtins.input", lambda _: "s")
    with pytest.raises(AnchorRejectedError):
        prompt_anchor_approval(groups)
    conn.close()


def test_candidates_chunking_dry_run_merge_and_errors(tmp_path: Path):
    assert len(chunk_domains([f"d{i}.com" for i in range(15)], 10)) == 2
    assert map_employee_filters(20, 400) == ["11-50", "51-200", "201-500"]

    groups = [
        AnchorGroup(
            group_name="HR SaaS",
            anchor="Payroll SaaS for SMBs",
            seed_domains=[f"seed{i}.com" for i in range(12)],
        )
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert len(body["lookalike"]["domains"]) <= 10
        if request.url.path == "/v2/companies/search/count":
            return httpx.Response(200, json={"count": 40})
        if request.url.path == "/v2/companies/search/preview":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "p1",
                            "name": "Paylocity",
                            "domain": "paylocity.com",
                            "employees": "501-1K",
                            "industry": "Software",
                            "location": {"country": {"code": "US"}},
                        }
                    ]
                },
            )
        if request.url.path == "/v2/companies/search":
            # Both batches return payrollhero.com -> vote_count should become 2
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "c1",
                            "name": "PayrollHero",
                            "domain": "payrollhero.com",
                            "employees": "51-200",
                            "industry": "HR Software",
                            "description": "Cloud payroll and HR software for SMEs",
                            "location": {"country": {"code": "US"}},
                        },
                        {
                            "id": "c2",
                            "name": "Excluded Co",
                            "domain": "excluded.com",
                            "employees": "51-200",
                        },
                    ],
                    "scores": {"c1": 0.91, "c2": 0.99},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dry = dry_run_estimate(
        "test-key",
        groups,
        {"excluded.com"},
        results_per_request=25,
        requests_per_second=100,
        client=client,
    )
    assert dry.batches == 2
    assert dry.estimated_results == 50
    assert dry.estimated_credits == 250

    conn = init_db(tmp_path / "cache.db")
    cands, credits = find_candidates(
        "test-key",
        groups,
        {"excluded.com"},
        conn,
        results_per_request=25,
        requests_per_second=100,
        client=client,
    )
    assert credits > 0
    assert len(cands) == 1
    assert cands[0]["domain"] == "payrollhero.com"
    assert cands[0]["vote_count"] == 2
    assert cands[0]["provider_score"] == pytest.approx(0.91)
    conn.close()
    client.close()

    # 403 on preview should still succeed with count estimate
    no_preview_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                httpx.Response(200, json={"count": 12})
                if req.url.path == "/v2/companies/search/count"
                else httpx.Response(403, json={"detail": "Your plan does not include preview"})
            )
        )
    )
    dry_no_prev = dry_run_estimate(
        "test-key",
        groups,
        set(),
        results_per_request=25,
        requests_per_second=100,
        client=no_preview_client,
    )
    assert dry_no_prev.total_available == 24
    assert dry_no_prev.estimated_credits == 120
    assert "not included" in dry_no_prev.preview_note
    no_preview_client.close()

    # 401 and 402 should fail cleanly
    err_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key"))
    )
    with pytest.raises(CompanyEnrichError, match="401"):
        find_candidates("bad", groups, set(), client=err_client)
    err_client.close()


def test_judge_and_scoring_and_export(tmp_path: Path):
    fake_claude = FakeAnthropicClient(
        [
            # True lookalike
            {
                "same_core_business": "yes",
                "same_buyer": "yes",
                "overlapping_capabilities": ["payroll", "benefits"],
                "confidence": 0.92,
                "reason": "Sells SMB payroll and HR SaaS to HR managers.",
            },
            # Same industry, different product
            {
                "same_core_business": "no",
                "same_buyer": "yes",
                "overlapping_capabilities": [],
                "confidence": 0.45,
                "reason": "Recruiting ATS only, not payroll.",
            },
            # Unrelated
            {
                "same_core_business": "no",
                "same_buyer": "no",
                "overlapping_capabilities": [],
                "confidence": 0.05,
                "reason": "Logistics freight broker.",
            },
        ]
    )

    v1 = judge_candidate(
        fake_claude,
        "claude-sonnet-5-5",
        anchor="B2B payroll SaaS for SMB HR teams",
        seed_cards=[],
        candidate_name="PayCo",
        candidate_domain="payco.com",
        candidate_card={"core_business": "Payroll SaaS"},
    )
    v2 = judge_candidate(
        fake_claude,
        "claude-sonnet-5-5",
        anchor="B2B payroll SaaS for SMB HR teams",
        seed_cards=[],
        candidate_name="ATSCo",
        candidate_domain="atsco.com",
        candidate_card={"core_business": "Applicant tracking"},
    )
    v3 = judge_candidate(
        fake_claude,
        "claude-sonnet-5-5",
        anchor="B2B payroll SaaS for SMB HR teams",
        seed_cards=[],
        candidate_name="FreightCo",
        candidate_domain="freightco.com",
        candidate_card={"core_business": "Freight brokerage"},
    )
    assert v1["passed"] is True
    assert v2["passed"] is False
    assert v3["passed"] is False

    seed_profiles = [
        {
            "domain": "gusto.com",
            "card": {
                "core_business": "Cloud payroll and HR SaaS",
                "buyer": "HR teams",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll", "benefits"],
                "industries_served": ["Cross-industry"],
            },
        }
    ]
    raw_cands = [
        {
            "domain": "payco.com",
            "company_name": "PayCo",
            "country": "US",
            "employees": "51-200",
            "employees_min": 51,
            "employees_max": 200,
            "industry": "HR Software",
            "description": "Cloud payroll and HR benefits software",
            "matched_seeds": ["gusto.com"],
            "vote_count": 2,
            "provider_score": 0.90,
        },
        {
            "domain": "atsco.com",
            "company_name": "ATSCo",
            "country": "US",
            "employees": "51-200",
            "employees_min": 51,
            "employees_max": 200,
            "industry": "HR Software",
            "description": "Applicant tracking for recruiters",
            "matched_seeds": ["gusto.com"],
            "vote_count": 1,
            "provider_score": 0.85,
        },
    ]

    all_cands, top = pre_score_candidates(
        raw_cands,
        seed_profiles,
        target_countries=["US"],
        min_employees=20,
        max_employees=500,
        max_to_verify=2,
    )
    assert len(top) == 2

    all_cands[0]["judge_passed"] = 1
    all_cands[0]["judge_confidence"] = v1["confidence"]
    all_cands[0]["overlapping_capabilities"] = v1["overlapping_capabilities"]
    all_cands[0]["reason"] = v1["reason"]

    all_cands[1]["judge_passed"] = 0
    all_cands[1]["judge_confidence"] = v2["confidence"]
    all_cands[1]["overlapping_capabilities"] = v2["overlapping_capabilities"]
    all_cands[1]["reason"] = v2["reason"]

    final = score_and_classify(all_cands, tier_a_min=0.80, tier_b_min=0.60)
    by_dom = {c["domain"]: c for c in final}
    assert by_dom["payco.com"]["tier"] == "Tier A"
    assert by_dom["atsco.com"]["tier"] == "Rejected"

    out_csv = tmp_path / "lookalikes.csv"
    written, count = export_lookalikes_csv(final, out_csv)
    assert count == 1
    df = pd.read_csv(written, dtype=str, keep_default_na=False)
    assert list(df.columns) == EXPORT_COLUMNS
    assert df.loc[0, "domain"] == "payco.com"

    # Feedback import round-trip
    df.loc[0, "feedback"] = "good"
    df.to_csv(written, index=False)
    conn = init_db(tmp_path / "cache.db")
    saved, skipped = import_feedback_csv(conn, written)
    assert saved == 1
    assert skipped == 0
    row = conn.execute("SELECT label FROM feedback WHERE domain='payco.com'").fetchone()
    assert row["label"] == "good"
    conn.close()


def test_cli_end_to_end_dry_run_and_full_run(tmp_path: Path, monkeypatch):
    # Prepare isolated project config/db/inputs
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
models:
  card_writer: claude-haiku-5-5
  judge: claude-sonnet-5-5
search:
  results_per_request: 10
  max_candidates_to_verify: 5
  requests_per_second: 100
crawl:
  timeout_seconds: 5
  delay_seconds: 0
  max_chars: 2000
  max_extra_pages: 1
filters:
  countries: ["US"]
  min_employees: 10
  max_employees: 500
tiers:
  tier_a_min: 0.75
  tier_b_min: 0.55
cache_days:
  website_text: 90
  company_data: 30
""",
        encoding="utf-8",
    )
    env = tmp_path / ".env"
    env.write_text(
        "COMPANYENRICH_API_KEY=ce_test_123\nANTHROPIC_API_KEY=ant_test_123\n",
        encoding="utf-8",
    )
    seeds_csv = tmp_path / "seeds.csv"
    seeds_csv.write_text("company_name,domain\nGusto,gusto.com\n", encoding="utf-8")
    db_path = tmp_path / "data" / "cache.db"

    monkeypatch.setattr(lookalike, "DEFAULT_ENV_PATH", env)
    monkeypatch.setattr(lookalike, "DEFAULT_DB_PATH", db_path)

    fake_claude = FakeAnthropicClient(
        [
            # Seed card
            {
                "core_business": "SMB payroll SaaS",
                "buyer": "HR managers",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll", "benefits"],
                "industries_served": ["Cross-industry"],
                "b2b_or_b2c": "B2B",
            },
            # ICP anchor
            {
                "groups": [
                    {
                        "group_name": "SMB Payroll",
                        "anchor": "SMB payroll SaaS for HR managers.",
                        "seed_domains": ["gusto.com"],
                    }
                ]
            },
            # Candidate card
            {
                "core_business": "SMB payroll and benefits SaaS",
                "buyer": "HR managers",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll", "benefits"],
                "industries_served": ["Cross-industry"],
                "b2b_or_b2c": "B2B",
            },
            # Judge verdict
            {
                "same_core_business": "yes",
                "same_buyer": "yes",
                "overlapping_capabilities": ["payroll", "benefits"],
                "confidence": 0.9,
                "reason": "Direct SMB payroll SaaS competitor.",
            },
        ]
    )

    def ce_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/companies/search/count":
            return httpx.Response(200, json={"count": 15})
        if request.url.path == "/v2/companies/search/preview":
            return httpx.Response(
                200,
                json={"items": [{"name": "Justworks", "domain": "justworks.com"}]},
            )
        if request.url.path == "/v2/companies/search":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "jw1",
                            "name": "Justworks",
                            "domain": "justworks.com",
                            "employees": "51-200",
                            "industry": "HR Software",
                            "description": "Payroll and benefits SaaS for SMB HR teams",
                            "location": {"country": {"code": "US"}},
                        }
                    ],
                    "scores": {"jw1": 0.92},
                },
            )
        return httpx.Response(404)

    ce_transport = httpx.MockTransport(ce_handler)
    real_httpx_client = httpx.Client

    def ce_client_factory(*args, **kwargs):
        kwargs["transport"] = ce_transport
        return real_httpx_client(*args, **kwargs)

    with (
        patch("lookalike.anthropic.Anthropic", return_value=fake_claude),
        patch(
            "lookalike.crawl_company_site",
            side_effect=lambda dom, *a, **kw: SimpleNamespace(
                domain=dom,
                text="Cloud payroll and benefits software for HR teams.",
                from_cache=False,
                pages_fetched=1,
                blocked_or_failed=False,
                note="",
            ),
        ),
        patch("engine.candidates.httpx.Client", side_effect=ce_client_factory),
    ):
        rc_dry = lookalike.main(
            ["--seeds", str(seeds_csv), "--config", str(cfg), "--dry-run", "--yes"]
        )
        assert rc_dry == 0

        # Reset queued fake responses for full run (seed card is already cached!)
        fake_claude._responses = [
            {
                "groups": [
                    {
                        "group_name": "SMB Payroll",
                        "anchor": "SMB payroll SaaS for HR managers.",
                        "seed_domains": ["gusto.com"],
                    }
                ]
            },
            {
                "core_business": "SMB payroll and benefits SaaS",
                "buyer": "HR managers",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll", "benefits"],
                "industries_served": ["Cross-industry"],
                "b2b_or_b2c": "B2B",
            },
            {
                "same_core_business": "yes",
                "same_buyer": "yes",
                "overlapping_capabilities": ["payroll", "benefits"],
                "confidence": 0.9,
                "reason": "Direct SMB payroll SaaS competitor.",
            },
        ]
        rc_full = lookalike.main(
            ["--seeds", str(seeds_csv), "--config", str(cfg), "--yes"]
        )
        assert rc_full == 0

    output_files = list((tmp_path / "data" / "output").glob("lookalikes_*.csv"))
    assert len(output_files) == 1
    out_df = pd.read_csv(output_files[0], dtype=str, keep_default_na=False)
    assert len(out_df) == 1
    assert out_df.loc[0, "domain"] == "justworks.com"
    assert out_df.loc[0, "tier"] == "Tier A"


def test_streamlit_ui_helpers(tmp_path: Path):
    import app
    from engine.db import create_run, save_feedback, update_run, upsert_candidate

    seed_res = app.clean_seed_rows(
        [
            {"company_name": "Gusto", "domain": "https://www.gusto.com/about"},
            {"company_name": "Gmail", "domain": "gmail.com"},
            {"company_name": "Gusto Dup", "domain": "gusto.com"},
            {"company_name": "", "domain": ""},
        ]
    )
    assert [s.domain for s in seed_res.kept] == ["gusto.com"]
    assert len(seed_res.rejected) == 2

    excluded = app.parse_exclude_domains("stripe.com, https://www.adyen.com/login\ngmail.com")
    assert excluded == {"stripe.com", "adyen.com"}

    conn = init_db(tmp_path / "cache.db")
    run_id = create_run(conn, [{"company_name": "Gusto", "domain": "gusto.com"}], {})
    upsert_candidate(
        conn,
        run_id,
        {
            "domain": "justworks.com",
            "company_name": "Justworks",
            "country": "US",
            "employees": "51-200",
            "industry": "HR Software",
            "matched_seeds": ["gusto.com"],
            "overlapping_capabilities": ["payroll"],
            "reason": "Strong payroll match.",
            "final_score": 0.88,
            "tier": "Tier A",
            "judge_passed": 1,
            "judge_confidence": 0.9,
        },
    )
    upsert_candidate(
        conn,
        run_id,
        {
            "domain": "badco.com",
            "company_name": "BadCo",
            "final_score": 0.25,
            "tier": "Rejected",
            "judge_passed": 0,
        },
    )
    update_run(conn, run_id, credits_used=50, status="completed")
    save_feedback(conn, "justworks.com", "good", run_id=run_id)

    runs = app.list_recent_runs(conn)
    assert len(runs) == 1
    assert runs[0]["candidate_count"] == 2

    loaded = app.load_run_candidates(conn, run_id)
    assert loaded[0]["domain"] == "justworks.com"
    assert loaded[0]["feedback"] == "good"

    df_ab = app.candidates_to_dataframe(loaded, include_rejected=False)
    assert list(df_ab["domain"]) == ["justworks.com"]
    assert list(df_ab.columns) == EXPORT_COLUMNS

    df_all = app.candidates_to_dataframe(loaded, include_rejected=True)
    assert len(df_all) == 2
    conn.close()


def test_streamlit_auth_and_public_mode(monkeypatch):
    import app

    assert app.verify_app_password("secret123", "secret123") is True
    assert app.verify_app_password("wrong", "secret123") is False
    assert app.verify_app_password("", "") is True

    monkeypatch.setenv("APP_PASSWORD", "team-pass")
    monkeypatch.setenv("PUBLIC_MODE", "true")
    assert app.get_app_secret("APP_PASSWORD") == "team-pass"
    assert app.is_public_byok_mode() is True

    monkeypatch.setenv("PUBLIC_MODE", "false")
    assert app.is_public_byok_mode() is False


def test_judge_prompt_caching_and_parallel_runner(tmp_path: Path):
    from engine.normalize import SeedCompany
    from engine.runner import profile_seeds_parallel, verify_candidates_parallel

    many_seeds = [
        {"company_name": f"Seed{i}", "domain": f"seed{i}.com", "card": {"core_business": f"CRM {i}"}}
        for i in range(10)
    ]
    fake_judge = FakeAnthropicClient(
        [
            {
                "same_core_business": "yes",
                "same_buyer": "yes",
                "overlapping_capabilities": ["crm"],
                "confidence": 0.9,
                "reason": "Direct CRM match.",
            }
        ]
    )
    verdict = judge_candidate(
        fake_judge,
        "claude-sonnet-5-5",
        anchor="B2B CRM SaaS",
        seed_cards=many_seeds,
        candidate_name="Acme CRM",
        candidate_domain="acmecrm.com",
        candidate_card={"core_business": "B2B CRM SaaS"},
    )
    assert verdict["passed"] is True
    call_kwargs = fake_judge.calls[0]
    assert call_kwargs["output_config"]["effort"] == "medium"
    assert isinstance(call_kwargs["system"], list)
    assert call_kwargs["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert "seed3.com" in call_kwargs["system"][1]["text"]
    assert "seed4.com" not in call_kwargs["system"][1]["text"]

    # Parallel runner test with 3 seeds and 3 candidates
    conn = init_db(tmp_path / "cache.db")
    card_payload = {
        "core_business": "B2B CRM SaaS",
        "buyer": "Sales teams",
        "business_model": "B2B SaaS",
        "capabilities": ["pipeline", "contacts", "reporting"],
        "industries_served": ["Cross-industry"],
        "b2b_or_b2c": "B2B",
    }
    judge_payload = {
        "same_core_business": "yes",
        "same_buyer": "yes",
        "overlapping_capabilities": ["pipeline"],
        "confidence": 0.85,
        "reason": "Matches B2B CRM SaaS anchor.",
    }

    class ThreadSafeFakeClaude:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            sys_text = str(kwargs.get("system", ""))
            payload = judge_payload if "ICP Anchor" in sys_text else card_payload
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=json.dumps(payload))]
            )

    seeds = [
        SeedCompany(company_name=f"S{i}", domain=f"s{i}.com")
        for i in range(3)
    ]
    crawl_calls: list[str] = []

    def fake_crawl(dom, *a, **kw):
        crawl_calls.append(dom)
        return SimpleNamespace(
            domain=dom,
            text=f"Website text for {dom}",
            from_cache=False,
            pages_fetched=1,
            blocked_or_failed=False,
            note="",
        )

    profiles = profile_seeds_parallel(
        conn,
        ThreadSafeFakeClaude(),
        "claude-haiku-5-5",
        seeds,
        crawl_cfg={"max_chars": 3500},
        max_workers=3,
        crawl_fn=fake_crawl,
    )
    assert [p["domain"] for p in profiles] == ["s0.com", "s1.com", "s2.com"]
    assert len(crawl_calls) == 3

    cands = [
        {
            "domain": f"c{i}.com",
            "company_name": f"Cand{i}",
            "description": "Cloud CRM platform",
            "anchor_group": "CRM",
        }
        for i in range(3)
    ]
    groups = [AnchorGroup(group_name="CRM", anchor="B2B CRM SaaS", seed_domains=["s0.com"])]
    crawl_calls.clear()
    verify_candidates_parallel(
        conn,
        ThreadSafeFakeClaude(),
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        cands,
        seed_profiles=profiles,
        groups=groups,
        crawl_cfg={"max_chars": 3500},
        max_workers=3,
        skip_crawl=True,
        crawl_fn=fake_crawl,
    )
    # skip_crawl=True skips crawling when candidate already has description
    assert crawl_calls == []
    assert all(c["judge_passed"] == 1 for c in cands)
    conn.close()


def test_credit_saving_gates_and_auto_exclude(tmp_path: Path):
    from engine.export import append_exclusions_csv
    from engine.runner import verify_candidates_parallel

    # 1. min_pre_score skips weak pre-scored leads before Claude
    seed_profiles = [
        {
            "company_name": "Gusto",
            "domain": "gusto.com",
            "card": {
                "core_business": "B2B payroll SaaS",
                "buyer": "HR managers",
                "business_model": "B2B SaaS",
                "capabilities": ["payroll"],
                "industries_served": ["Cross-industry"],
                "b2b_or_b2c": "B2B",
            },
        }
    ]
    cands = [
        {
            "domain": "strong.com",
            "company_name": "StrongPay",
            "country": "US",
            "description": "B2B payroll SaaS",
            "vote_count": 2,
            "provider_score": 0.9,
            "anchor_group": "Payroll",
        },
        {
            "domain": "weak.com",
            "company_name": "WeakCo",
            "country": "FR",
            "description": "Bakery",
            "vote_count": 1,
            "provider_score": 0.01,
            "anchor_group": "Payroll",
        },
    ]
    _, to_verify = pre_score_candidates(
        cands,
        seed_profiles,
        target_countries=["US"],
        min_pre_score=0.50,
    )
    assert [c["domain"] for c in to_verify] == ["strong.com"]

    # 2. B2C candidate skips Sonnet judge when seeds are B2B
    conn = init_db(tmp_path / "cache.db")
    judge_calls = 0

    class B2CFakeClaude:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            nonlocal judge_calls
            sys_text = str(kwargs.get("system", ""))
            if "ICP Anchor" in sys_text:
                judge_calls += 1
                raise AssertionError("Sonnet judge should be skipped for B2C mismatch!")
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="text",
                        text=json.dumps(
                            {
                                "core_business": "Consumer personal budget app",
                                "buyer": "Individual consumers",
                                "business_model": "B2C Freemium",
                                "capabilities": ["budgeting"],
                                "industries_served": ["Consumer"],
                                "b2b_or_b2c": "B2C",
                            }
                        ),
                    )
                ]
            )

    b2c_cand = [
        {
            "domain": "consumerapp.com",
            "company_name": "ConsumerApp",
            "description": "Personal budgeting app",
            "anchor_group": "Payroll",
        }
    ]
    groups = [AnchorGroup(group_name="Payroll", anchor="B2B payroll SaaS", seed_domains=["gusto.com"])]
    verify_candidates_parallel(
        conn,
        B2CFakeClaude(),
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        b2c_cand,
        seed_profiles=seed_profiles,
        groups=groups,
        crawl_cfg={"max_chars": 3500},
        max_workers=1,
        skip_crawl=True,
    )
    assert judge_calls == 0
    assert b2c_cand[0]["judge_passed"] == 0
    assert "Skipped Sonnet judge" in b2c_cand[0]["reason"]
    conn.close()

    # 3. append_exclusions_csv deduplicates and merges cleanly
    excl_path = tmp_path / "exclude.csv"
    excl_path.write_text("domain\nexisting.com\n", encoding="utf-8")
    added = append_exclusions_csv(
        excl_path,
        ["https://www.consumerapp.com/about", "existing.com", "badco.com"],
    )
    assert added == 2
    saved_df = pd.read_csv(excl_path, dtype=str)
    assert list(saved_df["domain"]) == ["badco.com", "consumerapp.com", "existing.com"]


def test_stage_strip_progression():
    import app

    s0 = app.compute_stage_statuses(seed_ready=False, anchor_ready=False, results_ready=False)
    assert [x["status"] for x in s0] == ["active", "locked", "locked", "locked"]

    s1 = app.compute_stage_statuses(seed_ready=True, anchor_ready=False, results_ready=False)
    assert [x["status"] for x in s1] == ["done", "active", "locked", "locked"]

    s2 = app.compute_stage_statuses(seed_ready=True, anchor_ready=True, results_ready=False)
    assert [x["status"] for x in s2] == ["done", "done", "active", "locked"]

    s3 = app.compute_stage_statuses(seed_ready=True, anchor_ready=True, results_ready=True)
    assert [x["status"] for x in s3] == ["done", "done", "done", "active"]


def test_lookalike_min_score_and_semantic_mode(tmp_path: Path):
    from engine.candidates import build_search_payload

    p_no_min = build_search_payload(["gusto.com"], set(), min_score=0.0)
    assert "minScore" not in p_no_min["lookalike"]

    p_with_min = build_search_payload(["gusto.com"], set(), min_score=0.55)
    assert p_with_min["lookalike"]["minScore"] == 0.55

    p_sem = build_search_payload(
        ["gusto.com", "deel.com"],
        {"excluded.com"},
        search_mode="semantic",
        semantic_query="B2B payroll SaaS for SMB HR teams",
        page_size=25,
    )
    assert "lookalike" not in p_sem
    assert p_sem["semantic"] == {"query": "B2B payroll SaaS for SMB HR teams"}
    assert "gusto.com" in p_sem["filter"]["domain"]["notIn"]
    assert p_sem["pageSize"] == 25

    # Semantic mode sends 1 request per AnchorGroup (even with 12 seeds) and bills 2 credits/result
    groups = [
        AnchorGroup(
            group_name="HR SaaS",
            anchor="B2B payroll SaaS for SMB HR teams",
            seed_domains=[f"seed{i}.com" for i in range(12)],
        )
    ]
    bodies_seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies_seen.append(json.loads(request.content.decode()))
        if request.url.path == "/v2/companies/search/count":
            return httpx.Response(200, json={"count": 30})
        if request.url.path == "/v2/companies/search/preview":
            return httpx.Response(403, json={"detail": "Preview unavailable"})
        if request.url.path == "/v2/companies/search":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "s1",
                            "name": "Rippling",
                            "domain": "rippling.com",
                            "employees": "501-1K",
                            "industry": "HR Software",
                            "location": {"country": {"code": "US"}},
                        }
                    ],
                    "scores": {"s1": 0.88},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dry = dry_run_estimate(
        "test-key",
        groups,
        set(),
        results_per_request=20,
        search_mode="semantic",
        client=client,
    )
    assert dry.batches == 1
    assert dry.estimated_results == 20
    assert dry.estimated_credits == 40
    assert dry.credits_per_result == 2
    assert bodies_seen[0]["semantic"] == {"query": "B2B payroll SaaS for SMB HR teams"}

    conn = init_db(tmp_path / "cache.db")
    cands, credits = find_candidates(
        "test-key",
        groups,
        set(),
        conn,
        results_per_request=20,
        search_mode="semantic",
        client=client,
    )
    assert credits == 2
    assert len(cands) == 1
    assert len(cands[0]["matched_seeds"]) == 12
    conn.close()
    client.close()
