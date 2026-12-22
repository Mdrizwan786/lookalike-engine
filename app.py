"""Streamlit web UI for the Company Lookalike Engine MVP."""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from engine.db import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_ENV_PATH,
    PROJECT_ROOT,
    ConfigError,
    _is_placeholder,
    create_run,
    init_db,
    load_settings,
    save_feedback,
    update_run,
    upsert_candidate,
)
from engine.export import (
    EXPORT_COLUMNS,
    append_exclusions_csv,
    build_output_path,
    export_lookalikes_csv,
)
from engine.normalize import (
    RejectedRow,
    SeedCompany,
    SeedLoadResult,
    clean_domain,
    load_exclude_csv,
    load_seeds_csv,
)

if TYPE_CHECKING:
    from engine.profile import AnchorGroup


def clean_seed_rows(
    rows: list[dict[str, Any]], max_seeds: int = 20
) -> SeedLoadResult:
    """Clean, validate, and deduplicate seed rows from UI tables or CSVs."""
    result = SeedLoadResult()
    seen_domains: set[str] = set()

    for row in rows:
        raw_domain = row.get("domain", "")
        raw_name = str(row.get("company_name") or "").strip()

        cleaned, reason = clean_domain(raw_domain)
        if not cleaned:
            if str(raw_domain or "").strip() or raw_name:
                result.rejected.append(
                    RejectedRow(
                        raw_value=str(raw_domain or raw_name),
                        reason=reason or "invalid",
                    )
                )
            continue

        if cleaned in seen_domains:
            result.rejected.append(
                RejectedRow(
                    raw_value=str(raw_domain),
                    reason=f"duplicate ({cleaned})",
                )
            )
            continue

        seen_domains.add(cleaned)
        result.kept.append(
            SeedCompany(
                company_name=raw_name if raw_name else cleaned,
                domain=cleaned,
            )
        )

    if max_seeds and len(result.kept) > max_seeds:
        raise ValueError(
            f"Too many valid seeds ({len(result.kept)}). MVP supports at most {max_seeds} seeds per run."
        )
    return result


def parse_exclude_domains(raw_text: str) -> set[str]:
    """Parse newline- or comma-separated exclusion domains into a cleaned set."""
    excluded: set[str] = set()
    for token in raw_text.replace(",", "\n").splitlines():
        cleaned, _ = clean_domain(token.strip())
        if cleaned:
            excluded.add(cleaned)
    return excluded


def list_recent_runs(
    conn: sqlite3.Connection, limit: int = 25
) -> list[dict[str, Any]]:
    """Return recent runs from SQLite ordered newest first."""
    rows = conn.execute(
        """
        SELECT r.id, r.created_at, r.seeds_json, r.credits_used, r.status,
               COUNT(c.domain) AS candidate_count
        FROM runs r
        LEFT JOIN candidates c ON c.run_id = r.id
        GROUP BY r.id
        ORDER BY r.id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    runs: list[dict[str, Any]] = []
    for row in rows:
        try:
            seeds = json.loads(row["seeds_json"] or "[]")
        except json.JSONDecodeError:
            seeds = []
        runs.append(
            {
                "id": int(row["id"]),
                "created_at": str(row["created_at"]),
                "seed_count": len(seeds),
                "credits_used": int(row["credits_used"] or 0),
                "status": str(row["status"] or ""),
                "candidate_count": int(row["candidate_count"] or 0),
            }
        )
    return runs


def load_run_candidates(
    conn: sqlite3.Connection, run_id: int
) -> list[dict[str, Any]]:
    """Load candidates and any saved feedback labels for a run_id."""
    rows = conn.execute(
        """
        SELECT c.*, f.label AS feedback_label
        FROM candidates c
        LEFT JOIN feedback f
          ON f.domain = c.domain AND f.run_id IN (c.run_id, 0)
        WHERE c.run_id = ?
        ORDER BY
            CASE c.tier
                WHEN 'Tier A' THEN 0
                WHEN 'Tier B' THEN 1
                ELSE 2
            END,
            COALESCE(c.final_score, 0.0) DESC
        """,
        (run_id,),
    ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            matched_seeds = json.loads(row["matched_seeds_json"] or "[]")
        except json.JSONDecodeError:
            matched_seeds = []
        try:
            overlaps = json.loads(row["overlapping_capabilities_json"] or "[]")
        except json.JSONDecodeError:
            overlaps = []
        results.append(
            {
                "domain": row["domain"],
                "company_name": row["company_name"] or row["domain"],
                "country": row["country"] or "",
                "employees": row["employees"] or "",
                "industry": row["industry"] or "",
                "matched_seeds": matched_seeds,
                "overlapping_capabilities": overlaps,
                "reason": row["reason"] or "",
                "final_score": row["final_score"] or 0.0,
                "tier": row["tier"] or "Rejected",
                "vote_count": row["vote_count"] or 1,
                "provider_score": row["provider_score"] or 0.0,
                "judge_passed": row["judge_passed"],
                "judge_confidence": row["judge_confidence"],
                "feedback": row["feedback_label"] or "",
            }
        )
    return results


def candidates_to_dataframe(
    candidates: list[dict[str, Any]], include_rejected: bool = False
) -> pd.DataFrame:
    """Convert candidate dicts into a display/export DataFrame."""
    filtered = (
        candidates
        if include_rejected
        else [c for c in candidates if c.get("tier") in ("Tier A", "Tier B")]
    )
    rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(filtered, start=1):
        matched = cand.get("matched_seeds") or []
        overlaps = cand.get("overlapping_capabilities") or []
        rows.append(
            {
                "rank": idx,
                "tier": cand.get("tier") or "",
                "score": round(float(cand.get("final_score") or 0.0), 4),
                "company_name": cand.get("company_name") or cand.get("domain", ""),
                "domain": cand.get("domain", ""),
                "country": cand.get("country") or "",
                "employees": cand.get("employees") or "",
                "industry": cand.get("industry") or "",
                "matched_seeds": ", ".join(str(s) for s in matched)
                if isinstance(matched, list)
                else str(matched),
                "overlapping_capabilities": ", ".join(str(o) for o in overlaps)
                if isinstance(overlaps, list)
                else str(overlaps),
                "reason": cand.get("reason") or "",
                "feedback": cand.get("feedback") or "",
            }
        )
    return pd.DataFrame(rows, columns=EXPORT_COLUMNS)


def _list_input_seed_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.glob("*.csv") if p.name.lower() != "exclude.csv"
    )


def get_app_secret(name: str) -> str:
    """Read a secret from environment variables first, then Streamlit st.secrets."""
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(name, "")
        return str(secret_val or "").strip()
    except Exception:
        return ""


def is_public_byok_mode() -> bool:
    """Return True when PUBLIC_MODE forces visitors to supply their own API keys."""
    return get_app_secret("PUBLIC_MODE").lower() in ("1", "true", "yes")


def verify_app_password(candidate: str, expected: str) -> bool:
    """Constant-time password comparison for APP_PASSWORD gate."""
    if not expected:
        return True
    return hmac.compare_digest(candidate or "", expected)


def _require_login_if_configured(expected_password: str) -> bool:
    """Render login form and block app access until APP_PASSWORD is entered."""
    if not expected_password or st.session_state.get("authenticated"):
        return True

    st.title("Company Lookalike Engine")
    st.info("This deployment is password-protected. Enter the access password to continue.")
    with st.form("login_form"):
        entered = st.text_input("Access Password", type="password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if submitted:
        if verify_app_password(entered, expected_password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


def compute_stage_statuses(
    seed_ready: bool, anchor_ready: bool, results_ready: bool
) -> list[dict[str, str]]:
    """Compute display state ('done', 'active', 'locked') for the 4 pipeline stages."""
    return [
        {
            "step": "1",
            "title": "Seeds & Exclusions",
            "status": "done" if seed_ready else "active",
        },
        {
            "step": "2",
            "title": "Profile & ICP Anchor",
            "status": "done" if anchor_ready else ("active" if seed_ready else "locked"),
        },
        {
            "step": "3",
            "title": "Estimate & Discover",
            "status": "done" if results_ready else ("active" if anchor_ready else "locked"),
        },
        {
            "step": "4",
            "title": "Results & Export",
            "status": "active" if results_ready else "locked",
        },
    ]


def _inject_stage_styles() -> None:
    st.markdown(
        """
        <style>
        .stage-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 20px 0;
        }
        @media (max-width: 768px) {
            .stage-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .stage-pill {
            border-radius: 10px;
            padding: 10px 14px;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: rgba(128, 128, 128, 0.06);
            display: flex;
            flex-direction: column;
            gap: 4px;
        }
        .stage-pill.done {
            border-color: #16a34a;
            background: rgba(22, 163, 74, 0.10);
        }
        .stage-pill.active {
            border-color: #2563eb;
            background: rgba(37, 99, 235, 0.10);
            box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.25);
        }
        .stage-pill.locked {
            opacity: 0.55;
            border-style: dashed;
        }
        .stage-pill-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .stage-pill-title {
            font-size: 0.95rem;
            font-weight: 600;
        }
        .st-key-locked_stage_2,
        .st-key-locked_stage_3,
        .st-key-locked_stage_4 {
            filter: blur(2.5px);
            opacity: 0.45;
            pointer-events: none;
            user-select: none;
            transition: filter 0.25s ease, opacity 0.25s ease;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_stage_strip(statuses: list[dict[str, str]]) -> None:
    badge_map = {
        "done": "✓ Done",
        "active": "● Ready",
        "locked": "🔒 Locked",
    }
    cards_html = []
    for item in statuses:
        st_cls = item["status"]
        badge = badge_map.get(st_cls, "")
        cards_html.append(
            f'<div class="stage-pill {st_cls}">'
            f'<div class="stage-pill-top"><span>Stage {item["step"]}</span><span>{badge}</span></div>'
            f'<div class="stage-pill-title">{item["title"]}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="stage-strip">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "authenticated": False,
        "seed_result": None,
        "exclude_domains": set(),
        "seed_profiles": None,
        "anchor_groups": None,
        "dry_run_summary": None,
        "run_results": None,
        "active_run_id": None,
        "last_credits_spent": 0,
        "last_export_path": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_app() -> None:
    """Render the Streamlit interface."""
    st.set_page_config(
        page_title="Company Lookalike Engine",
        page_icon="🎯",
        layout="wide",
    )
    _init_session_state()

    try:
        settings = load_settings(
            config_path=DEFAULT_CONFIG_PATH,
            env_path=DEFAULT_ENV_PATH,
            db_path=DEFAULT_DB_PATH,
            require_keys=False,
        )
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        return

    app_password = get_app_secret("APP_PASSWORD")
    if not _require_login_if_configured(app_password):
        return

    st.title("Company Lookalike Engine")
    st.caption(
        "Find, verify, and rank B2B lookalike companies from 1–20 seed domains."
    )
    _inject_stage_styles()

    cfg = settings.config
    models_cfg = cfg.get("models", {})
    search_cfg = cfg.get("search", {})
    crawl_cfg = cfg.get("crawl", {})
    filters_cfg = cfg.get("filters", {})
    tiers_cfg = cfg.get("tiers", {})
    cache_cfg = cfg.get("cache_days", {})
    public_mode = is_public_byok_mode()

    raw_ce = (
        ""
        if public_mode
        else (
            settings.companyenrich_api_key
            or get_app_secret("COMPANYENRICH_API_KEY")
        )
    )
    raw_ant = (
        ""
        if public_mode
        else (
            settings.anthropic_api_key
            or get_app_secret("ANTHROPIC_API_KEY")
        )
    )
    env_ce_ok = not _is_placeholder(raw_ce)
    env_ant_ok = not _is_placeholder(raw_ant)
    ce_key = raw_ce if env_ce_ok else ""
    ant_key = raw_ant if env_ant_ok else ""

    # Sidebar: Settings, History (and key inputs only if missing or PUBLIC_MODE)
    with st.sidebar:
        if app_password:
            if st.button("Log out", use_container_width=True):
                st.session_state["authenticated"] = False
                st.rerun()
            st.divider()

        if public_mode or not (env_ce_ok and env_ant_ok):
            st.header("API Keys")
            if public_mode:
                st.info("Public mode: enter your own API keys for this session.")
            else:
                st.warning("Add keys in .env/Secrets or enter them below.")
            ce_key = st.text_input(
                "CompanyEnrich API Key",
                value="" if not env_ce_ok else raw_ce,
                type="password",
            ).strip()
            ant_key = st.text_input(
                "Anthropic API Key",
                value="" if not env_ant_ok else raw_ant,
                type="password",
            ).strip()
            st.divider()

        st.header("Search & Scoring Settings")
        default_mode = str(search_cfg.get("mode", "lookalike")).strip().lower()
        if default_mode not in ("lookalike", "semantic"):
            default_mode = "lookalike"
        search_mode = st.radio(
            "Discovery mode",
            options=["lookalike", "semantic"],
            index=0 if default_mode == "lookalike" else 1,
            format_func=lambda m: (
                "Lookalike (5 credits/lead)"
                if m == "lookalike"
                else "Semantic ICP (2 credits/lead)"
            ),
            help="Lookalike matches seed domains (5 cr/lead). Semantic searches by your ICP anchor sentence (2 cr/lead).",
        )
        min_score = float(
            st.slider(
                "Min similarity (minScore)",
                min_value=0.0,
                max_value=0.95,
                value=float(search_cfg.get("min_score", 0.0) or 0.0),
                step=0.05,
                disabled=(search_mode != "lookalike"),
                help="Server-side Lookalike cutoff (0 = off). Higher values tell CompanyEnrich to drop weak matches before billing.",
            )
        )
        results_per_request = int(
            st.number_input(
                "Results per CompanyEnrich request",
                min_value=1,
                max_value=100,
                value=int(search_cfg.get("results_per_request", 20)),
            )
        )
        verify_all_fetched = st.checkbox(
            "Verify all fetched leads (recommended)",
            value=True,
            help="Verify every CompanyEnrich result so paid leads are never left unverified.",
        )
        max_verify = int(
            st.number_input(
                "Max candidates to verify with Claude",
                min_value=1,
                max_value=300,
                value=int(search_cfg.get("max_candidates_to_verify", 200)),
                disabled=verify_all_fetched,
            )
        )
        countries_raw = st.text_input(
            "Country codes (comma-separated, blank = any)",
            value=", ".join(filters_cfg.get("countries") or []),
            placeholder="US, GB, IN",
        )
        countries = [
            c.strip().upper() for c in countries_raw.split(",") if c.strip()
        ]

        col_min, col_max = st.columns(2)
        with col_min:
            min_emp_raw = st.text_input(
                "Min employees",
                value=""
                if filters_cfg.get("min_employees") is None
                else str(filters_cfg.get("min_employees")),
            ).strip()
        with col_max:
            max_emp_raw = st.text_input(
                "Max employees",
                value=""
                if filters_cfg.get("max_employees") is None
                else str(filters_cfg.get("max_employees")),
            ).strip()
        min_employees = int(min_emp_raw) if min_emp_raw.isdigit() else None
        max_employees = int(max_emp_raw) if max_emp_raw.isdigit() else None

        tier_a_min = float(
            st.slider(
                "Tier A minimum score",
                min_value=0.50,
                max_value=0.95,
                value=float(tiers_cfg.get("tier_a_min", 0.80)),
                step=0.01,
            )
        )
        tier_b_min = float(
            st.slider(
                "Tier B minimum score",
                min_value=0.30,
                max_value=0.90,
                value=float(tiers_cfg.get("tier_b_min", 0.50)),
                step=0.01,
            )
        )

        if not public_mode:
            st.divider()
            st.header("Past Runs (SQLite)")
            conn = init_db(settings.db_path)
            try:
                recent_runs = list_recent_runs(conn)
            finally:
                conn.close()

            completed_runs = [r for r in recent_runs if r["candidate_count"] > 0]
            if completed_runs:
                run_labels = {
                    r["id"]: f"Run #{r['id']} • {r['created_at'][:10]} • {r['candidate_count']} cands ({r['status']})"
                    for r in completed_runs
                }
                selected_run_id = st.selectbox(
                    "Load saved run",
                    options=list(run_labels.keys()),
                    format_func=lambda rid: run_labels[rid],
                )
                if st.button("Load Run Results", use_container_width=True):
                    conn = init_db(settings.db_path)
                    try:
                        loaded = load_run_candidates(conn, selected_run_id)
                    finally:
                        conn.close()
                    st.session_state["run_results"] = loaded
                    st.session_state["active_run_id"] = selected_run_id
                    run_meta = next(
                        (r for r in completed_runs if r["id"] == selected_run_id),
                        None,
                    )
                    st.session_state["last_credits_spent"] = (
                        run_meta["credits_used"] if run_meta else 0
                    )
                    st.session_state["last_export_path"] = None
                    st.rerun()
            else:
                st.caption("No completed runs with candidates yet.")

    seed_res: SeedLoadResult | None = st.session_state.get("seed_result")
    seed_profiles = st.session_state.get("seed_profiles")
    anchor_groups: list[AnchorGroup] | None = st.session_state.get("anchor_groups")
    run_results = st.session_state.get("run_results")

    stage_1_done = bool(seed_res is not None and seed_res.kept)
    stage_2_done = bool(stage_1_done and anchor_groups)
    stage_3_done = bool(run_results is not None)

    _render_stage_strip(
        compute_stage_statuses(
            seed_ready=stage_1_done,
            anchor_ready=stage_2_done,
            results_ready=stage_3_done,
        )
    )

    # Stage 1: Seeds & Exclusions (always unlocked)
    with st.container(border=True, key="stage_1_unlocked"):
        st.subheader("1. Seeds & Exclusions")
        input_dir = PROJECT_ROOT / "data" / "input"
        seed_files = _list_input_seed_files(input_dir)
        source_options = (
            ["Select from data/input/", "Upload CSV", "Paste / Edit Table"]
            if seed_files
            else ["Upload CSV", "Paste / Edit Table"]
        )
        mode = st.radio(
            "Seed source",
            options=source_options,
            horizontal=True,
        )

        candidate_rows: list[dict[str, Any]] = []
        selected_file_path: Path | None = None

        if mode == "Select from data/input/":
            selected_file_path = st.selectbox(
                "Seed CSV file",
                options=seed_files,
                format_func=lambda p: p.name,
            )
        elif mode == "Upload CSV":
            uploaded_seeds = st.file_uploader(
                "Upload seeds CSV (columns: company_name, domain)",
                type=["csv"],
            )
            if uploaded_seeds is not None:
                try:
                    up_df = pd.read_csv(uploaded_seeds, dtype=str, keep_default_na=False)
                    up_df.columns = [str(c).strip().lower() for c in up_df.columns]
                    if "domain" not in up_df.columns:
                        st.error("Uploaded CSV must contain a 'domain' column.")
                    else:
                        candidate_rows = up_df.to_dict(orient="records")
                except Exception as exc:
                    st.error(f"Could not read uploaded CSV: {exc}")
        else:
            starter_df = pd.DataFrame(
                [
                    {"company_name": "Gusto", "domain": "gusto.com"},
                    {"company_name": "Deel", "domain": "deel.com"},
                    {"company_name": "Rippling", "domain": "rippling.com"},
                ]
            )
            edited_seeds = st.data_editor(
                starter_df,
                num_rows="dynamic",
                use_container_width=True,
                key="manual_seeds_editor",
            )
            candidate_rows = edited_seeds.to_dict(orient="records")

        default_exclude_path = input_dir / "exclude.csv"
        default_excl_text = ""
        if default_exclude_path.exists():
            loaded_excl, _ = load_exclude_csv(default_exclude_path)
            default_excl_text = "\n".join(sorted(loaded_excl))

        with st.expander("Optional exclusions (domains to exclude)", expanded=False):
            excl_text = st.text_area(
                "One domain per line (or comma-separated)",
                value=default_excl_text,
                height=100,
            )

        if st.button("Clean & Validate Seeds (Free)", type="primary"):
            try:
                if mode == "Select from data/input/":
                    if selected_file_path is None:
                        st.error("Please select a seed CSV file.")
                        st.stop()
                    new_seed_res = load_seeds_csv(selected_file_path, max_seeds=20)
                else:
                    new_seed_res = clean_seed_rows(candidate_rows, max_seeds=20)

                if not new_seed_res.kept:
                    st.error("No valid seed domains found.")
                else:
                    st.session_state["seed_result"] = new_seed_res
                    st.session_state["exclude_domains"] = parse_exclude_domains(excl_text)
                    st.session_state["seed_profiles"] = None
                    st.session_state["anchor_groups"] = None
                    st.session_state["dry_run_summary"] = None
                    st.session_state["run_results"] = None
                    st.rerun()
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

        if seed_res is not None:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.success(
                    f"Kept {len(seed_res.kept)} valid seed(s); "
                    f"{len(st.session_state['exclude_domains'])} exclusion domain(s)."
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"company_name": s.company_name, "domain": s.domain}
                            for s in seed_res.kept
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            with c2:
                if seed_res.rejected:
                    st.warning(f"Rejected {len(seed_res.rejected)} row(s)")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"raw_value": r.raw_value, "reason": r.reason}
                                for r in seed_res.rejected
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

    # Stage 2: Profile Seeds & ICP Anchor (locked & blurred until Stage 1 done)
    stage_2_key = "stage_2_unlocked" if stage_1_done else "locked_stage_2"
    with st.container(border=True, key=stage_2_key):
        st.subheader("2. Profile Seeds & ICP Anchor")
        if not stage_1_done:
            st.caption("Complete Stage 1 (Clean & Validate Seeds) to unlock this stage.")
        card_model = str(models_cfg.get("card_writer", "claude-haiku-5-5"))
        website_cache_days = int(cache_cfg.get("website_text", 90))

        if st.button(
            "Build Seed Cards & ICP Anchor",
            disabled=not stage_1_done,
            type="primary" if (stage_1_done and not stage_2_done) else "secondary",
        ):
            if _is_placeholder(ant_key):
                st.error("Please add a valid ANTHROPIC_API_KEY in .env or the sidebar.")
            else:
                import anthropic
                from engine.profile import generate_icp_anchors
                from engine.runner import profile_seeds_parallel

                conn = init_db(settings.db_path)
                claude_client = anthropic.Anthropic(api_key=ant_key)
                max_workers = int(search_cfg.get("max_workers", 6))
                progress_bar = st.progress(0.0, text="Crawling and profiling seeds in parallel...")
                try:
                    def _seed_prog(done: int, total: int, dom: str) -> None:
                        progress_bar.progress(
                            done / max(total, 1),
                            text=f"Profiled {dom} ({done}/{total})...",
                        )

                    profiles = profile_seeds_parallel(
                        conn,
                        claude_client,
                        card_model,
                        seed_res.kept,
                        crawl_cfg=crawl_cfg,
                        website_cache_days=website_cache_days,
                        max_workers=max_workers,
                        on_progress=_seed_prog,
                    )
                    progress_bar.progress(1.0, text="Generating ICP anchor(s)...")
                    groups = generate_icp_anchors(claude_client, card_model, profiles)
                    st.session_state["seed_profiles"] = profiles
                    st.session_state["anchor_groups"] = groups
                    st.session_state["dry_run_summary"] = None
                    progress_bar.empty()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Profiling failed: {exc}")
                finally:
                    conn.close()

        if seed_profiles:
            with st.expander(f"View {len(seed_profiles)} Seed Company Cards", expanded=False):
                for sp in seed_profiles:
                    st.markdown(f"**{sp['company_name']}** (`{sp['domain']}`)")
                    st.json(sp["card"])

        edited_groups: list[AnchorGroup] = []
        if anchor_groups:
            from engine.profile import AnchorGroup

            st.markdown("**Review or edit ICP Anchor(s) before searching:**")
            for idx, grp in enumerate(anchor_groups):
                st.caption(
                    f"Group {idx + 1}: **{grp.group_name}** — Seeds: {', '.join(grp.seed_domains)}"
                )
                new_anchor = st.text_area(
                    f"Anchor {idx + 1}",
                    value=grp.anchor,
                    key=f"anchor_edit_{idx}",
                    height=80,
                    label_visibility="collapsed",
                ).strip()
                edited_groups.append(
                    AnchorGroup(
                        group_name=grp.group_name,
                        anchor=new_anchor if new_anchor else grp.anchor,
                        seed_domains=grp.seed_domains,
                    )
                )
            st.session_state["anchor_groups"] = edited_groups

    # Stage 3: Estimate Credits & Run Lookalike Search (locked & blurred until Stage 2 done)
    stage_3_key = "stage_3_unlocked" if stage_2_done else "locked_stage_3"
    with st.container(border=True, key=stage_3_key):
        st.subheader("3. Estimate Credits & Run Lookalike Search")
        if not stage_2_done:
            st.caption("Complete Stage 2 (Build Seed Cards & ICP Anchor) to unlock this stage.")
        elif not verify_all_fetched:
            expected_batches = (
                len(edited_groups)
                if search_mode == "semantic"
                else sum(
                    max(1, (len(g.seed_domains) + 9) // 10) for g in edited_groups
                )
            )
            expected_max_results = expected_batches * results_per_request
            if max_verify < expected_max_results:
                st.warning(
                    f"{expected_batches} batch(es) × {results_per_request} results = up to "
                    f"{expected_max_results} fetched leads, but 'Max candidates to verify' is {max_verify}. "
                    "Enable 'Verify all fetched leads' or raise the cap so paid leads aren't skipped."
                )
        skip_candidate_crawl = st.checkbox(
            "Fast Mode: skip crawling candidate websites when CompanyEnrich provides a summary",
            value=False,
            disabled=not stage_2_done,
            help="Faster, but slightly less nuanced if a candidate's CompanyEnrich summary is vague.",
        )
        col_dry, col_run = st.columns(2)
        requests_per_second = float(search_cfg.get("requests_per_second", 5.0))
        max_workers = int(search_cfg.get("max_workers", 6))
        exclude_domains = st.session_state.get("exclude_domains") or set()

        with col_dry:
            if st.button(
                "Dry Run (Free Estimate)",
                use_container_width=True,
                disabled=not stage_2_done,
            ):
                if _is_placeholder(ce_key):
                    st.error("Please add a valid COMPANYENRICH_API_KEY in .env or the sidebar.")
                else:
                    from engine.candidates import CompanyEnrichError, dry_run_estimate

                    try:
                        with st.spinner("Querying CompanyEnrich free count/preview..."):
                            summary = dry_run_estimate(
                                ce_key,
                                edited_groups,
                                exclude_domains,
                                results_per_request=results_per_request,
                                countries=countries,
                                min_employees=min_employees,
                                max_employees=max_employees,
                                requests_per_second=requests_per_second,
                                search_mode=search_mode,
                                min_score=min_score,
                            )
                        st.session_state["dry_run_summary"] = summary
                    except CompanyEnrichError as exc:
                        st.error(str(exc))

        with col_run:
            if st.button(
                "Find & Verify Lookalikes",
                type="primary",
                use_container_width=True,
                disabled=not stage_2_done,
            ):
                if _is_placeholder(ce_key) or _is_placeholder(ant_key):
                    st.error("Both COMPANYENRICH_API_KEY and ANTHROPIC_API_KEY are required.")
                else:
                    import anthropic
                    from engine.candidates import find_candidates
                    from engine.runner import verify_candidates_parallel
                    from engine.score import pre_score_candidates, score_and_classify

                    conn = init_db(settings.db_path)
                    claude_client = anthropic.Anthropic(api_key=ant_key)
                    judge_model = str(models_cfg.get("judge", "claude-sonnet-5-5"))
                    card_model = str(models_cfg.get("card_writer", "claude-haiku-5-5"))
                    website_cache_days = int(cache_cfg.get("website_text", 90))
                    run_id: int | None = None
                    try:
                        run_id = create_run(
                            conn,
                            seeds=[
                                {"company_name": s.company_name, "domain": s.domain}
                                for s in seed_res.kept
                            ],
                            settings_snapshot=cfg,
                        )
                        update_run(
                            conn,
                            run_id,
                            anchors=[
                                {
                                    "group_name": g.group_name,
                                    "anchor": g.anchor,
                                    "seed_domains": g.seed_domains,
                                }
                                for g in edited_groups
                            ],
                            status="anchor_approved",
                        )

                        with st.spinner("Discovering lookalikes via CompanyEnrich..."):
                            candidates, credits_spent = find_candidates(
                                ce_key,
                                edited_groups,
                                exclude_domains,
                                conn,
                                results_per_request=results_per_request,
                                countries=countries,
                                min_employees=min_employees,
                                max_employees=max_employees,
                                requests_per_second=requests_per_second,
                                search_mode=search_mode,
                                min_score=min_score,
                            )

                        if not candidates:
                            update_run(
                                conn,
                                run_id,
                                credits_used=credits_spent,
                                status="completed_empty",
                            )
                            st.warning("No candidates returned after exclusions/filters.")
                        else:
                            min_pre_score = float(search_cfg.get("min_pre_score", 0.20))
                            effective_max_verify = (
                                len(candidates) if verify_all_fetched else max_verify
                            )
                            all_cands, to_verify = pre_score_candidates(
                                candidates,
                                seed_profiles,
                                target_countries=countries,
                                min_employees=min_employees,
                                max_employees=max_employees,
                                max_to_verify=effective_max_verify,
                                min_pre_score=min_pre_score,
                            )

                            verify_bar = st.progress(0.0, text="Verifying candidates in parallel...")

                            def _verify_prog(done: int, total: int, dom: str) -> None:
                                verify_bar.progress(
                                    done / max(total, 1),
                                    text=f"Verified {dom} ({done}/{total})...",
                                )

                            verify_candidates_parallel(
                                conn,
                                claude_client,
                                card_model,
                                judge_model,
                                to_verify,
                                seed_profiles=seed_profiles,
                                groups=edited_groups,
                                crawl_cfg=crawl_cfg,
                                website_cache_days=website_cache_days,
                                max_workers=max_workers,
                                skip_crawl=skip_candidate_crawl,
                                on_progress=_verify_prog,
                            )

                            verify_bar.empty()
                            scored = score_and_classify(
                                all_cands,
                                tier_a_min=tier_a_min,
                                tier_b_min=tier_b_min,
                            )
                            for cand in scored:
                                upsert_candidate(conn, run_id, cand)

                            out_path = build_output_path(
                                settings.project_root / "data" / "output"
                            )
                            written_path, _ = export_lookalikes_csv(scored, out_path)
                            update_run(
                                conn,
                                run_id,
                                credits_used=credits_spent,
                                status="completed",
                            )
                            st.session_state["run_results"] = scored
                            st.session_state["active_run_id"] = run_id
                            st.session_state["last_credits_spent"] = credits_spent
                            st.session_state["last_export_path"] = str(written_path)
                            st.rerun()
                    except Exception as exc:
                        if run_id is not None:
                            update_run(conn, run_id, status="failed")
                        st.error(f"Run failed: {exc}")
                    finally:
                        conn.close()

        dry_summary = st.session_state.get("dry_run_summary")
        if dry_summary is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("API Batches", dry_summary.batches)
            m2.metric("Matching Companies", dry_summary.total_available)
            m3.metric("Est. Results Fetched", dry_summary.estimated_results)
            m4.metric(
                f"Est. Credits (~{dry_summary.credits_per_result}/result)",
                dry_summary.estimated_credits,
            )
            if dry_summary.preview_note:
                st.info(dry_summary.preview_note)
            if dry_summary.previews:
                st.dataframe(
                    pd.DataFrame(dry_summary.previews),
                    use_container_width=True,
                    hide_index=True,
                )

    # Stage 4: Results & Feedback Panel (locked & blurred until results exist)
    stage_4_key = "stage_4_unlocked" if stage_3_done else "locked_stage_4"
    with st.container(border=True, key=stage_4_key):
        st.subheader("4. Results, Feedback & Export")
        if not stage_3_done:
            st.caption("Complete Stage 3 (Find & Verify Lookalikes) or load a saved run to unlock results.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tier A", 0)
            m2.metric("Tier B", 0)
            m3.metric("Rejected (Saved in DB)", 0)
            m4.metric("Est. Credits", 0)
            c1, c2, c3 = st.columns(3)
            c1.button("Save Feedback to SQLite", disabled=True, use_container_width=True)
            c2.button("Download Tier A & B CSV", disabled=True, use_container_width=True)
            c3.button("Exclude Judge-Rejected", disabled=True, use_container_width=True)
        else:
            tier_a = sum(1 for c in run_results if c.get("tier") == "Tier A")
            tier_b = sum(1 for c in run_results if c.get("tier") == "Tier B")
            rejected = sum(1 for c in run_results if c.get("tier") == "Rejected")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tier A", tier_a)
            m2.metric("Tier B", tier_b)
            m3.metric("Rejected (Saved in DB)", rejected)
            m4.metric("Est. Credits", st.session_state.get("last_credits_spent", 0))

            if st.session_state.get("last_export_path"):
                st.caption(f"Saved CSV: `{st.session_state['last_export_path']}`")

            include_rejected = st.checkbox(
                "Show Rejected candidates too",
                value=False,
            )
            display_df = candidates_to_dataframe(
                run_results, include_rejected=include_rejected
            )

            if display_df.empty:
                st.info("No rows match the current tier filter.")
            else:
                edited_df = st.data_editor(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                    disabled=[col for col in EXPORT_COLUMNS if col != "feedback"],
                    column_config={
                        "feedback": st.column_config.SelectboxColumn(
                            "feedback",
                            options=["", "good", "bad"],
                            help="Mark lookalike quality as good or bad.",
                        )
                    },
                    key="results_feedback_editor",
                )

                col_save, col_dl, col_excl = st.columns(3)
                with col_save:
                    if st.button("Save Feedback to SQLite", use_container_width=True):
                        conn = init_db(settings.db_path)
                        saved_count = 0
                        active_rid = st.session_state.get("active_run_id") or 0
                        try:
                            for _, row in edited_df.iterrows():
                                lbl = str(row.get("feedback") or "").strip().lower()
                                if lbl in ("good", "bad"):
                                    save_feedback(
                                        conn,
                                        domain=str(row["domain"]),
                                        label=lbl,
                                        run_id=active_rid,
                                        source_file="streamlit_ui",
                                    )
                                    saved_count += 1
                        finally:
                            conn.close()
                        st.success(f"Saved {saved_count} feedback mark(s) to data/cache.db.")

                with col_dl:
                    export_df = candidates_to_dataframe(
                        run_results, include_rejected=False
                    )
                    feedback_map = {
                        str(r["domain"]): str(r["feedback"] or "")
                        for _, r in edited_df.iterrows()
                    }
                    if not export_df.empty:
                        export_df["feedback"] = export_df["domain"].map(
                            lambda d: feedback_map.get(str(d), "")
                        )
                    st.download_button(
                        "Download Tier A & B CSV",
                        data=export_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="lookalikes_export.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                with col_excl:
                    judge_failed = [
                        str(c["domain"])
                        for c in run_results
                        if c.get("judge_passed") == 0
                    ]
                    if st.button(
                        f"Exclude {len(judge_failed)} Judge-Rejected",
                        disabled=(len(judge_failed) == 0),
                        use_container_width=True,
                        help="Save judge-failed domains to data/input/exclude.csv so CompanyEnrich skips them on future runs.",
                    ):
                        added = append_exclusions_csv(
                            settings.project_root / "data" / "input" / "exclude.csv",
                            judge_failed,
                        )
                        st.success(f"Added {added} domain(s) to exclude.csv.")


if __name__ == "__main__":
    render_app()
