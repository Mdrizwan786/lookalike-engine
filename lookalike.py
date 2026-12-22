"""CLI entrypoint for the Company Lookalike Engine MVP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import anthropic
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from engine.candidates import (
    CompanyEnrichError,
    dry_run_estimate,
    find_candidates,
)
from engine.crawl import crawl_company_site
from engine.db import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_ENV_PATH,
    PROJECT_ROOT,
    ConfigError,
    create_run,
    init_db,
    load_settings,
    update_run,
    upsert_candidate,
)
from engine.export import (
    append_exclusions_csv,
    build_output_path,
    export_lookalikes_csv,
    import_feedback_csv,
)
from engine.normalize import load_exclude_csv, load_seeds_csv
from engine.profile import (
    AnchorRejectedError,
    generate_icp_anchors,
    prompt_anchor_approval,
)
from engine.runner import profile_seeds_parallel, verify_candidates_parallel
from engine.score import pre_score_candidates, score_and_classify

console = Console()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        prog="lookalike.py",
        description="Find and verify lookalike companies from 1-20 seed domains.",
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=PROJECT_ROOT / "data" / "input" / "seeds.csv",
        help="Path to seeds CSV (default: data/input/seeds.csv)",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        default=PROJECT_ROOT / "data" / "input" / "exclude.csv",
        help="Optional path to exclude CSV (default: data/input/exclude.csv)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate CompanyEnrich credits via free count/preview endpoints and exit.",
    )
    parser.add_argument(
        "--max-verify",
        type=int,
        default=None,
        help="Override search.max_candidates_to_verify from config.yaml.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive ICP anchor approval prompt.",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=None,
        help="Load good/bad feedback marks from an output CSV into data/cache.db and exit.",
    )
    parser.add_argument(
        "--auto-exclude-rejected",
        action="store_true",
        help="Append judge-rejected domains (judge_passed=0) to the exclude CSV to avoid re-paying on future runs.",
    )
    parser.add_argument(
        "--mode",
        choices=["lookalike", "semantic"],
        default=None,
        help="CompanyEnrich discovery mode: 'lookalike' (5 credits/lead) or 'semantic' (2 credits/lead).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="CompanyEnrich lookalike.minScore threshold (0.0 to 1.0) to filter weak matches server-side.",
    )
    return parser.parse_args(argv)


def _run_feedback_mode(feedback_path: Path, db_path: Path) -> int:
    conn = init_db(db_path)
    try:
        saved, skipped = import_feedback_csv(conn, feedback_path)
    finally:
        conn.close()
    console.print(
        f"[green]Feedback imported:[/green] {saved} row(s) saved to {db_path} ({skipped} unmarked/skipped)."
    )
    return 0


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the 6-stage lookalike pipeline."""
    if args.feedback is not None:
        return _run_feedback_mode(args.feedback, DEFAULT_DB_PATH)

    settings = load_settings(
        config_path=args.config,
        env_path=DEFAULT_ENV_PATH,
        db_path=DEFAULT_DB_PATH,
        require_keys=True,
    )
    cfg = settings.config
    models_cfg = cfg.get("models", {})
    search_cfg = cfg.get("search", {})
    crawl_cfg = cfg.get("crawl", {})
    filters_cfg = cfg.get("filters", {})
    tiers_cfg = cfg.get("tiers", {})
    cache_cfg = cfg.get("cache_days", {})

    card_model = str(models_cfg.get("card_writer", "claude-haiku-5-5"))
    judge_model = str(models_cfg.get("judge", "claude-sonnet-5-5"))
    results_per_request = int(search_cfg.get("results_per_request", 100))
    max_verify = (
        int(args.max_verify)
        if args.max_verify is not None
        else int(search_cfg.get("max_candidates_to_verify", 150))
    )
    requests_per_second = float(search_cfg.get("requests_per_second", 5.0))
    max_workers = int(search_cfg.get("max_workers", 6))
    min_pre_score = float(search_cfg.get("min_pre_score", 0.20))
    search_mode = (
        args.mode
        if args.mode is not None
        else str(search_cfg.get("mode", "lookalike"))
    )
    min_score = (
        args.min_score
        if args.min_score is not None
        else search_cfg.get("min_score", 0.0)
    )
    website_cache_days = int(cache_cfg.get("website_text", 90))
    countries = list(filters_cfg.get("countries") or [])
    min_employees = filters_cfg.get("min_employees")
    max_employees = filters_cfg.get("max_employees")
    tier_a_min = float(tiers_cfg.get("tier_a_min", 0.80))
    tier_b_min = float(tiers_cfg.get("tier_b_min", 0.60))

    # Stage 1: Clean seeds & exclusions
    console.print("[bold cyan]Stage 1:[/bold cyan] Cleaning seed and exclusion domains...")
    seed_result = load_seeds_csv(args.seeds, max_seeds=20)
    if seed_result.rejected:
        for rej in seed_result.rejected:
            console.print(f"  [yellow]Rejected seed[/yellow] {rej.raw_value!r}: {rej.reason}")
    if not seed_result.kept:
        console.print("[red]No valid seed domains found. Check seeds.csv.[/red]")
        return 1

    exclude_path = args.exclude if args.exclude and args.exclude.exists() else None
    exclude_domains, excl_rejected = load_exclude_csv(exclude_path)
    for rej in excl_rejected:
        console.print(f"  [yellow]Ignored exclude[/yellow] {rej.raw_value!r}: {rej.reason}")

    console.print(
        f"  Kept [bold]{len(seed_result.kept)}[/bold] valid seed(s); "
        f"loaded [bold]{len(exclude_domains)}[/bold] exclusion domain(s)."
    )

    conn = init_db(settings.db_path)
    claude_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    run_id: int | None = None

    try:
        run_id = create_run(
            conn,
            seeds=[{"company_name": s.company_name, "domain": s.domain} for s in seed_result.kept],
            settings_snapshot=cfg,
        )

        # Stage 2: Profile seeds
        console.print("\n[bold cyan]Stage 2:[/bold cyan] Reading seed websites and building company cards...")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Profiling seeds", total=len(seed_result.kept))

            def _seed_progress(done: int, total: int, dom: str) -> None:
                progress.update(
                    task,
                    completed=done,
                    description=f"Profiled {dom} ({done}/{total})",
                )

            def _seed_crawl_failed(dom: str, note: str) -> None:
                console.print(
                    f"  [yellow]Could not read website for {dom}[/yellow]"
                    + (f" ({note})" if note else "")
                )

            seed_profiles = profile_seeds_parallel(
                conn,
                claude_client,
                card_model,
                seed_result.kept,
                crawl_cfg=crawl_cfg,
                website_cache_days=website_cache_days,
                max_workers=max_workers,
                on_progress=_seed_progress,
                on_crawl_failed=_seed_crawl_failed,
                crawl_fn=crawl_company_site,
            )

        # Stage 3: ICP Anchor & human approval
        console.print("\n[bold cyan]Stage 3:[/bold cyan] Writing ICP anchor(s)...")
        groups = generate_icp_anchors(claude_client, card_model, seed_profiles)
        groups = prompt_anchor_approval(groups, console=console, auto_approve=args.yes)
        update_run(
            conn,
            run_id,
            anchors=[
                {
                    "group_name": g.group_name,
                    "anchor": g.anchor,
                    "seed_domains": g.seed_domains,
                }
                for g in groups
            ],
            status="anchor_approved",
        )

        # Dry-run branch
        if args.dry_run:
            console.print("\n[bold cyan]Dry Run:[/bold cyan] Querying free CompanyEnrich count & preview endpoints...")
            summary = dry_run_estimate(
                settings.companyenrich_api_key,
                groups,
                exclude_domains,
                results_per_request=results_per_request,
                countries=countries,
                min_employees=min_employees,
                max_employees=max_employees,
                requests_per_second=requests_per_second,
                search_mode=search_mode,
                min_score=min_score,
            )
            console.print(
                f"  Mode: [bold]{summary.search_mode}[/bold] | "
                f"Batches: [bold]{summary.batches}[/bold] | "
                f"Matching companies available: [bold]{summary.total_available}[/bold] | "
                f"Estimated results fetched: [bold]{summary.estimated_results}[/bold] | "
                f"Estimated credits (~{summary.credits_per_result}/result): [bold yellow]{summary.estimated_credits}[/bold yellow]"
            )
            if summary.preview_note:
                console.print(f"  [yellow]{summary.preview_note}[/yellow]")
            if summary.previews:
                table = Table(title="Preview Sample (free)")
                table.add_column("Company")
                table.add_column("Domain")
                table.add_column("Country")
                table.add_column("Employees")
                table.add_column("Industry")
                for prev in summary.previews[:10]:
                    table.add_row(
                        str(prev["name"]),
                        str(prev["domain"]),
                        str(prev["country"]),
                        str(prev["employees"]),
                        str(prev["industry"]),
                    )
                console.print(table)
            update_run(conn, run_id, credits_used=0, status="dry_run_complete")
            return 0

        # Stage 4: Find candidates
        console.print("\n[bold cyan]Stage 4:[/bold cyan] Discovering lookalike candidates via CompanyEnrich...")
        candidates, credits_spent = find_candidates(
            settings.companyenrich_api_key,
            groups,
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
        console.print(
            f"  Found [bold]{len(candidates)}[/bold] unique candidate(s) (est. {credits_spent} CompanyEnrich credits)."
        )
        if not candidates:
            console.print("[yellow]No candidates returned after exclusions/filters.[/yellow]")
            update_run(conn, run_id, credits_used=credits_spent, status="completed_empty")
            return 0

        # Pre-score before expensive Claude verification
        all_candidates, to_verify = pre_score_candidates(
            candidates,
            seed_profiles,
            target_countries=countries,
            min_employees=min_employees,
            max_employees=max_employees,
            max_to_verify=max_verify,
            min_pre_score=min_pre_score,
        )
        skipped_low_pre = len(all_candidates) - len(to_verify)
        console.print(
            f"  Pre-scored all {len(all_candidates)} candidate(s); verifying [bold]{len(to_verify)}[/bold] with Claude"
            + (
                f" ([yellow]{skipped_low_pre} skipped by max_verify/min_pre_score[/yellow])."
                if skipped_low_pre
                else "."
            )
        )

        # Stage 5: Verify top candidates with Claude
        console.print("\n[bold cyan]Stage 5:[/bold cyan] Verifying top candidates against ICP anchor...")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Verifying candidates", total=len(to_verify))

            def _verify_progress(done: int, total: int, dom: str) -> None:
                progress.update(
                    task,
                    completed=done,
                    description=f"Verified {dom} ({done}/{total})",
                )

            verify_candidates_parallel(
                conn,
                claude_client,
                card_model,
                judge_model,
                to_verify,
                seed_profiles=seed_profiles,
                groups=groups,
                crawl_cfg=crawl_cfg,
                website_cache_days=website_cache_days,
                max_workers=max_workers,
                on_progress=_verify_progress,
                crawl_fn=crawl_company_site,
            )

        # Stage 6: Final score, save to SQLite, export CSV
        console.print("\n[bold cyan]Stage 6:[/bold cyan] Scoring and exporting results...")
        scored_all = score_and_classify(
            all_candidates,
            tier_a_min=tier_a_min,
            tier_b_min=tier_b_min,
        )
        for cand in scored_all:
            upsert_candidate(conn, run_id, cand)

        output_path = build_output_path(settings.project_root / "data" / "output")
        written_path, exported_count = export_lookalikes_csv(scored_all, output_path)

        tier_a_count = sum(1 for c in scored_all if c["tier"] == "Tier A")
        tier_b_count = sum(1 for c in scored_all if c["tier"] == "Tier B")
        rejected_count = sum(1 for c in scored_all if c["tier"] == "Rejected")

        update_run(conn, run_id, credits_used=credits_spent, status="completed")

        console.print(
            f"\n[bold green]Done![/bold green] Tier A: [bold]{tier_a_count}[/bold] | "
            f"Tier B: [bold]{tier_b_count}[/bold] | Rejected (saved in DB): [bold]{rejected_count}[/bold]"
        )
        console.print(f"Exported {exported_count} row(s) to: [bold]{written_path}[/bold]")
        if args.auto_exclude_rejected:
            judge_failed_domains = [
                c["domain"] for c in scored_all if c.get("judge_passed") == 0
            ]
            target_excl = args.exclude or (settings.project_root / "data" / "input" / "exclude.csv")
            added_excl = append_exclusions_csv(target_excl, judge_failed_domains)
            console.print(
                f"Auto-excluded {added_excl} judge-rejected domain(s) into {target_excl}."
            )
        return 0

    except AnchorRejectedError as exc:
        if run_id is not None:
            update_run(conn, run_id, status="stopped_by_user")
        console.print(f"[yellow]{exc}[/yellow]")
        return 0
    except (ConfigError, CompanyEnrichError, FileNotFoundError, ValueError) as exc:
        if run_id is not None:
            update_run(conn, run_id, status="failed")
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        return run_pipeline(args)
    except ConfigError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
