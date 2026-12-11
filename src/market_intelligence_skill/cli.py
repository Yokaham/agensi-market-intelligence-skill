"""CLI entry point for Market Intelligence Analyst."""

import argparse
import sys
from collections.abc import Sequence

from market_intelligence_skill.orchestrator import research
from market_intelligence_skill.report_builder import render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="market-intel",
        description="Evidence-first Market Intelligence Analyst research engine.",
    )
    parser.add_argument("subject", help="Company, industry, asset, or policy topic to research.")
    parser.add_argument(
        "-q",
        "--question",
        default="Provide an evidence-based market intelligence assessment.",
        help="Specific research question to investigate.",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="Optional UTC ISO-8601 cutoff timestamp (e.g. 2026-12-11T00:00:00Z).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Lookback window in days for non-filing news (defaults to config max_source_age_days).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum items requested per provider query (defaults to config limit_per_provider).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to YAML configuration file.",
    )
    parser.add_argument(
        "--cik",
        default=None,
        help="Optional SEC CIK override for US-listed companies.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--sec-user-agent",
        default="AgensiMarketIntelligenceSkill/0.2 (research@example.com)",
        help="Descriptive User-Agent with contact email required by SEC EDGAR.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    extra = {"cik": args.cik} if args.cik else None
    try:
        report = research(
            subject=args.subject,
            question=args.question,
            as_of=args.as_of,
            lookback_days=args.lookback_days,
            limit_per_provider=args.limit,
            extra=extra,
            config_path=args.config,
            sec_user_agent=args.sec_user_agent,
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2
    if args.format == "json":
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(render_markdown(report) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
