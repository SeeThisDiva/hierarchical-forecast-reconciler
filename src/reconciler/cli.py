"""Command-line interface for hierarchical-forecast-reconciler."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence

from reconciler.config import load_config
from reconciler.pipeline import run_full_pipeline, run_profile_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reconciler",
        description="Probabilistic hierarchical time-series reconciliation engine.",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reproduce", help="Run full Phases 1-8 pipeline and generate charts.")
    sub.add_parser("profile", help="Run latency, peak RAM, and cond(W) scaling benchmarks.")
    sub.add_parser("validate", help="Validate configuration file and environment imports.")
    sub.add_parser("stress", help="Run extreme adversarial stress test script.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "validate":
        print(
            json.dumps(
                {
                    "status": "ok",
                    "seed": cfg.seed,
                    "horizon": cfg.forecasting.horizon,
                    "critical_fractile": round(cfg.newsvendor_cost_usd.critical_fractile, 6),
                    "max_ram_gb": cfg.profiling.max_ram_gb,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "profile":
        res = run_profile_suite(cfg)
        print(json.dumps(res, indent=2, default=str))
        return 0

    if args.command == "reproduce":
        summary = run_full_pipeline(cfg)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "total_pipeline_seconds": summary["total_pipeline_seconds"],
                    "figures": summary["figures"],
                    "all_nixtla_checks_passed": summary["phase3_nixtla_parity"][
                        "all_nixtla_checks_passed"
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "stress":
        proc = subprocess.run([sys.executable, "scripts/stress_test.py"], check=False)
        return int(proc.returncode)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
