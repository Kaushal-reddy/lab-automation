"""Run a bench test from a YAML config.

Usage:
    python scripts/run_test.py configs/line_regulation.yaml [--results-dir results] [-v]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from labauto.sequencer import RunAborted, run_test  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a bench test from a YAML config.")
    parser.add_argument("config", type=Path, help="test config, e.g. configs/line_regulation.yaml")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="where to write the CSV and JSON (default: <repo>/results)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log every SCPI command (DEBUG)")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    try:
        result = run_test(args.config, args.results_dir)
    except RunAborted as exc:
        logging.getLogger("run_test").error("%s (partial data and JSON sidecar were kept)", exc)
        return 1

    print(f"CSV:  {result.csv_path}")
    print(f"JSON: {result.json_path}")
    print(f"Rows: {result.rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
