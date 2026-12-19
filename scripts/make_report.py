"""Build plots and a markdown report from one or more sequencer result CSVs.

Each CSV needs its JSON sidecar next to it (written by run_test.py); the sidecar
provides the test type and the limits.

Usage:
    python scripts/make_report.py results/line_regulation_<timestamp>.csv [more.csv ...] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from labauto.analysis import analyze_run, write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build plots and a markdown report from result CSVs.")
    parser.add_argument("csv", type=Path, nargs="+", help="result CSV(s) written by run_test.py")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where to write the plots and report (default: folder of the first CSV)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    out_dir = args.out_dir if args.out_dir is not None else args.csv[0].parent

    reports = [analyze_run(path, out_dir) for path in args.csv]
    report_path = write_report(reports, out_dir)

    print(f"Report: {report_path}")
    for report in reports:
        for unit, passed in sorted(report.verdicts.items()):
            print(f"  {report.run.test:<16} {unit}: {'PASS' if passed else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
