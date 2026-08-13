"""Regenerate the versioned benchmark reference results from a clean checkout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kneemechbridge.benchmarks import write_reference_results  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "reference_results.json",
        help="Reference JSON destination (default: benchmarks/reference_results.json)",
    )
    args = parser.parse_args()
    destination = write_reference_results(
        args.output,
        cases_path=ROOT / "benchmarks" / "cases.json",
    )
    print(f"Wrote deterministic benchmark reference: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
