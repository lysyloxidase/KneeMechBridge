"""Reproduce one deterministic end-to-end KneeMechBridge experiment.

Run from the repository root after installing the package in editable mode::

    python examples/reproduce_multiscale_case.py

The deep-knee-bend benchmark is selected because it is the benchmark suite's
single explicitly enabled heuristic tissue-to-cell sensitivity case.  The
result is a reduced-order research demonstration, not a patient-specific or
clinically calibrated prediction.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kneemechbridge.benchmarks import DEFAULT_CASES_PATH, BenchmarkCase, load_benchmark_cases
from kneemechbridge.multiscale import MultiscaleKneeModel, SimulationResult
from kneemechbridge.uncertainty import (
    CELL_OUTPUT_COLUMNS,
    DEFAULT_SUMMARY_COLUMNS,
    monte_carlo,
    summarize,
)

DEFAULT_OUTPUT_DIR = Path("outputs/reproducible_case")
DEFAULT_SEED = 20260811
DEFAULT_SAMPLE_COUNT = 512
FLAGSHIP_CASE_ID = "deep_knee_bend"
REPORT_SCHEMA_VERSION = "1.0.0"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _json_safe(value: Any) -> Any:
    """Convert the report to strict JSON values and reject non-finite numbers."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("experiment report contains a non-finite number")
        return number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"unsupported experiment-report value: {type(value).__name__}")


def _flagship_case(cases_path: Path) -> BenchmarkCase:
    cases = load_benchmark_cases(cases_path)
    case = next((item for item in cases if item.case_id == FLAGSHIP_CASE_ID), None)
    if case is None:
        raise RuntimeError(f"benchmark cases do not define {FLAGSHIP_CASE_ID!r}")
    if not case.config.allow_heuristic_cell_transfer:
        raise RuntimeError("flagship benchmark must explicitly enable heuristic cell transfer")
    return case


def _summary_records(summary: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "metric": str(row.metric),
            "q05": float(row.q05),
            "median": float(row.median),
            "q95": float(row.q95),
        }
        for row in summary.itertuples(index=False)
    ]


def _scientific_report(
    case: BenchmarkCase,
    result: SimulationResult,
    summary: pd.DataFrame,
    *,
    seed: int,
    sample_count: int,
) -> dict[str, Any]:
    uncertainty_metadata = summary.attrs.get("uncertainty", {})
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "experiment": "flagship_multiscale_case",
        "scientific_scope": (
            "Reduced-order computational representation driven by a representative "
            "cohort-level instrumented TKR load; not a universal native-knee norm, "
            "patient-specific model, or clinically calibrated prediction."
        ),
        "benchmark_case": case.as_dict(),
        "numerical_protocol": {
            "random_seed": seed,
            "monte_carlo_sample_count": sample_count,
            "numerically_reproducible": True,
            "timestamp_note": (
                "The execution timestamp records when a run occurred and is expected to "
                "differ; seeded numerical outputs are reproducible in a fixed environment."
            ),
        },
        "simulation": result.as_record(),
        "uncertainty": {
            "metadata": uncertainty_metadata,
            "summary": _summary_records(summary),
            "interval_interpretation": summary.attrs["interval_interpretation"],
        },
        "validation_summary": result.validation_summary(),
        "scientific_boundaries": {
            "cell_transfer": case.cell_transfer_note,
            "turnover": result.turnover.reason,
            "uncertainty": uncertainty_metadata.get("interval_interpretation"),
        },
        "artifacts": {
            "simulation_record": "simulation_result.json",
            "nominal_outputs": "nominal_outputs.csv",
            "uncertainty_samples": "uncertainty_samples.csv",
            "uncertainty_summary": "uncertainty_summary.csv",
            "experiment_report": "experiment_report.json",
            "plain_text_report": "scientific_report.txt",
        },
    }
    return _json_safe(report)


def _format_report(
    case: BenchmarkCase,
    result: SimulationResult,
    summary: pd.DataFrame,
    *,
    seed: int,
    sample_count: int,
    output_dir: Path,
) -> str:
    by_metric = summary.set_index("metric")

    def interval(metric: str, unit: str) -> str:
        row = by_metric.loc[metric]
        return (
            f"{row['median']:.4g} {unit} "
            f"(central 90% scenario interval {row['q05']:.4g}–{row['q95']:.4g})"
        )

    validation = ", ".join(
        f"{stage}={status}" for stage, status in result.validation_summary().items()
    )
    warning_codes = ", ".join(warning.code for warning in result.domain_warnings)
    lines = [
        "KneeMechBridge flagship reproducible experiment",
        f"Case: {case.label} [{case.case_id}]",
        f"Protocol: seed={seed}; Monte Carlo samples={sample_count}",
        "",
        f"Whole joint: force = {result.contact_force_n:.4g} N",
        (
            "Tissue: nominal pressure = "
            f"{result.mean_contact_pressure_mpa:.4g} MPa; apparent solid strain = "
            f"{result.apparent_solid_strain:.4g}; Darcy flux = {result.darcy_flux_m_s:.4g} m/s"
        ),
        (
            "Cell (explicit heuristic): membrane tension = "
            f"{result.membrane_tension_mn_m:.4g} mN/m; PIEZO open probability = "
            f"{result.piezo_open_probability:.4g}; TRPV4 open probability = "
            f"{result.trpv4_open_probability:.4g}"
        ),
        "",
        "Selected uncertainty summaries:",
        f"  joint force: {interval('contact_force_n', 'N')}",
        f"  nominal pressure: {interval('mean_contact_pressure_mpa', 'MPa')}",
        f"  apparent solid strain: {interval('apparent_solid_strain', 'dimensionless')}",
        f"  membrane tension: {interval('membrane_tension_mn_m', 'mN/m')}",
        "",
        f"Validation: {validation}",
        f"Domain-warning codes: {warning_codes}",
        (
            "Qualification: the TKR input is cohort-level; cell transfer is heuristic and "
            "uncalibrated; turnover is withheld. Intervals are uncalibrated scenario spreads, "
            "not clinical confidence intervals."
        ),
        f"Artifacts: {output_dir.resolve()}",
    ]
    return "\n".join(lines) + "\n"


def run_experiment(
    *,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    cases_path: Path = DEFAULT_CASES_PATH,
) -> dict[str, Path]:
    """Run the flagship case and return all written artifact paths."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")

    case = _flagship_case(cases_path)
    result = MultiscaleKneeModel().simulate(
        case.config,
        record_reproducibility=True,
        random_seed=seed,
    )
    samples = monte_carlo(case.config, n=sample_count, seed=seed)
    summary = summarize(samples, columns=[*DEFAULT_SUMMARY_COLUMNS, *CELL_OUTPUT_COLUMNS])

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "simulation_record": destination / "simulation_result.json",
        "nominal_outputs": destination / "nominal_outputs.csv",
        "uncertainty_samples": destination / "uncertainty_samples.csv",
        "uncertainty_summary": destination / "uncertainty_summary.csv",
        "experiment_report": destination / "experiment_report.json",
        "plain_text_report": destination / "scientific_report.txt",
    }

    result.save_json(paths["simulation_record"])
    pd.DataFrame([result.as_dict()]).to_csv(paths["nominal_outputs"], index=False)
    samples.to_csv(paths["uncertainty_samples"], index=False)
    summary.to_csv(paths["uncertainty_summary"], index=False)

    report = _scientific_report(
        case,
        result,
        summary,
        seed=seed,
        sample_count=sample_count,
    )
    paths["experiment_report"].write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    text_report = _format_report(
        case,
        result,
        summary,
        seed=seed,
        sample_count=sample_count,
        output_dir=destination,
    )
    paths["plain_text_report"].write_text(text_report, encoding="utf-8")
    print(text_report, end="")
    return {name: path.resolve() for name, path in paths.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the deterministic deep-knee-bend multiscale sensitivity case and "
            "write strict JSON plus CSV artifacts."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"artifact directory (default: {DEFAULT_OUTPUT_DIR.as_posix()})",
    )
    parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=DEFAULT_SEED,
        help=f"Monte Carlo seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--samples",
        type=_positive_int,
        default=DEFAULT_SAMPLE_COUNT,
        help=f"Monte Carlo sample count (default: {DEFAULT_SAMPLE_COUNT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_experiment(output_dir=args.output_dir, seed=args.seed, sample_count=args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
