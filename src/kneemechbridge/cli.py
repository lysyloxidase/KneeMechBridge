"""Command-line interface for reproducible KneeMechBridge workflows."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from .activities import ACTIVITY_LOADS
from .benchmarks import BenchmarkSuite, run_benchmark_suite
from .evidence import ValidationGate, validation_ladder
from .multiscale import MultiscaleKneeModel, SimulationConfig
from .parameters import MechanicalParameters
from .registry import REGISTRY_SCHEMA_VERSION, list_models
from .reproducibility import package_version
from .uncertainty import CELL_OUTPUT_COLUMNS, DEFAULT_SUMMARY_COLUMNS, monte_carlo, summarize

_COMMANDS = frozenset({"simulate", "uncertainty", "validate", "models", "benchmark"})
_DEFAULT_PARAMETERS = MechanicalParameters()


def _finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("must be finite")
    return number


def _positive_float(value: str) -> float:
    number = _finite_float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _non_negative_float(value: str) -> float:
    number = _finite_float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _unit_interval(value: str) -> float:
    number = _finite_float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must lie in [0, 1]")
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def _add_simulation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--activity", choices=sorted(ACTIVITY_LOADS), default="level_walking")
    parser.add_argument("--mass", type=_positive_float, default=75.0, help="Body mass in kg")
    parser.add_argument(
        "--loading-scale",
        type=_non_negative_float,
        default=1.0,
        help="Non-negative multiplier applied to the representative activity load",
    )
    parser.add_argument(
        "--area",
        type=_positive_float,
        default=1200.0,
        help="Effective contact area in mm^2",
    )
    parser.add_argument(
        "--thickness",
        type=_positive_float,
        default=2.2,
        help="Cartilage thickness in mm",
    )
    parser.add_argument(
        "--time",
        type=_non_negative_float,
        default=1.0,
        help="Elapsed loading time in seconds",
    )
    parser.add_argument(
        "--cartilage-modulus",
        "--cartilage-modulus-mpa",
        dest="cartilage_modulus_mpa",
        type=_positive_float,
        default=_DEFAULT_PARAMETERS.cartilage_modulus_mpa,
        help="Cartilage aggregate modulus in MPa",
    )
    parser.add_argument(
        "--permeability",
        "--cartilage-permeability-m4-ns",
        dest="cartilage_permeability_m4_ns",
        type=_positive_float,
        default=_DEFAULT_PARAMETERS.cartilage_permeability_m4_ns,
        help="Cartilage permeability in m^4/(N*s)",
    )
    parser.add_argument(
        "--fluid-fraction",
        "--cartilage-fluid-fraction",
        dest="cartilage_fluid_fraction",
        type=_unit_interval,
        default=_DEFAULT_PARAMETERS.cartilage_fluid_fraction,
        help="Cartilage fluid fraction in [0, 1]",
    )
    parser.add_argument(
        "--chondrocyte-modulus",
        "--chondrocyte-modulus-kpa",
        dest="chondrocyte_modulus_kpa",
        type=_positive_float,
        default=_DEFAULT_PARAMETERS.chondrocyte_modulus_kpa,
        help="Chondrocyte modulus in kPa (contextual unless cell transfer is enabled)",
    )
    parser.add_argument(
        "--pcm-modulus",
        "--pcm-modulus-kpa",
        dest="pcm_modulus_kpa",
        type=_positive_float,
        default=_DEFAULT_PARAMETERS.pcm_modulus_kpa,
        help="Pericellular-matrix modulus in kPa (contextual unless cell transfer is enabled)",
    )
    parser.add_argument(
        "--heuristic-cell",
        action="store_true",
        help="Enable the explicitly illustrative, uncalibrated tissue-to-cell transfer",
    )


def _add_output_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the command's full strict-JSON record to this path",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command parser without reading process-global arguments."""
    parser = argparse.ArgumentParser(
        prog="kneemechbridge",
        description="Run traceable KneeMechBridge reduced-order workflows",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Run one deterministic multiscale simulation",
        description=(
            "Run one reduced-order simulation. Without --json, output retains the legacy "
            "flat JSON plus validation and warning sections."
        ),
    )
    _add_simulation_arguments(simulate_parser)
    simulate_parser.add_argument(
        "--seed",
        type=_non_negative_int,
        help="Seed to record in reproducibility metadata (the simulation itself is deterministic)",
    )
    simulate_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable record containing outputs, validation, and warnings",
    )
    _add_output_argument(simulate_parser)
    simulate_parser.set_defaults(handler=_run_simulate)

    uncertainty_parser = subparsers.add_parser(
        "uncertainty",
        help="Run seeded Monte Carlo uncertainty propagation",
        description=(
            "Return central empirical scenario intervals under independent, uncalibrated "
            "input assumptions; these are not clinical confidence intervals."
        ),
    )
    _add_simulation_arguments(uncertainty_parser)
    uncertainty_parser.add_argument(
        "--samples",
        type=_positive_int,
        default=1000,
        help="Number of Monte Carlo samples (default: 1000)",
    )
    uncertainty_parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=42,
        help="Random seed (default: 42)",
    )
    uncertainty_parser.add_argument(
        "--area-cv",
        type=_non_negative_float,
        default=0.15,
        help="Contact-area coefficient of variation (default: 0.15)",
    )
    uncertainty_parser.add_argument(
        "--loading-scale-cv",
        type=_non_negative_float,
        default=0.10,
        help="Loading-scale coefficient of variation (default: 0.10)",
    )
    uncertainty_parser.add_argument(
        "--thickness-cv",
        type=_non_negative_float,
        default=0.10,
        help="Cartilage-thickness coefficient of variation (default: 0.10)",
    )
    _add_output_argument(uncertainty_parser)
    uncertainty_parser.set_defaults(handler=_run_uncertainty)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Display the six-stage validation ladder",
        description="Display scale-local validation status; evidence cannot jump scales.",
    )
    validate_parser.add_argument(
        "--heuristic-cell",
        action="store_true",
        help="Show statuses for an explicitly illustrative cell-transfer run",
    )
    validate_parser.add_argument("--json", action="store_true", help="Emit strict JSON")
    _add_output_argument(validate_parser)
    validate_parser.set_defaults(handler=_run_validate)

    models_parser = subparsers.add_parser(
        "models",
        help="List registered models and implementation maturity",
    )
    models_parser.add_argument("--json", action="store_true", help="Emit strict JSON")
    _add_output_argument(models_parser)
    models_parser.set_defaults(handler=_run_models)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the five reproducible scientific benchmark cases",
        description=(
            "Run the transparent cohort-level instrumented-TKR benchmark suite. The loads "
            "are not universal native-knee norms."
        ),
    )
    benchmark_parser.add_argument(
        "--cases",
        type=Path,
        help="Optional path to a compatible five-case benchmark definition",
    )
    benchmark_parser.add_argument("--json", action="store_true", help="Emit full strict JSON")
    _add_output_argument(benchmark_parser)
    benchmark_parser.set_defaults(handler=_run_benchmark)
    return parser


def _simulation_config(args: argparse.Namespace) -> SimulationConfig:
    parameters = MechanicalParameters(
        cartilage_modulus_mpa=args.cartilage_modulus_mpa,
        cartilage_permeability_m4_ns=args.cartilage_permeability_m4_ns,
        cartilage_fluid_fraction=args.cartilage_fluid_fraction,
        chondrocyte_modulus_kpa=args.chondrocyte_modulus_kpa,
        pcm_modulus_kpa=args.pcm_modulus_kpa,
    )
    return SimulationConfig(
        body_mass_kg=args.mass,
        activity=args.activity,
        loading_scale=args.loading_scale,
        contact_area_mm2=args.area,
        cartilage_thickness_mm=args.thickness,
        elapsed_loading_s=args.time,
        parameters=parameters,
        allow_heuristic_cell_transfer=args.heuristic_cell,
    )


def _strict_json(payload: object) -> str:
    return json.dumps(payload, indent=2, allow_nan=False)


def _write_json(path: Path | None, payload: object) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_strict_json(payload) + "\n", encoding="utf-8")


def _run_simulate(args: argparse.Namespace) -> None:
    config = _simulation_config(args)
    record_reproducibility = args.seed is not None or args.output is not None
    result = MultiscaleKneeModel().simulate(
        config,
        record_reproducibility=record_reproducibility,
        random_seed=args.seed,
    )
    record = result.as_record()
    _write_json(args.output, record)
    if args.json:
        print(_strict_json(record))
        return

    # Preserve the original option-first CLI output contract for existing users.
    print(_strict_json(result.as_dict()))
    print("\nValidation status:")
    print(_strict_json(result.validation_summary()))
    print("\nWarnings:")
    for warning in result.warnings:
        print(f"- {warning}")
    if result.reproducibility is not None:
        print("\nReproducibility metadata:")
        print(_strict_json(result.reproducibility.as_dict()))


def _run_uncertainty(args: argparse.Namespace) -> None:
    config = _simulation_config(args)
    samples = monte_carlo(
        config,
        n=args.samples,
        seed=args.seed,
        area_cv=args.area_cv,
        loading_scale_cv=args.loading_scale_cv,
        thickness_cv=args.thickness_cv,
    )
    columns = list(DEFAULT_SUMMARY_COLUMNS)
    if args.heuristic_cell:
        columns.extend(CELL_OUTPUT_COLUMNS)
    intervals = summarize(samples, columns=columns)
    uncertainty_metadata = samples.attrs["uncertainty"]
    nominal = MultiscaleKneeModel().simulate(config)
    payload = {
        "command": "uncertainty",
        "activity": config.activity,
        "sample_count": args.samples,
        "seed": args.seed,
        "calibrated": uncertainty_metadata["calibrated"],
        "independent_inputs": uncertainty_metadata["independent_inputs"],
        "interval_interpretation": intervals.attrs["interval_interpretation"],
        "metrics": {
            str(row.metric): {
                "q05": float(cast(float, row.q05)),
                "median": float(cast(float, row.median)),
                "q95": float(cast(float, row.q95)),
            }
            for row in intervals.itertuples(index=False)
        },
        "domain_warnings": [warning.as_dict() for warning in nominal.domain_warnings],
    }
    _write_json(args.output, payload)
    print(_strict_json(payload))


def _validation_payload(gates: Sequence[ValidationGate]) -> dict[str, object]:
    return {
        "stage_count": len(gates),
        "principle": "Validation is scale-local; evidence at one scale does not validate another.",
        "stages": [
            {
                "stage": gate.stage.value,
                "output": gate.output,
                "status": gate.status.value,
                "validation_anchor": gate.anchor,
                "anchor_evidence": gate.evidence.value,
                "model_evidence": gate.model_evidence.value,
                "qualification": gate.qualification,
            }
            for gate in gates
        ],
    }


def _run_validate(args: argparse.Namespace) -> None:
    gates = validation_ladder(cell_transfer_evaluated=args.heuristic_cell)
    payload = _validation_payload(gates)
    _write_json(args.output, payload)
    if args.json:
        print(_strict_json(payload))
        return

    print(f"Validation ladder ({len(gates)} scale-local stages)")
    print(payload["principle"])
    for index, gate in enumerate(gates, start=1):
        print(f"{index}. {gate.stage.value}: {gate.status.value} - {gate.output}")
        print(f"   Anchor: {gate.anchor}")
        print(f"   Qualification: {gate.qualification}")


def _models_payload() -> dict[str, object]:
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "models": [
            {
                "model_id": model.model_id,
                "name": model.name,
                "implementation_maturity": model.implementation_maturity,
            }
            for model in list_models()
        ],
    }


def _run_models(args: argparse.Namespace) -> None:
    payload = _models_payload()
    _write_json(args.output, payload)
    if args.json:
        print(_strict_json(payload))
        return

    models = payload["models"]
    assert isinstance(models, list)  # Internal payload invariant.
    print(f"Registered models ({len(models)})")
    print(f"{'MODEL ID':<38} {'MATURITY':<20} NAME")
    for item in models:
        assert isinstance(item, Mapping)  # Internal payload invariant.
        print(
            f"{str(item['model_id']):<38} {str(item['implementation_maturity']):<20} {item['name']}"
        )


def _print_benchmark_summary(suite: BenchmarkSuite) -> None:
    print(f"Benchmark suite ({len(suite.results)} cohort-level instrumented-TKR scenarios)")
    print("These reference inputs are not universal native-knee norms or clinical targets.")
    print(
        f"{'CASE':<20} {'FORCE (N)':>11} {'PRESSURE (MPa)':>15} "
        f"{'STRAIN':>10} {'DARCY FLUX (m/s)':>18} {'CELL':>12}"
    )
    for result in suite.results:
        nominal = result.nominal
        cell = (
            "withheld"
            if nominal.membrane_tension_mn_m is None
            else f"{nominal.membrane_tension_mn_m:.3g} mN/m"
        )
        print(
            f"{result.case.case_id:<20} {nominal.joint_force_n:>11.3f} "
            f"{nominal.nominal_contact_pressure_mpa:>15.6f} "
            f"{nominal.apparent_solid_strain:>10.6f} "
            f"{nominal.darcy_flux_m_s:>18.6e} {cell:>12}"
        )
        print(
            f"  validation(tissue)={result.validation_summary['tissue']}; "
            f"domain_warnings={len(result.domain_warnings)}"
        )


def _run_benchmark(args: argparse.Namespace) -> None:
    suite = run_benchmark_suite(args.cases)
    payload = suite.as_dict()
    _write_json(args.output, payload)
    if args.json:
        print(_strict_json(payload))
        return
    _print_benchmark_summary(suite)


def _normalized_arguments(argv: Sequence[str] | None) -> list[str]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        return ["simulate"]
    if arguments[0] in {"-h", "--help", "--version"}:
        return arguments
    if arguments[0].startswith("-"):
        return ["simulate", *arguments]
    return arguments


def main(argv: Sequence[str] | None = None) -> None:
    """Run a CLI command, accepting optional arguments for testing and embedding."""
    parser = build_parser()
    args = parser.parse_args(_normalized_arguments(argv))
    if args.command not in _COMMANDS:  # Defensive guard for embedded parser mutation.
        parser.error(f"unknown command: {args.command}")
    try:
        args.handler(args)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
