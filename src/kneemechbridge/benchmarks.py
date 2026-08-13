"""Reproducible scientific benchmarks for the reduced-order knee model.

The benchmark inputs are transparent scenarios built from cohort-level
instrumented total-knee-replacement (TKR) load multipliers.  They are regression
fixtures for the software, not native-knee norms or clinical validation cases.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, SupportsFloat, SupportsIndex, TypedDict, cast

import numpy as np

from .activities import ACTIVITY_LOADS
from .multiscale import (
    MembraneTransferConfig,
    MultiscaleKneeModel,
    SimulationConfig,
)
from .parameters import MechanicalParameters
from .uncertainty import monte_carlo

BENCHMARK_SCHEMA_VERSION = "1.0.0"
REQUIRED_SCENARIOS = (
    "two_leg_stance",
    "level_walking",
    "stair_ascent",
    "stair_descent",
    "deep_knee_bend",
)
_REPOSITORY_CASES_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "cases.json"
_PACKAGED_CASES_PATH = Path(__file__).with_name("benchmark_cases.json")
DEFAULT_CASES_PATH = (
    _REPOSITORY_CASES_PATH if _REPOSITORY_CASES_PATH.is_file() else _PACKAGED_CASES_PATH
)

INTERVAL_INTERPRETATION = (
    "Central 90% empirical scenario interval under independent, uncalibrated input "
    "assumptions; not a clinical confidence or credible interval."
)

# Tolerances are deliberately much smaller than parameter or Monte Carlo uncertainty.
# They permit inconsequential floating-point/library differences while detecting model
# or benchmark-input drift.  Absolute floors protect quantities close to zero.
REFERENCE_TOLERANCES: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "joint_force_n": MappingProxyType({"relative": 1e-9, "absolute": 1e-6}),
        "nominal_contact_pressure_mpa": MappingProxyType({"relative": 1e-9, "absolute": 1e-9}),
        "fluid_pressure_mpa": MappingProxyType({"relative": 1e-9, "absolute": 1e-9}),
        "nominal_solid_stress_mpa": MappingProxyType({"relative": 1e-9, "absolute": 1e-9}),
        "apparent_solid_strain": MappingProxyType({"relative": 1e-9, "absolute": 1e-10}),
        "darcy_flux_m_s": MappingProxyType({"relative": 1e-8, "absolute": 1e-16}),
        "membrane_tension_mn_m": MappingProxyType({"relative": 1e-9, "absolute": 1e-9}),
        "piezo_open_probability": MappingProxyType({"relative": 1e-9, "absolute": 1e-10}),
        "trpv4_open_probability": MappingProxyType({"relative": 1e-9, "absolute": 1e-10}),
    }
)

_FRAME_COLUMNS = {
    "joint_force_n": "contact_force_n",
    "nominal_contact_pressure_mpa": "mean_contact_pressure_mpa",
    "fluid_pressure_mpa": "fluid_pressure_mpa",
    "nominal_solid_stress_mpa": "solid_stress_mpa",
    "apparent_solid_strain": "apparent_solid_strain",
    "darcy_flux_m_s": "darcy_flux_m_s",
    "membrane_tension_mn_m": "membrane_tension_mn_m",
    "piezo_open_probability": "piezo_open_probability",
    "trpv4_open_probability": "trpv4_open_probability",
}


class _UncertaintySettings(TypedDict):
    sample_count: int
    seed: int
    area_cv: float
    loading_scale_cv: float
    thickness_cv: float


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        # JSON decoding types values as ``object``; float performs the actual
        # runtime protocol check and the exception below preserves the schema error.
        number = float(cast(str | SupportsFloat | SupportsIndex, value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _mapping(name: str, value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _json_safe(value: object) -> object:
    """Recursively convert supported benchmark values to strict JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("benchmark output contains a non-finite number")
        return number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"unsupported benchmark JSON value: {type(value).__name__}")


@dataclass(frozen=True)
class MetricInterval:
    """Central empirical interval for one output metric."""

    q05: float
    median: float
    q95: float

    def __post_init__(self) -> None:
        values = (self.q05, self.median, self.q95)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("interval values must be finite")
        if not self.q05 <= self.median <= self.q95:
            raise ValueError("interval values must satisfy q05 <= median <= q95")

    def as_dict(self) -> dict[str, float]:
        return {"q05": self.q05, "median": self.median, "q95": self.q95}


@dataclass(frozen=True)
class UncertaintyInterval:
    """Seeded central scenario intervals and their interpretation."""

    seed: int
    sample_count: int
    quantiles: tuple[float, float]
    interpretation: str
    metrics: Mapping[str, MetricInterval]

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.sample_count, bool) or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")
        low, high = self.quantiles
        if not 0 <= low < high <= 1:
            raise ValueError("quantiles must be ordered probabilities in [0, 1]")
        if not self.interpretation:
            raise ValueError("interval interpretation must be non-empty")
        if not self.metrics:
            raise ValueError("at least one interval metric is required")

    def as_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "sample_count": self.sample_count,
            "quantiles": list(self.quantiles),
            "interpretation": self.interpretation,
            "metrics": {name: interval.as_dict() for name, interval in self.metrics.items()},
        }


@dataclass(frozen=True)
class BenchmarkOutputs:
    """Nominal outputs from one deterministic benchmark simulation."""

    joint_force_n: float
    nominal_contact_pressure_mpa: float
    fluid_pressure_mpa: float
    nominal_solid_stress_mpa: float
    apparent_solid_strain: float
    darcy_flux_m_s: float
    membrane_tension_mn_m: float | None
    piezo_open_probability: float | None
    trpv4_open_probability: float | None

    def __post_init__(self) -> None:
        values = (
            self.joint_force_n,
            self.nominal_contact_pressure_mpa,
            self.fluid_pressure_mpa,
            self.nominal_solid_stress_mpa,
            self.apparent_solid_strain,
            self.darcy_flux_m_s,
            self.membrane_tension_mn_m,
            self.piezo_open_probability,
            self.trpv4_open_probability,
        )
        if any(value is not None and not math.isfinite(value) for value in values):
            raise ValueError("nominal benchmark outputs must be finite or unavailable")

    def as_dict(self) -> dict[str, float | None]:
        return {
            "joint_force_n": self.joint_force_n,
            "nominal_contact_pressure_mpa": self.nominal_contact_pressure_mpa,
            "fluid_pressure_mpa": self.fluid_pressure_mpa,
            "nominal_solid_stress_mpa": self.nominal_solid_stress_mpa,
            "apparent_solid_strain": self.apparent_solid_strain,
            "darcy_flux_m_s": self.darcy_flux_m_s,
            "membrane_tension_mn_m": self.membrane_tension_mn_m,
            "piezo_open_probability": self.piezo_open_probability,
            "trpv4_open_probability": self.trpv4_open_probability,
        }


@dataclass(frozen=True)
class BenchmarkCase:
    """A named, fully materialized simulation configuration."""

    case_id: str
    label: str
    config: SimulationConfig
    cell_transfer_note: str

    def __post_init__(self) -> None:
        if not self.case_id or not self.label:
            raise ValueError("benchmark case id and label must be non-empty")
        if self.config.activity != self.case_id:
            raise ValueError("benchmark case id must match its activity")
        if not self.cell_transfer_note:
            raise ValueError("cell-transfer classification must be explicit")

    def as_dict(self) -> dict[str, object]:
        config = self.config
        parameters = config.parameters
        transfer = config.membrane_transfer
        activity = ACTIVITY_LOADS[config.activity]
        return {
            "case_id": self.case_id,
            "label": self.label,
            "activity_reference": {
                "body_weight_multiplier": activity.body_weight_multiplier,
                "population": activity.population,
                "provenance": activity.provenance,
                "reference_id": activity.reference_id,
                "doi": activity.source_doi,
                "source_url": activity.source_url,
                "uncertainty": activity.uncertainty,
            },
            "simulation_config": {
                "body_mass_kg": config.body_mass_kg,
                "activity": config.activity,
                "loading_scale": config.loading_scale,
                "contact_area_mm2": config.contact_area_mm2,
                "cartilage_thickness_mm": config.cartilage_thickness_mm,
                "elapsed_loading_s": config.elapsed_loading_s,
                "allow_heuristic_cell_transfer": config.allow_heuristic_cell_transfer,
                "mechanical_parameters": {
                    "cartilage_modulus_mpa": parameters.cartilage_modulus_mpa,
                    "cartilage_permeability_m4_ns": (parameters.cartilage_permeability_m4_ns),
                    "cartilage_fluid_fraction": parameters.cartilage_fluid_fraction,
                    "chondrocyte_modulus_kpa": parameters.chondrocyte_modulus_kpa,
                    "pcm_modulus_kpa": parameters.pcm_modulus_kpa,
                },
                "membrane_transfer": {
                    "cell_radius_um": transfer.cell_radius_um,
                    "coupling_fraction": transfer.coupling_fraction,
                    "piezo_gamma50_mn_m": transfer.piezo_gamma50_mn_m,
                    "piezo_slope_mn_m": transfer.piezo_slope_mn_m,
                    "trpv4_gamma50_mn_m": transfer.trpv4_gamma50_mn_m,
                    "trpv4_slope_mn_m": transfer.trpv4_slope_mn_m,
                },
            },
            "cell_transfer_note": self.cell_transfer_note,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Nominal and uncertainty outputs with scientific qualifications."""

    case: BenchmarkCase
    nominal: BenchmarkOutputs
    uncertainty_interval: UncertaintyInterval
    validation_summary: Mapping[str, str]
    domain_warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            **self.case.as_dict(),
            "nominal": self.nominal.as_dict(),
            "uncertainty_interval": self.uncertainty_interval.as_dict(),
            "validation_summary": dict(self.validation_summary),
            "domain_warnings": list(self.domain_warnings),
        }


@dataclass(frozen=True)
class BenchmarkSuite:
    """Complete five-case benchmark suite."""

    schema_version: str
    context: str
    cases_source: str
    common_random_numbers: bool
    results: tuple[BenchmarkResult, ...]

    def __post_init__(self) -> None:
        ids = tuple(result.case.case_id for result in self.results)
        if ids != REQUIRED_SCENARIOS:
            raise ValueError(f"benchmark scenarios must be exactly {REQUIRED_SCENARIOS}")

    def as_dict(self) -> dict[str, object]:
        document = {
            "schema_version": self.schema_version,
            "scientific_context": self.context,
            "cases_source": self.cases_source,
            "common_random_numbers": self.common_random_numbers,
            "results": [result.as_dict() for result in self.results],
        }
        return _json_safe(document)  # type: ignore[return-value]

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize without allowing JavaScript NaN or infinity extensions."""
        return json.dumps(self.as_dict(), indent=indent, allow_nan=False) + "\n"


def _load_document(path: Path) -> Mapping[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid benchmark case JSON in {path}: {exc}") from exc
    return _mapping("benchmark case document", document)


def _parse_common_config(document: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    common = _mapping("common_config", document.get("common_config"))
    parameters = _mapping(
        "common_config.mechanical_parameters", common.get("mechanical_parameters")
    )
    transfer = _mapping("common_config.membrane_transfer", common.get("membrane_transfer"))
    config_values = {
        "body_mass_kg": _finite("body_mass_kg", common.get("body_mass_kg")),
        "loading_scale": _finite("loading_scale", common.get("loading_scale")),
        "contact_area_mm2": _finite("contact_area_mm2", common.get("contact_area_mm2")),
        "cartilage_thickness_mm": _finite(
            "cartilage_thickness_mm", common.get("cartilage_thickness_mm")
        ),
        "elapsed_loading_s": _finite("elapsed_loading_s", common.get("elapsed_loading_s")),
        "parameters": MechanicalParameters(
            cartilage_modulus_mpa=_finite(
                "cartilage_modulus_mpa", parameters.get("cartilage_modulus_mpa")
            ),
            cartilage_permeability_m4_ns=_finite(
                "cartilage_permeability_m4_ns",
                parameters.get("cartilage_permeability_m4_ns"),
            ),
            cartilage_fluid_fraction=_finite(
                "cartilage_fluid_fraction", parameters.get("cartilage_fluid_fraction")
            ),
            chondrocyte_modulus_kpa=_finite(
                "chondrocyte_modulus_kpa", parameters.get("chondrocyte_modulus_kpa")
            ),
            pcm_modulus_kpa=_finite("pcm_modulus_kpa", parameters.get("pcm_modulus_kpa")),
        ),
        "membrane_transfer": MembraneTransferConfig(
            cell_radius_um=_finite("cell_radius_um", transfer.get("cell_radius_um")),
            coupling_fraction=_finite("coupling_fraction", transfer.get("coupling_fraction")),
            piezo_gamma50_mn_m=_finite("piezo_gamma50_mn_m", transfer.get("piezo_gamma50_mn_m")),
            piezo_slope_mn_m=_finite("piezo_slope_mn_m", transfer.get("piezo_slope_mn_m")),
            trpv4_gamma50_mn_m=_finite("trpv4_gamma50_mn_m", transfer.get("trpv4_gamma50_mn_m")),
            trpv4_slope_mn_m=_finite("trpv4_slope_mn_m", transfer.get("trpv4_slope_mn_m")),
        ),
    }
    uncertainty = _mapping("uncertainty", document.get("uncertainty"))
    return config_values, dict(uncertainty)


def load_benchmark_cases(path: str | Path | None = None) -> tuple[BenchmarkCase, ...]:
    """Load and validate the five transparent benchmark cases."""
    source = DEFAULT_CASES_PATH if path is None else Path(path)
    document = _load_document(source)
    if document.get("schema_version") != BENCHMARK_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported benchmark schema version: {document.get('schema_version')!r}"
        )
    common, _ = _parse_common_config(document)
    raw_cases = document.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("cases must be a JSON array")

    cases: list[BenchmarkCase] = []
    for item in raw_cases:
        entry = _mapping("case", item)
        case_id = entry.get("id")
        label = entry.get("label")
        note = entry.get("cell_transfer_note")
        enabled = entry.get("allow_heuristic_cell_transfer")
        if not isinstance(case_id, str) or not isinstance(label, str) or not isinstance(note, str):
            raise ValueError("case id, label and cell_transfer_note must be strings")
        if not isinstance(enabled, bool):
            raise ValueError("allow_heuristic_cell_transfer must be boolean")
        if case_id not in ACTIVITY_LOADS:
            raise ValueError(f"unknown ACTIVITY_LOADS scenario: {case_id}")
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                label=label,
                config=SimulationConfig(
                    activity=case_id,
                    allow_heuristic_cell_transfer=enabled,
                    **common,
                ),
                cell_transfer_note=note,
            )
        )
    ids = tuple(case.case_id for case in cases)
    if ids != REQUIRED_SCENARIOS:
        raise ValueError(f"benchmark scenarios must be exactly {REQUIRED_SCENARIOS}")
    if sum(case.config.allow_heuristic_cell_transfer for case in cases) != 1:
        raise ValueError("exactly one case must explicitly enable heuristic cell transfer")
    return tuple(cases)


def _uncertainty_settings(path: Path) -> _UncertaintySettings:
    _, raw = _parse_common_config(_load_document(path))
    sample_count = raw.get("sample_count")
    seed = raw.get("seed")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("uncertainty.sample_count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("uncertainty.seed must be a non-negative integer")
    return {
        "sample_count": sample_count,
        "seed": seed,
        "area_cv": _finite("uncertainty.area_cv", raw.get("area_cv")),
        "loading_scale_cv": _finite("uncertainty.loading_scale_cv", raw.get("loading_scale_cv")),
        "thickness_cv": _finite("uncertainty.thickness_cv", raw.get("thickness_cv")),
    }


def _nominal_outputs(result: Any) -> BenchmarkOutputs:
    return BenchmarkOutputs(
        joint_force_n=result.contact_force_n,
        nominal_contact_pressure_mpa=result.mean_contact_pressure_mpa,
        fluid_pressure_mpa=result.fluid_pressure_mpa,
        nominal_solid_stress_mpa=result.solid_stress_mpa,
        apparent_solid_strain=result.apparent_solid_strain,
        darcy_flux_m_s=result.darcy_flux_m_s,
        membrane_tension_mn_m=result.membrane_tension_mn_m,
        piezo_open_probability=result.piezo_open_probability,
        trpv4_open_probability=result.trpv4_open_probability,
    )


def run_benchmark_case(
    case: BenchmarkCase,
    *,
    sample_count: int,
    seed: int,
    area_cv: float,
    loading_scale_cv: float,
    thickness_cv: float,
) -> BenchmarkResult:
    """Run one nominal simulation and its deterministic uncertainty ensemble."""
    nominal_result = MultiscaleKneeModel().simulate(case.config)
    nominal = _nominal_outputs(nominal_result)
    samples = monte_carlo(
        case.config,
        n=sample_count,
        seed=seed,
        area_cv=area_cv,
        loading_scale_cv=loading_scale_cv,
        thickness_cv=thickness_cv,
    )
    intervals: dict[str, MetricInterval] = {}
    nominal_values = nominal.as_dict()
    for metric, frame_column in _FRAME_COLUMNS.items():
        if nominal_values[metric] is None:
            continue
        values = samples[frame_column].to_numpy(dtype=float)
        q05, median, q95 = np.quantile(values, (0.05, 0.50, 0.95))
        intervals[metric] = MetricInterval(float(q05), float(median), float(q95))

    return BenchmarkResult(
        case=case,
        nominal=nominal,
        uncertainty_interval=UncertaintyInterval(
            seed=seed,
            sample_count=sample_count,
            quantiles=(0.05, 0.95),
            interpretation=INTERVAL_INTERPRETATION,
            metrics=MappingProxyType(intervals),
        ),
        validation_summary=MappingProxyType(nominal_result.validation_summary()),
        domain_warnings=nominal_result.warnings,
    )


def run_benchmark_suite(path: str | Path | None = None) -> BenchmarkSuite:
    """Run all five cases using a shared explicit seed and sample count."""
    source = DEFAULT_CASES_PATH if path is None else Path(path)
    document = _load_document(source)
    context = document.get("scientific_context")
    if not isinstance(context, str) or not context:
        raise ValueError("scientific_context must be a non-empty string")
    settings = _uncertainty_settings(source)
    results = tuple(run_benchmark_case(case, **settings) for case in load_benchmark_cases(source))
    return BenchmarkSuite(
        schema_version=BENCHMARK_SCHEMA_VERSION,
        context=context,
        cases_source=source.name,
        common_random_numbers=True,
        results=results,
    )


def reference_document(suite: BenchmarkSuite) -> dict[str, object]:
    """Wrap a suite with the versioned numerical tolerance policy."""
    tolerances = {metric: dict(values) for metric, values in REFERENCE_TOLERANCES.items()}
    document = {
        "reference_schema_version": BENCHMARK_SCHEMA_VERSION,
        "generation_command": "python benchmarks/generate_reference_results.py",
        "tolerance_policy": {
            "metrics": tolerances,
            "rationale": (
                "Relative tolerances accommodate insignificant platform-level floating-point "
                "differences across outputs spanning many orders of magnitude; absolute floors "
                "protect near-zero comparisons. They are far below model/input uncertainty. "
                "The seeded Monte Carlo intervals receive numerical, not sampling-error, "
                "allowance."
            ),
        },
        "suite": suite.as_dict(),
    }
    return _json_safe(document)  # type: ignore[return-value]


def write_reference_results(
    path: str | Path,
    *,
    cases_path: str | Path | None = None,
) -> Path:
    """Generate and write strict, deterministic reference JSON."""
    destination = Path(path)
    document = reference_document(run_benchmark_suite(cases_path))
    destination.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def metric_names(outputs: BenchmarkOutputs) -> Sequence[str]:
    """Return available metric names, excluding withheld optional outputs."""
    return tuple(name for name, value in outputs.as_dict().items() if value is not None)
