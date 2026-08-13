"""Reproducible uncertainty propagation for the reduced-order model.

The probability distributions in this module are independent, uncalibrated
scenario assumptions. They describe plausible input spread for sensitivity and
teaching exercises; they are not fitted population priors and do not produce
clinical confidence or credible intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .multiscale import MultiscaleKneeModel, SimulationConfig
from .parameters import PARAMETER_RANGES, MechanicalParameters

DEFAULT_SUMMARY_COLUMNS = (
    "contact_force_n",
    "mean_contact_pressure_mpa",
    "fluid_pressure_mpa",
    "solid_stress_mpa",
    "apparent_solid_strain",
    "consolidation_time_s",
    "darcy_flux_m_s",
)

UNCERTAIN_INPUT_COLUMNS = (
    "cartilage_modulus_mpa",
    "cartilage_permeability_m4_ns",
    "cartilage_fluid_fraction",
    "contact_area_mm2",
    "loading_scale",
    "cartilage_thickness_mm",
)

CELL_OUTPUT_COLUMNS = (
    "membrane_tension_mn_m",
    "piezo_open_probability",
    "trpv4_open_probability",
)


@dataclass(frozen=True)
class DistributionAssumption:
    """Machine-readable description of an uncalibrated sampling assumption."""

    variable: str
    family: str
    unit: str
    parameters: tuple[tuple[str, float], ...]
    rationale: str
    calibrated: bool = False
    independent: bool = True

    def as_dict(self) -> dict[str, object]:
        """Return metadata suitable for a :class:`pandas.DataFrame` attribute."""
        return {
            "variable": self.variable,
            "family": self.family,
            "unit": self.unit,
            "parameters": dict(self.parameters),
            "rationale": self.rationale,
            "calibrated": self.calibrated,
            "independent": self.independent,
        }


def _finite_float(name: str, value: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    return numeric


def _positive_float(name: str, value: float) -> float:
    numeric = _finite_float(name, value)
    if numeric <= 0:
        raise ValueError(f"{name} must be positive")
    return numeric


def _validate_cv(name: str, value: float) -> float:
    numeric = _finite_float(name, value)
    if numeric < 0:
        raise ValueError(f"{name} must be non-negative")
    return numeric


def _validate_base_config(config: SimulationConfig) -> None:
    _positive_float("base_config.body_mass_kg", config.body_mass_kg)
    _positive_float("base_config.loading_scale", config.loading_scale)
    _positive_float("base_config.contact_area_mm2", config.contact_area_mm2)
    _positive_float("base_config.cartilage_thickness_mm", config.cartilage_thickness_mm)
    elapsed = _finite_float("base_config.elapsed_loading_s", config.elapsed_loading_s)
    if elapsed < 0:
        raise ValueError("base_config.elapsed_loading_s must be non-negative")

    parameters = config.parameters
    _positive_float("cartilage_modulus_mpa", parameters.cartilage_modulus_mpa)
    _positive_float("cartilage_permeability_m4_ns", parameters.cartilage_permeability_m4_ns)
    fluid_fraction = _finite_float("cartilage_fluid_fraction", parameters.cartilage_fluid_fraction)
    if not 0 <= fluid_fraction <= 1:
        raise ValueError("cartilage_fluid_fraction must lie in [0, 1]")
    _positive_float("chondrocyte_modulus_kpa", parameters.chondrocyte_modulus_kpa)
    _positive_float("pcm_modulus_kpa", parameters.pcm_modulus_kpa)

    if config.allow_heuristic_cell_transfer:
        transfer = config.membrane_transfer
        _positive_float("cell_radius_um", transfer.cell_radius_um)
        coupling = _finite_float("coupling_fraction", transfer.coupling_fraction)
        if coupling < 0:
            raise ValueError("coupling_fraction must be non-negative")
        _positive_float("piezo_gamma50_mn_m", transfer.piezo_gamma50_mn_m)
        _positive_float("piezo_slope_mn_m", transfer.piezo_slope_mn_m)
        _positive_float("trpv4_gamma50_mn_m", transfer.trpv4_gamma50_mn_m)
        _positive_float("trpv4_slope_mn_m", transfer.trpv4_slope_mn_m)


def _uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    low_value = _finite_float("uniform lower bound", low)
    high_value = _finite_float("uniform upper bound", high)
    if high_value <= low_value:
        raise ValueError("uniform upper bound must exceed its lower bound")
    return rng.uniform(low_value, high_value, size=size)


def _log_uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    low_value = _positive_float("log-uniform lower bound", low)
    high_value = _positive_float("log-uniform upper bound", high)
    if high_value <= low_value:
        raise ValueError("log-uniform upper bound must exceed its lower bound")
    return np.exp(rng.uniform(np.log(low_value), np.log(high_value), size=size))


def _lognormal_from_mean_cv(
    rng: np.random.Generator,
    mean: float,
    cv: float,
    size: int,
    *,
    name: str,
) -> np.ndarray:
    mean_value = _positive_float(name, mean)
    cv_value = _validate_cv(f"{name} CV", cv)
    if cv_value == 0:
        return np.full(size, mean_value)
    with np.errstate(over="ignore", invalid="ignore"):
        sigma2 = np.log1p(cv_value**2)
    if not np.isfinite(sigma2):
        raise ValueError(f"{name} CV is too large for stable lognormal sampling")
    sigma = np.sqrt(sigma2)
    mu = np.log(mean_value) - 0.5 * sigma2
    samples = rng.lognormal(mu, sigma, size)
    if not np.all(np.isfinite(samples)) or np.any(samples <= 0):
        raise ValueError(f"{name} sampling produced non-finite or non-positive values")
    return samples


def _distribution_assumptions(
    base_config: SimulationConfig,
    *,
    area_cv: float,
    loading_scale_cv: float,
    thickness_cv: float,
) -> tuple[DistributionAssumption, ...]:
    modulus = PARAMETER_RANGES["cartilage_modulus_mpa"]
    permeability = PARAMETER_RANGES["cartilage_permeability_m4_ns"]
    fluid_fraction = PARAMETER_RANGES["cartilage_fluid_fraction"]
    return (
        DistributionAssumption(
            variable="cartilage_modulus_mpa",
            family="uniform",
            unit=modulus.unit,
            parameters=(("low", modulus.low), ("high", modulus.high)),
            rationale="Broad review range; no calibrated population density is supplied.",
        ),
        DistributionAssumption(
            variable="cartilage_permeability_m4_ns",
            family="log_uniform",
            unit=permeability.unit,
            parameters=(("low", permeability.low), ("high", permeability.high)),
            rationale="Broad positive range spanning two orders of magnitude.",
        ),
        DistributionAssumption(
            variable="cartilage_fluid_fraction",
            family="uniform",
            unit=fluid_fraction.unit,
            parameters=(("low", fluid_fraction.low), ("high", fluid_fraction.high)),
            rationale="Broad review range; no calibrated population density is supplied.",
        ),
        DistributionAssumption(
            variable="contact_area_mm2",
            family="lognormal_mean_cv",
            unit="mm^2",
            parameters=(("mean", base_config.contact_area_mm2), ("cv", area_cv)),
            rationale="Positive effective-area scenario spread around the configured mean.",
        ),
        DistributionAssumption(
            variable="loading_scale",
            family="lognormal_mean_cv",
            unit="dimensionless",
            parameters=(("mean", base_config.loading_scale), ("cv", loading_scale_cv)),
            rationale="Positive whole-joint loading scenario spread; not cohort calibrated.",
        ),
        DistributionAssumption(
            variable="cartilage_thickness_mm",
            family="lognormal_mean_cv",
            unit="mm",
            parameters=(
                ("mean", base_config.cartilage_thickness_mm),
                ("cv", thickness_cv),
            ),
            rationale="Positive tissue-thickness scenario spread; not cohort calibrated.",
        ),
    )


def monte_carlo(
    base_config: SimulationConfig,
    n: int = 1000,
    seed: int = 42,
    area_cv: float = 0.15,
    loading_scale_cv: float = 0.10,
    thickness_cv: float = 0.10,
) -> pd.DataFrame:
    """Propagate independent, uncalibrated scenario uncertainty across scales.

    A seeded :class:`numpy.random.Generator` makes repeated runs reproducible in a
    fixed software environment. The returned frame stores the seed, distribution
    assumptions and interval interpretation in ``frame.attrs["uncertainty"]``.
    Lognormal loading and thickness variation lets uncertainty propagate from
    whole-joint force through tissue outputs and, when enabled, cell outputs.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    area_cv = _validate_cv("area_cv", area_cv)
    loading_scale_cv = _validate_cv("loading_scale_cv", loading_scale_cv)
    thickness_cv = _validate_cv("thickness_cv", thickness_cv)
    _validate_base_config(base_config)

    sample_count = int(n)
    seed_value = int(seed)
    rng = np.random.default_rng(seed_value)
    modulus = PARAMETER_RANGES["cartilage_modulus_mpa"]
    permeability = PARAMETER_RANGES["cartilage_permeability_m4_ns"]
    fluid_fraction = PARAMETER_RANGES["cartilage_fluid_fraction"]

    modulus_samples = _uniform(rng, modulus.low, modulus.high, sample_count)
    permeability_samples = _log_uniform(rng, permeability.low, permeability.high, sample_count)
    fluid_samples = _uniform(rng, fluid_fraction.low, fluid_fraction.high, sample_count)
    area_samples = _lognormal_from_mean_cv(
        rng,
        base_config.contact_area_mm2,
        area_cv,
        sample_count,
        name="contact area",
    )
    loading_scale_samples = _lognormal_from_mean_cv(
        rng,
        base_config.loading_scale,
        loading_scale_cv,
        sample_count,
        name="loading scale",
    )
    thickness_samples = _lognormal_from_mean_cv(
        rng,
        base_config.cartilage_thickness_mm,
        thickness_cv,
        sample_count,
        name="cartilage thickness",
    )

    model = MultiscaleKneeModel()
    rows: list[dict[str, float | str | None]] = []
    for index in range(sample_count):
        parameters = MechanicalParameters(
            cartilage_modulus_mpa=float(modulus_samples[index]),
            cartilage_permeability_m4_ns=float(permeability_samples[index]),
            cartilage_fluid_fraction=float(fluid_samples[index]),
            chondrocyte_modulus_kpa=base_config.parameters.chondrocyte_modulus_kpa,
            pcm_modulus_kpa=base_config.parameters.pcm_modulus_kpa,
        )
        config = replace(
            base_config,
            parameters=parameters,
            contact_area_mm2=float(area_samples[index]),
            loading_scale=float(loading_scale_samples[index]),
            cartilage_thickness_mm=float(thickness_samples[index]),
        )
        result = model.simulate(config)
        row = result.as_dict()
        row.update(
            {
                "cartilage_modulus_mpa": parameters.cartilage_modulus_mpa,
                "cartilage_permeability_m4_ns": parameters.cartilage_permeability_m4_ns,
                "cartilage_fluid_fraction": parameters.cartilage_fluid_fraction,
                "contact_area_mm2": config.contact_area_mm2,
                "loading_scale": config.loading_scale,
                "cartilage_thickness_mm": config.cartilage_thickness_mm,
            }
        )
        for name, value in row.items():
            if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
                raise RuntimeError(f"simulation produced non-finite output: {name}")
        rows.append(row)

    assumptions = _distribution_assumptions(
        base_config,
        area_cv=area_cv,
        loading_scale_cv=loading_scale_cv,
        thickness_cv=thickness_cv,
    )
    frame = pd.DataFrame(rows)
    frame.attrs["uncertainty"] = {
        "seed": seed_value,
        "sample_count": sample_count,
        "calibrated": False,
        "independent_inputs": True,
        "interval_interpretation": (
            "Empirical scenario spread under independent, uncalibrated assumptions; "
            "not a clinical confidence or credible interval."
        ),
        "distributions": [assumption.as_dict() for assumption in assumptions],
    }
    return frame


def _finite_numeric_values(samples: pd.DataFrame, column: str) -> np.ndarray:
    if column not in samples.columns:
        raise KeyError(f"Unknown sample column: {column}")
    try:
        values = pd.to_numeric(samples[column], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} must contain only finite numeric values") from exc
    if values.size == 0:
        raise ValueError(f"{column} contains no samples")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{column} must contain only finite numeric values")
    return values


def summarize(samples: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Return medians and central 90% empirical scenario intervals.

    These quantiles are not calibrated clinical confidence or credible intervals.
    """
    if not isinstance(samples, pd.DataFrame):
        raise TypeError("samples must be a pandas DataFrame")
    if samples.empty:
        raise ValueError("samples must not be empty")
    selected = list(DEFAULT_SUMMARY_COLUMNS if columns is None else columns)
    if not selected:
        raise ValueError("columns must contain at least one metric")

    records: list[dict[str, float | str]] = []
    for column in dict.fromkeys(selected):
        values = _finite_numeric_values(samples, column)
        records.append(
            {
                "metric": column,
                "q05": float(np.quantile(values, 0.05)),
                "median": float(np.quantile(values, 0.50)),
                "q95": float(np.quantile(values, 0.95)),
            }
        )
    summary = pd.DataFrame(records, columns=["metric", "q05", "median", "q95"])
    summary.attrs["interval_interpretation"] = (
        "Central 90% empirical scenario interval; not a calibrated clinical "
        "confidence or credible interval."
    )
    if "uncertainty" in samples.attrs:
        summary.attrs["uncertainty"] = samples.attrs["uncertainty"]
    return summary


def sensitivity_summary(
    samples: pd.DataFrame,
    outputs: list[str] | None = None,
    inputs: list[str] | None = None,
) -> pd.DataFrame:
    """Return pairwise Spearman rank sensitivity summaries.

    Rank correlations are screening measures under this module's independent,
    uncalibrated input assumptions. They do not establish causal importance and
    do not replace a global sensitivity design for correlated inputs.
    """
    if not isinstance(samples, pd.DataFrame):
        raise TypeError("samples must be a pandas DataFrame")
    if samples.empty:
        raise ValueError("samples must not be empty")

    selected_inputs = list(UNCERTAIN_INPUT_COLUMNS if inputs is None else inputs)
    if outputs is None:
        candidates = (*DEFAULT_SUMMARY_COLUMNS, *CELL_OUTPUT_COLUMNS)
        selected_outputs = []
        for column in candidates:
            if column not in samples.columns:
                continue
            converted = pd.to_numeric(samples[column], errors="coerce").to_numpy(dtype=float)
            if np.any(np.isfinite(converted)):
                selected_outputs.append(column)
    else:
        selected_outputs = list(outputs)
    if not selected_inputs:
        raise ValueError("inputs must contain at least one parameter")
    if not selected_outputs:
        raise ValueError("outputs must contain at least one numeric model output")

    input_values = {
        column: _finite_numeric_values(samples, column) for column in dict.fromkeys(selected_inputs)
    }
    output_values = {
        column: _finite_numeric_values(samples, column)
        for column in dict.fromkeys(selected_outputs)
    }

    records: list[dict[str, float | int | str]] = []
    for output_name, output_array in output_values.items():
        output_constant = np.ptp(output_array) == 0
        for input_name, input_array in input_values.items():
            input_constant = np.ptp(input_array) == 0
            if input_constant or output_constant:
                rho = float("nan")
                status = "constant_input" if input_constant else "constant_output"
            else:
                input_ranks = pd.Series(input_array).rank(method="average").to_numpy()
                output_ranks = pd.Series(output_array).rank(method="average").to_numpy()
                rho = float(np.corrcoef(input_ranks, output_ranks)[0, 1])
                status = "estimated"
            records.append(
                {
                    "input": input_name,
                    "output": output_name,
                    "spearman_rho": rho,
                    "abs_spearman_rho": abs(rho),
                    "n": len(input_array),
                    "status": status,
                }
            )

    result = pd.DataFrame(records)
    result = result.sort_values(
        ["output", "abs_spearman_rho"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)
    result.attrs["interpretation"] = (
        "Pairwise rank correlation under independent, uncalibrated scenario sampling; "
        "not a causal or clinically calibrated sensitivity index."
    )
    return result
