"""Author-curated scenario ranges and domain-checked mechanical inputs.

Row-level literature provenance is still pending for these illustrative scenario
bounds. They are not calibrated probability distributions or patient-specific
reference intervals.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    unit: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError("range bounds must be finite")
        if self.low > self.high:
            raise ValueError("range low bound must not exceed high bound")
        if not self.unit:
            raise ValueError("range unit must be non-empty")

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.low + self.high)

    def contains(self, value: float) -> bool:
        """Return whether *value* lies inside the repository scenario range."""
        return math.isfinite(value) and self.low <= value <= self.high


PARAMETER_RANGES: dict[str, Range] = {
    "cartilage_modulus_mpa": Range(0.1, 2.0, "MPa"),
    "cartilage_permeability_m4_ns": Range(0.1e-15, 10e-15, "m^4/(N*s)"),
    "cartilage_fluid_fraction": Range(0.65, 0.85, "fraction"),
    "cartilage_tensile_modulus_mpa": Range(5.0, 25.0, "MPa"),
    "meniscus_circumferential_modulus_mpa": Range(100.0, 300.0, "MPa"),
    "ligament_tangent_modulus_mpa": Range(100.0, 300.0, "MPa"),
    "trabecular_bone_modulus_gpa": Range(0.05, 2.0, "GPa"),
    "chondrocyte_modulus_kpa": Range(0.3, 1.0, "kPa"),
    "pcm_modulus_kpa": Range(20.0, 70.0, "kPa"),
    "synovial_viscosity_pa_s": Range(0.01, 1.0, "Pa*s"),
}


@dataclass(frozen=True)
class MechanicalParameters:
    """Mechanical parameters consumed by, or retained for, cross-scale models.

    ``cartilage_modulus_mpa`` is the aggregate equilibrium modulus used in the
    consolidation estimate. Chondrocyte and PCM moduli are retained as explicit
    contextual inputs but are not silently used by the uncalibrated membrane
    transfer heuristic.
    """

    cartilage_modulus_mpa: float = PARAMETER_RANGES["cartilage_modulus_mpa"].midpoint
    cartilage_permeability_m4_ns: float = PARAMETER_RANGES["cartilage_permeability_m4_ns"].midpoint
    cartilage_fluid_fraction: float = PARAMETER_RANGES["cartilage_fluid_fraction"].midpoint
    chondrocyte_modulus_kpa: float = PARAMETER_RANGES["chondrocyte_modulus_kpa"].midpoint
    pcm_modulus_kpa: float = PARAMETER_RANGES["pcm_modulus_kpa"].midpoint

    def __post_init__(self) -> None:
        values = {
            "cartilage_modulus_mpa": self.cartilage_modulus_mpa,
            "cartilage_permeability_m4_ns": self.cartilage_permeability_m4_ns,
            "cartilage_fluid_fraction": self.cartilage_fluid_fraction,
            "chondrocyte_modulus_kpa": self.chondrocyte_modulus_kpa,
            "pcm_modulus_kpa": self.pcm_modulus_kpa,
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("mechanical parameters must be finite")
        if self.cartilage_modulus_mpa <= 0:
            raise ValueError("cartilage_modulus_mpa must be positive")
        if self.cartilage_permeability_m4_ns <= 0:
            raise ValueError("cartilage_permeability_m4_ns must be positive")
        if not 0 <= self.cartilage_fluid_fraction <= 1:
            raise ValueError("cartilage_fluid_fraction must be in [0, 1]")
        if self.chondrocyte_modulus_kpa <= 0 or self.pcm_modulus_kpa <= 0:
            raise ValueError("cell and PCM moduli must be positive")

    @property
    def cartilage_aggregate_modulus_mpa(self) -> float:
        """Explicit alias for the aggregate modulus used by the tissue model."""
        return self.cartilage_modulus_mpa

    def representative_range_warnings(self) -> tuple[str, ...]:
        """Describe values outside review ranges without treating them as impossible."""
        warnings = []
        for name in (
            "cartilage_modulus_mpa",
            "cartilage_permeability_m4_ns",
            "cartilage_fluid_fraction",
            "chondrocyte_modulus_kpa",
            "pcm_modulus_kpa",
        ):
            value = getattr(self, name)
            if not PARAMETER_RANGES[name].contains(value):
                warnings.append(f"{name}={value:g} is outside the broad repository scenario range.")
        return tuple(warnings)
