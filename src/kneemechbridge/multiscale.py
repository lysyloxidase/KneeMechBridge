"""Typed reduced-order transmission chain for knee mechanobiology research."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, SupportsIndex

import numpy as np

from .activities import ACTIVITY_LOADS
from .equations import channel_open_probability, consolidation_time_s, darcy_flux
from .evidence import (
    ValidationGate,
    ValidationStage,
    ValidationStatus,
    validation_ladder,
)
from .parameters import MechanicalParameters
from .registry import REGISTRY_SCHEMA_VERSION
from .reproducibility import ReproducibilityMetadata, json_safe

G = 9.80665


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


class ModelType(StrEnum):
    """Scientific role of a scale transition."""

    EMPIRICAL_SCENARIO = "empirical_scenario"
    REDUCED_ORDER = "reduced_order"
    HEURISTIC = "heuristic"
    WITHHELD = "withheld"


class WarningSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"


@dataclass(frozen=True)
class DomainWarning:
    """Machine-readable validity or interpretation warning."""

    code: str
    stage: ValidationStage
    severity: WarningSeverity
    message: str

    def as_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "stage": self.stage.value,
            "severity": self.severity.value,
            "message": self.message,
        }


@dataclass(frozen=True)
class StageMetadata:
    """Interpretive metadata kept beside every scale-specific result."""

    stage: ValidationStage
    input_description: str
    output_description: str
    units: tuple[tuple[str, str], ...]
    assumptions: tuple[str, ...]
    uncertainty: str
    validation_source: str
    model_type: ModelType
    maturity: ValidationStatus


@dataclass(frozen=True)
class MembraneTransferConfig:
    """Explicitly heuristic tissue-to-membrane transfer parameters.

    The default coupling is chosen only to keep the demonstration response away
    from complete logistic saturation under the default scenario. It is not a
    fitted human chondron parameter and the transfer remains disabled by default.
    """

    cell_radius_um: float = 7.0
    coupling_fraction: float = 0.001
    piezo_gamma50_mn_m: float = 4.0
    piezo_slope_mn_m: float = 1.0
    trpv4_gamma50_mn_m: float = 2.5
    trpv4_slope_mn_m: float = 1.2

    def __post_init__(self) -> None:
        values = (
            self.cell_radius_um,
            self.coupling_fraction,
            self.piezo_gamma50_mn_m,
            self.piezo_slope_mn_m,
            self.trpv4_gamma50_mn_m,
            self.trpv4_slope_mn_m,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("membrane-transfer parameters must be finite")
        if self.cell_radius_um <= 0:
            raise ValueError("cell_radius_um must be positive")
        if self.coupling_fraction < 0:
            raise ValueError("coupling_fraction must be non-negative")
        if self.piezo_gamma50_mn_m < 0 or self.trpv4_gamma50_mn_m < 0:
            raise ValueError("half-activation tensions must be non-negative")
        if self.piezo_slope_mn_m <= 0 or self.trpv4_slope_mn_m <= 0:
            raise ValueError("channel slopes must be positive")


@dataclass(frozen=True)
class SimulationConfig:
    """Joint/gait-scale inputs and reduced tissue-model parameters."""

    body_mass_kg: float = 75.0
    activity: str = "level_walking"
    loading_scale: float = 1.0
    contact_area_mm2: float = 1200.0
    cartilage_thickness_mm: float = 2.2
    elapsed_loading_s: float = 1.0
    parameters: MechanicalParameters = field(default_factory=MechanicalParameters)
    allow_heuristic_cell_transfer: bool = False
    membrane_transfer: MembraneTransferConfig = field(default_factory=MembraneTransferConfig)

    def __post_init__(self) -> None:
        for name in (
            "body_mass_kg",
            "loading_scale",
            "contact_area_mm2",
            "cartilage_thickness_mm",
            "elapsed_loading_s",
        ):
            _require_finite(name, getattr(self, name))
        if self.body_mass_kg <= 0:
            raise ValueError("body_mass_kg must be positive")
        if self.loading_scale < 0:
            raise ValueError("loading_scale must be non-negative")
        if self.contact_area_mm2 <= 0:
            raise ValueError("contact_area_mm2 must be positive")
        if self.cartilage_thickness_mm <= 0:
            raise ValueError("cartilage_thickness_mm must be positive")
        if self.elapsed_loading_s < 0:
            raise ValueError("elapsed_loading_s must be non-negative")


@dataclass(frozen=True)
class WholeJointLoadState:
    activity: str
    body_mass_kg: float
    activity_multiplier_bw: float
    loading_scale: float
    contact_force_n: float
    metadata: StageMetadata


@dataclass(frozen=True)
class TissueMechanicalState:
    contact_area_mm2: float
    cartilage_thickness_mm: float
    mean_contact_pressure_mpa: float
    consolidation_time_s: float
    fluid_support_fraction: float
    fluid_pressure_mpa: float
    solid_stress_mpa: float
    apparent_solid_strain: float
    darcy_flux_m_s: float
    metadata: StageMetadata


@dataclass(frozen=True)
class CellMechanicalStimulus:
    tissue_solid_stress_mpa: float
    membrane_tension_mn_m: float | None
    metadata: StageMetadata


@dataclass(frozen=True)
class MechanosensorResponse:
    membrane_tension_mn_m: float | None
    piezo_open_probability: float | None
    trpv4_open_probability: float | None
    metadata: StageMetadata


@dataclass(frozen=True)
class BiologicalTurnoverSignal:
    """Explicit representation of the intentionally unimplemented transfer."""

    anabolic_signal: float | None
    catabolic_signal: float | None
    net_matrix_turnover: float | None
    reason: str
    metadata: StageMetadata


@dataclass(frozen=True)
class SimulationResult:
    """Typed scale states plus backward-compatible flat output properties."""

    activity: str
    whole_joint: WholeJointLoadState
    tissue: TissueMechanicalState
    cell: CellMechanicalStimulus
    mechanosensors: MechanosensorResponse
    turnover: BiologicalTurnoverSignal
    validation_gates: tuple[ValidationGate, ...]
    domain_warnings: tuple[DomainWarning, ...]
    warnings: tuple[str, ...]
    reproducibility: ReproducibilityMetadata | None = None

    @property
    def contact_force_n(self) -> float:
        return self.whole_joint.contact_force_n

    @property
    def mean_contact_pressure_mpa(self) -> float:
        return self.tissue.mean_contact_pressure_mpa

    @property
    def consolidation_time_s(self) -> float:
        return self.tissue.consolidation_time_s

    @property
    def fluid_support_fraction(self) -> float:
        return self.tissue.fluid_support_fraction

    @property
    def fluid_pressure_mpa(self) -> float:
        return self.tissue.fluid_pressure_mpa

    @property
    def solid_stress_mpa(self) -> float:
        return self.tissue.solid_stress_mpa

    @property
    def apparent_solid_strain(self) -> float:
        return self.tissue.apparent_solid_strain

    @property
    def darcy_flux_m_s(self) -> float:
        return self.tissue.darcy_flux_m_s

    @property
    def membrane_tension_mn_m(self) -> float | None:
        return self.cell.membrane_tension_mn_m

    @property
    def piezo_open_probability(self) -> float | None:
        return self.mechanosensors.piezo_open_probability

    @property
    def trpv4_open_probability(self) -> float | None:
        return self.mechanosensors.trpv4_open_probability

    def validation_summary(self) -> dict[str, str]:
        return {gate.stage.value: gate.status.value for gate in self.validation_gates}

    def stage_metadata(self) -> tuple[StageMetadata, ...]:
        """Return metadata in causal scale order."""
        return (
            self.whole_joint.metadata,
            self.tissue.metadata,
            self.cell.metadata,
            self.mechanosensors.metadata,
            self.turnover.metadata,
        )

    def as_dict(self) -> dict[str, float | str | None]:
        """Return portable flat values for tables, JSON, and surrogate training."""
        return {
            "activity": self.activity,
            "contact_force_n": self.contact_force_n,
            "mean_contact_pressure_mpa": self.mean_contact_pressure_mpa,
            "consolidation_time_s": self.consolidation_time_s,
            "fluid_support_fraction": self.fluid_support_fraction,
            "fluid_pressure_mpa": self.fluid_pressure_mpa,
            "solid_stress_mpa": self.solid_stress_mpa,
            "apparent_solid_strain": self.apparent_solid_strain,
            "darcy_flux_m_s": self.darcy_flux_m_s,
            "membrane_tension_mn_m": self.membrane_tension_mn_m,
            "piezo_open_probability": self.piezo_open_probability,
            "trpv4_open_probability": self.trpv4_open_probability,
            "net_matrix_turnover": self.turnover.net_matrix_turnover,
        }

    def as_record(self) -> dict[str, Any]:
        """Return outputs, provenance-ready states, warnings, and optional metadata."""
        return {
            "outputs": self.as_dict(),
            "validation": [
                {
                    "stage": gate.stage.value,
                    "output": gate.output,
                    "status": gate.status.value,
                    "validation_anchor": gate.anchor,
                    "anchor_evidence": gate.evidence.value,
                    "model_evidence": gate.model_evidence.value,
                    "qualification": gate.qualification,
                }
                for gate in self.validation_gates
            ],
            "domain_warnings": [warning.as_dict() for warning in self.domain_warnings],
            "stage_metadata": [json_safe(metadata) for metadata in self.stage_metadata()],
            "reproducibility": (
                None if self.reproducibility is None else self.reproducibility.as_dict()
            ),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the scientific record as strict, portable JSON."""
        return json.dumps(self.as_record(), indent=indent, allow_nan=False)

    def save_json(self, path: str | Path, *, indent: int = 2) -> Path:
        """Save the scientific record and return its resolved output path."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output_path.resolve()


class MultiscaleKneeModel:
    """Transparent reduced-order cross-scale model with guarded scale transfers.

    Representative activity multipliers drive a force/area pressure estimate and
    first-order biphasic load sharing. The apparent solid strain is the linear
    estimate ``solid stress / aggregate modulus``; it is not a local FE strain.
    Cell transfer is opt-in and matrix turnover remains explicitly withheld.
    """

    def simulate(
        self,
        config: SimulationConfig,
        *,
        record_reproducibility: bool = False,
        random_seed: SupportsIndex | None = None,
    ) -> SimulationResult:
        if config.activity not in ACTIVITY_LOADS:
            raise KeyError(f"Unknown activity: {config.activity}")

        activity = ACTIVITY_LOADS[config.activity]
        contact_force = (
            config.body_mass_kg * G * activity.body_weight_multiplier * config.loading_scale
        )

        # N/mm^2 is numerically MPa.
        mean_pressure_mpa = contact_force / config.contact_area_mm2
        p = config.parameters
        tc = consolidation_time_s(
            thickness_m=config.cartilage_thickness_mm * 1e-3,
            aggregate_modulus_pa=p.cartilage_aggregate_modulus_mpa * 1e6,
            permeability_m4_ns=p.cartilage_permeability_m4_ns,
        )

        # Initial fluid support approaches the fluid fraction and decays on the
        # characteristic consolidation scale. This is not a test-specific solution.
        fluid_support = float(p.cartilage_fluid_fraction * np.exp(-config.elapsed_loading_s / tc))
        fluid_pressure_mpa = mean_pressure_mpa * fluid_support
        solid_stress_mpa = mean_pressure_mpa - fluid_pressure_mpa
        apparent_solid_strain = solid_stress_mpa / p.cartilage_aggregate_modulus_mpa

        thickness_m = config.cartilage_thickness_mm * 1e-3
        gradient_pa_m = -(fluid_pressure_mpa * 1e6) / thickness_m
        flux = float(darcy_flux(p.cartilage_permeability_m4_ns, gradient_pa_m))

        gates = validation_ladder(cell_transfer_evaluated=config.allow_heuristic_cell_transfer)
        gate_by_stage = {gate.stage: gate for gate in gates}
        domain_warnings = [
            DomainWarning(
                code="activity_population_scope",
                stage=ValidationStage.WHOLE_JOINT,
                severity=WarningSeverity.WARNING,
                message=activity.limitation,
            ),
            DomainWarning(
                code="activity_uncertainty_not_encoded",
                stage=ValidationStage.WHOLE_JOINT,
                severity=WarningSeverity.WARNING,
                message=activity.uncertainty,
            ),
            DomainWarning(
                code="effective_area_not_local_field",
                stage=ValidationStage.TISSUE,
                severity=WarningSeverity.WARNING,
                message=(
                    "Contact pressure uses a user-specified effective area and is not a "
                    "finite-element field."
                ),
            ),
        ]
        domain_warnings.extend(
            DomainWarning(
                code="parameter_outside_review_range",
                stage=ValidationStage.TISSUE,
                severity=WarningSeverity.WARNING,
                message=message,
            )
            for message in p.representative_range_warnings()
        )
        if apparent_solid_strain > 0.2:
            domain_warnings.append(
                DomainWarning(
                    code="linear_strain_domain_exceeded",
                    stage=ValidationStage.TISSUE,
                    severity=WarningSeverity.WARNING,
                    message=(
                        "The linear solid-strain estimate exceeds 0.2 and is outside a "
                        "small-strain domain."
                    ),
                )
            )

        whole_metadata = StageMetadata(
            stage=ValidationStage.WHOLE_JOINT,
            input_description="activity, body mass and dimensionless loading scale",
            output_description="representative peak resultant tibiofemoral contact force",
            units=(("body_mass", "kg"), ("contact_force", "N")),
            assumptions=("TKR cohort mean multiplier is transferable to the scenario",),
            uncertainty=activity.uncertainty,
            validation_source=gate_by_stage[ValidationStage.WHOLE_JOINT].anchor,
            model_type=ModelType.EMPIRICAL_SCENARIO,
            maturity=gate_by_stage[ValidationStage.WHOLE_JOINT].status,
        )
        tissue_metadata = StageMetadata(
            stage=ValidationStage.TISSUE,
            input_description="contact force, effective area, thickness and cartilage properties",
            output_description="mean pressure, load sharing, linear strain estimate and Darcy flux",
            units=(
                ("pressure_and_stress", "MPa"),
                ("strain", "dimensionless"),
                ("flux", "m/s"),
                ("consolidation_time", "s"),
            ),
            assumptions=(
                "uniform effective contact area",
                "single characteristic biphasic time scale",
                "linear aggregate-modulus strain estimate",
            ),
            uncertainty="geometry, boundary conditions and material variability dominate",
            validation_source=gate_by_stage[ValidationStage.TISSUE].anchor,
            model_type=ModelType.REDUCED_ORDER,
            maturity=gate_by_stage[ValidationStage.TISSUE].status,
        )

        membrane_tension: float | None = None
        piezo: float | None = None
        trpv4: float | None = None
        if config.allow_heuristic_cell_transfer:
            mt = config.membrane_transfer
            # Dimensional illustrative mapping gamma ~= c * sigma * radius.
            gamma_n_m = mt.coupling_fraction * solid_stress_mpa * 1e6 * mt.cell_radius_um * 1e-6
            membrane_tension = gamma_n_m * 1e3
            piezo = float(
                channel_open_probability(
                    gamma_n_m,
                    gamma50_n_m=mt.piezo_gamma50_mn_m * 1e-3,
                    slope_n_m=mt.piezo_slope_mn_m * 1e-3,
                )
            )
            trpv4 = float(
                channel_open_probability(
                    gamma_n_m,
                    gamma50_n_m=mt.trpv4_gamma50_mn_m * 1e-3,
                    slope_n_m=mt.trpv4_slope_mn_m * 1e-3,
                )
            )
            domain_warnings.append(
                DomainWarning(
                    code="heuristic_cell_transfer_enabled",
                    stage=ValidationStage.CHONDRON,
                    severity=WarningSeverity.WARNING,
                    message=(
                        "Heuristic tissue-to-membrane transfer enabled: cell values are "
                        "illustrative only."
                    ),
                )
            )
            if min(piezo, trpv4) < 0.01 or max(piezo, trpv4) > 0.99:
                domain_warnings.append(
                    DomainWarning(
                        code="mechanosensor_logistic_saturation",
                        stage=ValidationStage.CELL,
                        severity=WarningSeverity.WARNING,
                        message=(
                            "At least one illustrative mechanosensor probability is near "
                            "logistic saturation; local sensitivity may be uninformative."
                        ),
                    )
                )
        else:
            domain_warnings.append(
                DomainWarning(
                    code="cell_transfer_not_evaluated",
                    stage=ValidationStage.CHONDRON,
                    severity=WarningSeverity.INFO,
                    message=(
                        "Cell transfer withheld; enable it only for explicitly heuristic "
                        "sensitivity exercises."
                    ),
                )
            )

        cell_model_type = (
            ModelType.HEURISTIC if config.allow_heuristic_cell_transfer else ModelType.WITHHELD
        )
        cell_metadata = StageMetadata(
            stage=ValidationStage.CHONDRON,
            input_description="mean tissue solid stress and illustrative cell radius",
            output_description="membrane-tension stimulus, or an explicit unavailable value",
            units=(("solid_stress", "MPa"), ("membrane_tension", "mN/m")),
            assumptions=("gamma = coupling fraction * stress * cell radius",),
            uncertainty="transfer coefficient is uncalibrated and dominates this stage",
            validation_source=gate_by_stage[ValidationStage.CHONDRON].anchor,
            model_type=cell_model_type,
            maturity=gate_by_stage[ValidationStage.CHONDRON].status,
        )
        sensor_metadata = StageMetadata(
            stage=ValidationStage.CELL,
            input_description="illustrative membrane tension",
            output_description="phenomenological PIEZO and TRPV4 open probabilities",
            units=(("membrane_tension", "mN/m"), ("open_probability", "fraction")),
            assumptions=("independent two-state logistic recruitment",),
            uncertainty=(
                "half-activation and slope are demonstration values, not universal thresholds"
            ),
            validation_source=gate_by_stage[ValidationStage.CELL].anchor,
            model_type=cell_model_type,
            maturity=gate_by_stage[ValidationStage.CELL].status,
        )
        turnover_reason = (
            "Withheld: no calibrated mechanosensor-to-matrix-turnover transfer is available."
        )
        turnover_metadata = StageMetadata(
            stage=ValidationStage.TURNOVER,
            input_description="mechanosensor response and biological context",
            output_description="matrix turnover signal",
            units=(("turnover_signal", "normalized, undefined"),),
            assumptions=("no cross-scale equation is inferred from the review",),
            uncertainty="not quantified because this transition is not implemented",
            validation_source=gate_by_stage[ValidationStage.TURNOVER].anchor,
            model_type=ModelType.WITHHELD,
            maturity=gate_by_stage[ValidationStage.TURNOVER].status,
        )

        warnings = tuple(warning.message for warning in domain_warnings)
        reproducibility = None
        if record_reproducibility:
            reproducibility = ReproducibilityMetadata.capture(
                model_configuration={
                    "model": type(self).__name__,
                    "model_type": ModelType.REDUCED_ORDER.value,
                    "model_registry_schema": REGISTRY_SCHEMA_VERSION,
                    "active_model_ids": [
                        "activity_tkr_loading",
                        "reduced_tissue_load_sharing",
                        *(
                            [
                                "heuristic_membrane_transfer",
                                "mechanosensitive_channel_logistic",
                            ]
                            if config.allow_heuristic_cell_transfer
                            else []
                        ),
                        "matrix_turnover_boundary",
                        "validation_ladder",
                    ],
                    "heuristic_cell_transfer": config.allow_heuristic_cell_transfer,
                    "turnover_transition": ModelType.WITHHELD.value,
                },
                input_parameters=json_safe(config),
                warnings=warnings,
                validation_maturity={gate.stage.value: gate.status.value for gate in gates},
                random_seed=random_seed,
            )

        return SimulationResult(
            activity=config.activity,
            whole_joint=WholeJointLoadState(
                activity=config.activity,
                body_mass_kg=config.body_mass_kg,
                activity_multiplier_bw=activity.body_weight_multiplier,
                loading_scale=config.loading_scale,
                contact_force_n=float(contact_force),
                metadata=whole_metadata,
            ),
            tissue=TissueMechanicalState(
                contact_area_mm2=config.contact_area_mm2,
                cartilage_thickness_mm=config.cartilage_thickness_mm,
                mean_contact_pressure_mpa=float(mean_pressure_mpa),
                consolidation_time_s=float(tc),
                fluid_support_fraction=fluid_support,
                fluid_pressure_mpa=float(fluid_pressure_mpa),
                solid_stress_mpa=float(solid_stress_mpa),
                apparent_solid_strain=float(apparent_solid_strain),
                darcy_flux_m_s=flux,
                metadata=tissue_metadata,
            ),
            cell=CellMechanicalStimulus(
                tissue_solid_stress_mpa=float(solid_stress_mpa),
                membrane_tension_mn_m=membrane_tension,
                metadata=cell_metadata,
            ),
            mechanosensors=MechanosensorResponse(
                membrane_tension_mn_m=membrane_tension,
                piezo_open_probability=piezo,
                trpv4_open_probability=trpv4,
                metadata=sensor_metadata,
            ),
            turnover=BiologicalTurnoverSignal(
                anabolic_signal=None,
                catabolic_signal=None,
                net_matrix_turnover=None,
                reason=turnover_reason,
                metadata=turnover_metadata,
            ),
            validation_gates=gates,
            domain_warnings=tuple(domain_warnings),
            warnings=warnings,
            reproducibility=reproducibility,
        )
