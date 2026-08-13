"""Scale-specific evidence and validation gates.

Validation is deliberately local: evidence anchoring a whole-joint load does not
validate a tissue field, cell stimulus, or longitudinal disease trajectory.
"""

from dataclasses import dataclass, replace
from enum import StrEnum


class EvidenceClass(StrEnum):
    HUMAN_CLINICAL = "human_clinical"
    HUMAN_TISSUE_EX_VIVO = "human_tissue_ex_vivo"
    ANIMAL_IN_VIVO = "animal_in_vivo"
    IN_VITRO = "in_vitro"
    COMPUTATIONAL = "computational"
    MIXED_PRECLINICAL = "mixed_preclinical"


class ValidationStatus(StrEnum):
    ANCHORED = "anchored"
    MODEL_DEPENDENT = "model_dependent"
    UNCALIBRATED = "uncalibrated"
    ILLUSTRATIVE = "illustrative"
    NOT_EVALUATED = "not_evaluated"


class ValidationStage(StrEnum):
    WHOLE_JOINT = "whole_joint"
    TISSUE = "tissue"
    CHONDRON = "chondron"
    CELL = "cell"
    TURNOVER = "turnover"
    CLINICAL_PROGRESSION = "clinical_progression"


@dataclass(frozen=True)
class ValidationGate:
    stage: ValidationStage
    output: str
    anchor: str
    evidence: EvidenceClass
    model_evidence: EvidenceClass
    status: ValidationStatus
    qualification: str


DEFAULT_VALIDATION_LADDER: tuple[ValidationGate, ...] = (
    ValidationGate(
        stage=ValidationStage.WHOLE_JOINT,
        output="resultant contact force",
        anchor="instrumented TKR telemetry / validated musculoskeletal data",
        evidence=EvidenceClass.HUMAN_CLINICAL,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.ANCHORED,
        qualification=(
            "Representative values come from a small arthroplasty cohort and are not "
            "native-knee norms."
        ),
    ),
    ValidationGate(
        stage=ValidationStage.TISSUE,
        output="mean pressure, reduced solid strain estimate and fluid quantities",
        anchor="pressure sensors, imaging and specimen-specific tissue mechanics",
        evidence=EvidenceClass.HUMAN_TISSUE_EX_VIVO,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.MODEL_DEPENDENT,
        qualification=(
            "This reduced-order implementation does not replace specimen-specific "
            "FE contact validation."
        ),
    ),
    ValidationGate(
        stage=ValidationStage.CHONDRON,
        output="local membrane/osmotic/cytoskeletal stimulus",
        anchor="nested chondron/cell mechanics, AFM, aspiration and microscopy",
        evidence=EvidenceClass.HUMAN_TISSUE_EX_VIVO,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.NOT_EVALUATED,
        qualification=(
            "Tissue stress cannot be converted directly to membrane tension without a "
            "validated transfer model."
        ),
    ),
    ValidationGate(
        stage=ValidationStage.CELL,
        output="TRPV4/PIEZO recruitment and signalling",
        anchor="calcium imaging, electrophysiology, perturbation and genetic experiments",
        evidence=EvidenceClass.MIXED_PRECLINICAL,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.NOT_EVALUATED,
        qualification=(
            "Mechanosensor effects are context dependent; no universal protective or "
            "pathological threshold is used."
        ),
    ),
    ValidationGate(
        stage=ValidationStage.TURNOVER,
        output="matrix synthesis, degradation and remodelling signal",
        anchor="biochemical assays, histology and compositional imaging",
        evidence=EvidenceClass.MIXED_PRECLINICAL,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.NOT_EVALUATED,
        qualification=("No calibrated mechanosensor-to-matrix-turnover transfer is implemented."),
    ),
    ValidationGate(
        stage=ValidationStage.CLINICAL_PROGRESSION,
        output="patient OA trajectory",
        anchor="longitudinal, prospective, externally validated human outcomes",
        evidence=EvidenceClass.HUMAN_CLINICAL,
        model_evidence=EvidenceClass.COMPUTATIONAL,
        status=ValidationStatus.NOT_EVALUATED,
        qualification=(
            "The repository does not provide a clinically validated OA progression prediction."
        ),
    ),
)


def validation_ladder(
    *,
    cell_transfer_evaluated: bool = False,
    turnover_evaluated: bool = False,
    progression_evaluated: bool = False,
) -> tuple[ValidationGate, ...]:
    """Return run-specific gates without allowing validation to jump scales."""
    gates = list(DEFAULT_VALIDATION_LADDER)
    desired = {
        ValidationStage.CHONDRON: (
            ValidationStatus.UNCALIBRATED
            if cell_transfer_evaluated
            else ValidationStatus.NOT_EVALUATED
        ),
        ValidationStage.CELL: (
            ValidationStatus.ILLUSTRATIVE
            if cell_transfer_evaluated
            else ValidationStatus.NOT_EVALUATED
        ),
        ValidationStage.TURNOVER: (
            ValidationStatus.ILLUSTRATIVE if turnover_evaluated else ValidationStatus.NOT_EVALUATED
        ),
        ValidationStage.CLINICAL_PROGRESSION: (
            ValidationStatus.UNCALIBRATED
            if progression_evaluated
            else ValidationStatus.NOT_EVALUATED
        ),
    }
    return tuple(replace(gate, status=desired.get(gate.stage, gate.status)) for gate in gates)
