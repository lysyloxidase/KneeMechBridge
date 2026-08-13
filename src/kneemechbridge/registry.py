"""Machine-readable paper-to-code traceability registry."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

REGISTRY_SCHEMA_VERSION = "1.0.0"
_MODEL_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_MATURITY = {
    "direct_equation",
    "reduced_order",
    "empirical_scenario",
    "heuristic",
    "demonstration",
    "withheld",
}


@dataclass(frozen=True)
class ReferenceRecord:
    """A bibliographic source used for one model or validation anchor."""

    citation: str
    doi: str | None
    role: str

    @property
    def url(self) -> str | None:
        return None if self.doi is None else f"https://doi.org/{self.doi}"


@dataclass(frozen=True)
class ModelRecord:
    """Immutable traceability record for one implemented or withheld model."""

    model_id: str
    name: str
    code_locations: tuple[str, ...]
    paper_section: str
    paper_equation: str | None
    reference_numbers: tuple[str, ...]
    original_reference: str
    references: tuple[ReferenceRecord, ...]
    units: tuple[tuple[str, str], ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    assumptions: tuple[str, ...]
    validity_domain: tuple[str, ...]
    validation_anchor: str
    evidence_level: str
    implementation_status: str
    implementation_maturity: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        payload = asdict(self)
        payload["units"] = dict(self.units)
        payload["references"] = [
            {**asdict(reference), "url": reference.url} for reference in self.references
        ]
        return payload


def _required_text(item: dict[str, Any], field: str, model_id: str) -> str:
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"registry model {model_id!r} has invalid {field!r}")
    return value


def _string_tuple(item: dict[str, Any], field: str, model_id: str) -> tuple[str, ...]:
    value = item.get(field)
    if not isinstance(value, list) or not all(isinstance(part, str) and part for part in value):
        raise ValueError(f"registry model {model_id!r} has invalid {field!r}")
    return tuple(value)


def _parse_model(item: object) -> ModelRecord:
    if not isinstance(item, dict):
        raise ValueError("each registry model must be an object")
    model_id = _required_text(item, "model_id", "<unknown>")
    if not _MODEL_ID.fullmatch(model_id):
        raise ValueError(f"invalid registry model id: {model_id!r}")

    units_value = item.get("units")
    if not isinstance(units_value, dict) or not all(
        isinstance(key, str) and key and isinstance(value, str) and value
        for key, value in units_value.items()
    ):
        raise ValueError(f"registry model {model_id!r} has invalid units")

    references_value = item.get("references")
    if not isinstance(references_value, list):
        raise ValueError(f"registry model {model_id!r} has invalid references")
    references: list[ReferenceRecord] = []
    for reference in references_value:
        if not isinstance(reference, dict):
            raise ValueError(f"registry model {model_id!r} contains an invalid reference")
        citation = _required_text(reference, "citation", model_id)
        role = _required_text(reference, "role", model_id)
        doi = reference.get("doi")
        if doi is not None and (not isinstance(doi, str) or not doi.startswith("10.")):
            raise ValueError(f"registry model {model_id!r} contains an invalid DOI")
        references.append(ReferenceRecord(citation=citation, doi=doi, role=role))

    maturity = _required_text(item, "implementation_maturity", model_id)
    if maturity not in _MATURITY:
        raise ValueError(f"registry model {model_id!r} has unknown maturity {maturity!r}")
    paper_equation = item.get("paper_equation")
    if paper_equation is not None and not isinstance(paper_equation, str):
        raise ValueError(f"registry model {model_id!r} has invalid paper_equation")

    return ModelRecord(
        model_id=model_id,
        name=_required_text(item, "name", model_id),
        code_locations=_string_tuple(item, "code_locations", model_id),
        paper_section=_required_text(item, "paper_section", model_id),
        paper_equation=paper_equation,
        reference_numbers=_string_tuple(item, "reference_numbers", model_id),
        original_reference=_required_text(item, "original_reference", model_id),
        references=tuple(references),
        units=tuple((str(key), str(value)) for key, value in units_value.items()),
        inputs=_string_tuple(item, "inputs", model_id),
        outputs=_string_tuple(item, "outputs", model_id),
        assumptions=_string_tuple(item, "assumptions", model_id),
        validity_domain=_string_tuple(item, "validity_domain", model_id),
        validation_anchor=_required_text(item, "validation_anchor", model_id),
        evidence_level=_required_text(item, "evidence_level", model_id),
        implementation_status=_required_text(item, "implementation_status", model_id),
        implementation_maturity=maturity,
    )


@lru_cache(maxsize=1)
def list_models() -> tuple[ModelRecord, ...]:
    """Load, validate, and return the packaged registry in declared order."""
    resource = files("kneemechbridge").joinpath("model_registry.json")
    document = json.loads(resource.read_text(encoding="utf-8"))
    if document.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ValueError("unsupported model-registry schema version")
    raw_models = document.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("model registry must contain at least one model")
    models = tuple(_parse_model(item) for item in raw_models)
    identifiers = [model.model_id for model in models]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("model registry identifiers must be unique")
    return models


def get_model(model_id: str) -> ModelRecord:
    """Return one model by stable identifier."""
    for model in list_models():
        if model.model_id == model_id:
            return model
    raise KeyError(f"Unknown model id: {model_id}")


def models_for_output(output: str) -> tuple[ModelRecord, ...]:
    """Return all registry entries declaring an output name."""
    return tuple(model for model in list_models() if output in model.outputs)


def registry_as_dict() -> dict[str, Any]:
    """Return the validated registry for CLI/UI serialization."""
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "models": [model.as_dict() for model in list_models()],
    }
