"""Portable metadata describing how a KneeMechBridge result was produced."""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from operator import index
from typing import Any, SupportsIndex

DEPENDENCY_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
)


def _distribution_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


def package_version() -> str:
    """Return the installed package version with a source-tree fallback."""
    try:
        return version("kneemechbridge")
    except PackageNotFoundError:
        return "unknown+source"


def json_safe(value: Any) -> Any:
    """Recursively convert dataclasses and common immutable containers for JSON."""
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return value


@dataclass(frozen=True)
class ReproducibilityMetadata:
    """Environment, inputs, warnings, and maturity for one recorded simulation."""

    kneemechbridge_version: str
    python_version: str
    dependency_versions: tuple[tuple[str, str], ...]
    random_seed: int | None
    timestamp_utc: str
    model_configuration: dict[str, Any]
    input_parameters: dict[str, Any]
    warnings: tuple[str, ...]
    validation_maturity: tuple[tuple[str, str], ...]

    @classmethod
    def capture(
        cls,
        *,
        model_configuration: dict[str, Any],
        input_parameters: dict[str, Any],
        warnings: tuple[str, ...],
        validation_maturity: dict[str, str],
        random_seed: SupportsIndex | None = None,
        timestamp: datetime | None = None,
    ) -> ReproducibilityMetadata:
        """Capture a JSON-safe snapshot without changing model calculations."""
        normalized_seed: int | None = None
        if random_seed is not None:
            try:
                normalized_seed = index(random_seed)
            except TypeError as exc:
                raise ValueError("random_seed must be a non-negative integer or None") from exc
            if isinstance(random_seed, bool) or normalized_seed < 0:
                raise ValueError("random_seed must be a non-negative integer or None")
        recorded_at = datetime.now(UTC) if timestamp is None else timestamp
        if recorded_at.tzinfo is None or recorded_at.utcoffset() is None:
            raise ValueError("reproducibility timestamp must be timezone-aware")
        return cls(
            kneemechbridge_version=package_version(),
            python_version=platform.python_version(),
            dependency_versions=tuple(
                (name, _distribution_version(name)) for name in DEPENDENCY_DISTRIBUTIONS
            ),
            random_seed=normalized_seed,
            timestamp_utc=recorded_at.astimezone(UTC).isoformat(),
            model_configuration=json_safe(model_configuration),
            input_parameters=json_safe(input_parameters),
            warnings=warnings,
            validation_maturity=tuple(validation_maturity.items()),
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""
        return {
            "kneemechbridge_version": self.kneemechbridge_version,
            "python_version": self.python_version,
            "dependency_versions": dict(self.dependency_versions),
            "random_seed": self.random_seed,
            "timestamp_utc": self.timestamp_utc,
            "model_configuration": self.model_configuration,
            "input_parameters": self.input_parameters,
            "warnings": list(self.warnings),
            "validation_maturity": dict(self.validation_maturity),
        }
