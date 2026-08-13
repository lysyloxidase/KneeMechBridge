"""Conservative scalar data assimilation and digital-model maturity reporting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class DigitalTwinMaturity(StrEnum):
    """Explicit maturity levels; higher levels require additional evidence."""

    STATIC_MODEL = "static_model"
    DIGITAL_SHADOW = "digital_shadow"
    RESEARCH_TWIN = "research_twin"
    CLINICALLY_VALIDATED_TWIN = "clinically_validated_twin"


def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _state_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("state name must be a non-empty string")
    return name


def _aware_timestamp(timestamp: datetime, name: str = "timestamp") -> datetime:
    if not isinstance(timestamp, datetime):
        raise ValueError(f"{name} must be a datetime")
    try:
        offset = timestamp.utcoffset()
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid timezone-aware datetime") from exc
    if timestamp.tzinfo is None or offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    return timestamp.astimezone(UTC)


def _positive_variance_from_sd(uncertainty_sd: float, name: str) -> tuple[float, float]:
    sd = _finite_float(uncertainty_sd, name)
    if sd <= 0.0:
        raise ValueError(f"{name} must be positive")
    variance = sd * sd
    if not math.isfinite(variance) or variance <= 0.0:
        raise ValueError(f"{name} is outside the supported finite range")
    return sd, variance


@dataclass(frozen=True)
class Observation:
    """One scalar observation with a Gaussian standard uncertainty.

    Assimilation assumes observations are conditionally independent, unbiased,
    Gaussian measurements of a static scalar with an identity observation model.
    """

    name: str
    value: float
    uncertainty_sd: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        _state_name(self.name)
        value = _finite_float(self.value, "observation value")
        sd, _variance = _positive_variance_from_sd(
            self.uncertainty_sd, "observation uncertainty_sd"
        )
        timestamp = _aware_timestamp(self.timestamp, "observation timestamp")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "uncertainty_sd", sd)
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class StateEstimate:
    """Scalar Gaussian state estimate."""

    value: float
    variance: float
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        value = _finite_float(self.value, "state value")
        variance = _finite_float(self.variance, "state variance")
        if variance < 0.0:
            raise ValueError("state variance must be non-negative")
        timestamp = _aware_timestamp(self.updated_at, "state updated_at")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "variance", variance)
        object.__setattr__(self, "updated_at", timestamp)

    @property
    def uncertainty_sd(self) -> float:
        """Posterior standard deviation."""
        return math.sqrt(self.variance)


class DigitalShadow:
    """Minimal scalar Gaussian assimilation demonstration.

    This is not a general Kalman filter: it has no state-transition or observation
    matrices.  Each named state is updated independently under a static, identity,
    unbiased-Gaussian measurement model.  ``process_variance`` is an optional
    absolute variance added before each repeated observation; it can prevent the
    unjustified collapse that a perfectly static model exhibits.  Correlated or
    biased observations require a richer model.

    The class cannot generate validated counterfactual predictions or establish
    external clinical validity.  Consequently it can reach, at most,
    :attr:`DigitalTwinMaturity.DIGITAL_SHADOW`.
    """

    # Retained for callers that displayed the old prototype label directly.
    maturity_label = "digital_shadow_research_prototype"

    def __init__(self, process_variance: float = 0.0) -> None:
        process_variance_value = _finite_float(process_variance, "process_variance")
        if process_variance_value < 0.0:
            raise ValueError("process_variance must be non-negative")
        self.process_variance = process_variance_value
        self.states: dict[str, StateEstimate] = {}
        self.history: list[Observation] = []
        self._observation_counts: dict[str, int] = {}

    def initialise(
        self,
        name: str,
        value: float,
        uncertainty_sd: float,
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Set a prior estimate without counting it as an assimilated observation."""
        state_name = _state_name(name)
        state_value = _finite_float(value, "initial value")
        _sd, variance = _positive_variance_from_sd(uncertainty_sd, "uncertainty_sd")
        updated_at = (
            datetime.now(UTC)
            if timestamp is None
            else _aware_timestamp(timestamp, "initial timestamp")
        )
        self.states[state_name] = StateEstimate(
            value=state_value,
            variance=variance,
            updated_at=updated_at,
        )
        # Re-initialising a prior must not erase the fact that observations were
        # previously assimilated; history-based maturity remains conservative.
        self._observation_counts.setdefault(state_name, 0)

    def predict(
        self,
        name: str,
        process_variance: float | None = None,
        *,
        timestamp: datetime | None = None,
    ) -> StateEstimate:
        """Add non-negative process variance without changing the scalar mean.

        The variance is absolute (state units squared), not a time-normalized rate.
        Calling this method represents an additional prediction interval beyond
        the automatic interval applied before each observation.
        """
        state_name = _state_name(name)
        prior = self.states[state_name]
        variance_to_add = self.process_variance if process_variance is None else process_variance
        variance_to_add = _finite_float(variance_to_add, "process_variance")
        if variance_to_add < 0.0:
            raise ValueError("process_variance must be non-negative")
        updated_at = (
            datetime.now(UTC)
            if timestamp is None
            else _aware_timestamp(timestamp, "prediction timestamp")
        )
        if updated_at < prior.updated_at:
            raise ValueError("prediction timestamp cannot precede the current state")
        predicted_variance = prior.variance + variance_to_add
        if not math.isfinite(predicted_variance):
            raise ValueError("predicted variance is outside the supported finite range")
        state = StateEstimate(prior.value, predicted_variance, updated_at)
        self.states[state_name] = state
        return state

    def assimilate(self, observation: Observation) -> StateEstimate:
        """Fuse one conditionally independent scalar Gaussian observation."""
        if not isinstance(observation, Observation):
            raise TypeError("observation must be an Observation instance")

        state_name = observation.name
        if state_name not in self.states:
            self.initialise(
                state_name,
                observation.value,
                observation.uncertainty_sd,
                timestamp=observation.timestamp,
            )
            state = self.states[state_name]
        else:
            prior = self.states[state_name]
            if observation.timestamp < prior.updated_at:
                raise ValueError("observation timestamp cannot precede the current state")

            prior_variance = prior.variance + self.process_variance
            if not math.isfinite(prior_variance):
                raise ValueError("prior variance is outside the supported finite range")
            obs_variance = observation.uncertainty_sd**2

            if prior_variance == 0.0:
                gain = 0.0
                posterior_variance = 0.0
            else:
                # Ratio forms avoid overflow in prior + observation variance and
                # prior * observation variance for extreme, but finite, inputs.
                if prior_variance <= obs_variance:
                    ratio = prior_variance / obs_variance
                    gain = ratio / (1.0 + ratio)
                    posterior_variance = prior_variance / (1.0 + ratio)
                else:
                    ratio = obs_variance / prior_variance
                    gain = 1.0 / (1.0 + ratio)
                    posterior_variance = obs_variance / (1.0 + ratio)

            posterior_value = (1.0 - gain) * prior.value + gain * observation.value
            state = StateEstimate(
                value=posterior_value,
                variance=posterior_variance,
                updated_at=observation.timestamp,
            )
            self.states[state_name] = state

        self.history.append(observation)
        self._observation_counts[state_name] = self._observation_counts.get(state_name, 0) + 1
        return state

    def state(self, name: str) -> StateEstimate:
        """Return the current estimate for a named state."""
        return self.states[_state_name(name)]

    @property
    def maturity(self) -> DigitalTwinMaturity:
        """Derive maturity from actual ingestion history and available capabilities."""
        if any(count > 0 for count in self._observation_counts.values()):
            return DigitalTwinMaturity.DIGITAL_SHADOW
        return DigitalTwinMaturity.STATIC_MODEL

    def maturity_report(self) -> dict[str, bool | str]:
        """Report each criterion independently; no lower-scale success is promoted."""
        data_assimilation = any(count > 0 for count in self._observation_counts.values())
        repeated_update = any(count >= 2 for count in self._observation_counts.values())
        uncertainty = bool(self.states) and all(
            math.isfinite(state.variance) for state in self.states.values()
        )
        maturity = self.maturity
        return {
            "data_assimilation": data_assimilation,
            "repeated_state_update": repeated_update,
            "repeated_patient_state_update": repeated_update,
            "uncertainty_representation": uncertainty,
            "uncertainty_estimation": uncertainty,
            "counterfactual_prediction": False,
            "prospective_external_validation": False,
            "clinical_utility_demonstrated": False,
            "regulatory_monitoring": False,
            "label": maturity.value,
            "maturity": maturity.value,
        }
