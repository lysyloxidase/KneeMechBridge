"""Bounded, phenomenological osteoarthritis feedback hypothesis.

This module is an explicit synthesis layer, not an equation calibrated to
longitudinal clinical progression data.  It represents one hypothesis about how
mechanical exposure, cartilage degradation, inflammation, subchondral-bone
adaptation, pain-related activity change, and cartilage properties may interact.
The normalized states must not be interpreted as biomarkers or patient forecasts.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np
from scipy.integrate import solve_ivp


def _require_finite(value: float, name: str) -> float:
    """Return a finite float, rejecting booleans and non-numeric values."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


@dataclass(frozen=True)
class OAFeedbackParameters:
    """Hypothesis-generating coefficients for normalized OA states.

    Every field containing ``rate`` has units of inverse years because the model
    time coordinate is years.  ``damage_load_amplification``,
    ``bone_load_amplification``, ``property_load_amplification``, and
    ``pain_load_reduction`` are dimensionless.  None of these defaults is a fitted
    clinical disease-progression parameter.
    """

    mech_damage_rate: float = 0.12
    inflammation_damage_rate: float = 0.08
    repair_rate: float = 0.04
    damage_inflammation_rate: float = 0.10
    inflammation_resolution_rate: float = 0.08
    damage_load_amplification: float = 0.35
    pain_load_reduction: float = 0.20
    pain_from_damage_rate: float = 0.10
    pain_from_inflammation_rate: float = 0.04
    pain_resolution_rate: float = 0.08
    bone_overload_adaptation_rate: float = 0.06
    bone_damage_adaptation_rate: float = 0.03
    bone_recovery_rate: float = 0.025
    bone_load_amplification: float = 0.10
    cartilage_property_loss_rate: float = 0.10
    cartilage_property_recovery_rate: float = 0.03
    property_load_amplification: float = 0.15

    def __post_init__(self) -> None:
        for item in fields(self):
            value = _require_finite(getattr(self, item.name), item.name)
            if value < 0.0:
                raise ValueError(f"{item.name} must be non-negative")
            object.__setattr__(self, item.name, value)
        if self.pain_load_reduction > 1.0:
            raise ValueError("pain_load_reduction must be between 0 and 1")


@dataclass(frozen=True)
class OAFeedbackInitialState:
    """Initial normalized states, each constrained to the closed interval [0, 1].

    ``damage`` is retained as the historical input name; it explicitly represents
    cartilage degradation and is exposed as ``cartilage_degradation`` as well.
    ``cartilage_property_fraction=1`` denotes the model's reference property level,
    not a measured modulus.
    """

    damage: float = 0.05
    inflammation: float = 0.05
    pain_activity_adaptation: float = 0.0
    subchondral_bone_adaptation: float = 0.0
    cartilage_property_fraction: float = 0.95

    def __post_init__(self) -> None:
        for item in fields(self):
            value = _require_finite(getattr(self, item.name), item.name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{item.name} must be between 0 and 1")
            object.__setattr__(self, item.name, value)

    @property
    def cartilage_degradation(self) -> float:
        """Initial cartilage degradation; alias for the legacy ``damage`` field."""
        return self.damage


_DEFAULT_PARAMETERS = OAFeedbackParameters()
_DEFAULT_INITIAL_STATE = OAFeedbackInitialState()


@dataclass(frozen=True)
class OAFeedbackTrajectory(Mapping[str, np.ndarray]):
    """Typed trajectory with backward-compatible dictionary-style access."""

    time_years: np.ndarray
    mechanical_exposure: np.ndarray
    overload: np.ndarray
    cartilage_degradation: np.ndarray
    inflammation: np.ndarray
    subchondral_bone_adaptation: np.ndarray
    pain_activity_adaptation: np.ndarray
    cartilage_property_fraction: np.ndarray
    domain_warnings: tuple[str, ...] = (
        "Phenomenological OA feedback is not calibrated to longitudinal clinical data.",
    )

    model_type: ClassVar[str] = "phenomenological"
    maturity: ClassVar[str] = "hypothesis_generating"
    calibrated_to_longitudinal_clinical_data: ClassVar[bool] = False
    _keys: ClassVar[tuple[str, ...]] = (
        "time_years",
        "mechanical_exposure",
        "overload",
        "cartilage_degradation",
        "damage",
        "inflammation",
        "subchondral_bone_adaptation",
        "pain_activity_adaptation",
        "cartilage_property_fraction",
    )

    @property
    def damage(self) -> np.ndarray:
        """Legacy alias for ``cartilage_degradation``."""
        return self.cartilage_degradation

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "damage":
            return self.cartilage_degradation
        if key not in self._keys:
            raise KeyError(key)
        value = getattr(self, key)
        if not isinstance(value, np.ndarray):
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return all trajectory arrays, including the legacy ``damage`` alias."""
        return {key: self[key] for key in self}


def simulate_oa_feedback(
    years: float,
    baseline_mechanical_exposure: float = 1.0,
    systemic_modifier: float = 0.0,
    params: OAFeedbackParameters = _DEFAULT_PARAMETERS,
    initial: OAFeedbackInitialState = _DEFAULT_INITIAL_STATE,
    points: int = 250,
) -> OAFeedbackTrajectory:
    """Integrate a bounded, hypothesis-generating OA feedback system.

    ``baseline_mechanical_exposure`` is dimensionless, with 1 used only as the
    model's overload reference.  It is not a universal biological threshold.
    ``systemic_modifier`` is a non-negative normalized inflammatory source per
    year.  Saturating source terms and proportional sink terms make [0, 1]
    forward-invariant for every state; returned bounds are not created by clipping
    an unstable solution.
    """
    years_value = _require_finite(years, "years")
    exposure_value = _require_finite(baseline_mechanical_exposure, "baseline_mechanical_exposure")
    systemic_value = _require_finite(systemic_modifier, "systemic_modifier")
    if years_value <= 0.0:
        raise ValueError("years must be positive")
    if exposure_value < 0.0:
        raise ValueError("baseline_mechanical_exposure must be non-negative")
    if systemic_value < 0.0:
        raise ValueError("systemic_modifier must be non-negative")
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, (int, np.integer)):
        raise ValueError("points must be an integer >= 2")
    if points < 2:
        raise ValueError("points must be an integer >= 2")
    if not isinstance(params, OAFeedbackParameters):
        raise TypeError("params must be an OAFeedbackParameters instance")
    if not isinstance(initial, OAFeedbackInitialState):
        raise TypeError("initial must be an OAFeedbackInitialState instance")

    def drivers(y: np.ndarray) -> tuple[float, float]:
        degradation, _inflammation, bone, pain, property_fraction = y
        load_factor = (
            1.0
            + params.damage_load_amplification * degradation
            + params.bone_load_amplification * bone
            + params.property_load_amplification * (1.0 - property_fraction)
            - params.pain_load_reduction * pain
        )
        mechanical_exposure = exposure_value * load_factor
        return mechanical_exposure, max(mechanical_exposure - 1.0, 0.0)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        degradation, inflammation, bone, pain, property_fraction = y
        _mechanical_exposure, overload = drivers(y)

        degradation_source = (
            params.mech_damage_rate * overload + params.inflammation_damage_rate * inflammation
        )
        d_degradation = degradation_source * (1.0 - degradation) - params.repair_rate * degradation

        inflammation_source = params.damage_inflammation_rate * degradation + systemic_value
        d_inflammation = (
            inflammation_source * (1.0 - inflammation)
            - params.inflammation_resolution_rate * inflammation
        )

        bone_source = (
            params.bone_overload_adaptation_rate * overload
            + params.bone_damage_adaptation_rate * degradation
        )
        d_bone = bone_source * (1.0 - bone) - params.bone_recovery_rate * bone

        pain_source = (
            params.pain_from_damage_rate * degradation
            + params.pain_from_inflammation_rate * inflammation
        )
        d_pain = pain_source * (1.0 - pain) - params.pain_resolution_rate * pain

        property_loss = params.cartilage_property_loss_rate * degradation * property_fraction
        property_recovery = (
            params.cartilage_property_recovery_rate
            * (1.0 - degradation)
            * (1.0 - property_fraction)
        )
        d_property_fraction = property_recovery - property_loss

        return np.array(
            [d_degradation, d_inflammation, d_bone, d_pain, d_property_fraction],
            dtype=float,
        )

    t_eval = np.linspace(0.0, years_value, int(points))
    sol = solve_ivp(
        rhs,
        (0.0, years_value),
        [
            initial.cartilage_degradation,
            initial.inflammation,
            initial.subchondral_bone_adaptation,
            initial.pain_activity_adaptation,
            initial.cartilage_property_fraction,
        ],
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    if not np.all(np.isfinite(sol.y)):
        raise RuntimeError("OA feedback integration produced non-finite states")

    tolerance = 1e-8
    if np.any(sol.y < -tolerance) or np.any(sol.y > 1.0 + tolerance):
        raise RuntimeError("OA feedback integration violated normalized state bounds")
    # Correct only solver-scale excursions beyond an invariant boundary, never an
    # interior value or a runaway state.
    states = np.where(sol.y < 0.0, 0.0, sol.y)
    states = np.where(states > 1.0, 1.0, states)

    degradation, inflammation, bone, pain, property_fraction = states
    load_factor = (
        1.0
        + params.damage_load_amplification * degradation
        + params.bone_load_amplification * bone
        + params.property_load_amplification * (1.0 - property_fraction)
        - params.pain_load_reduction * pain
    )
    mechanical_exposure = exposure_value * load_factor
    overload = np.maximum(mechanical_exposure - 1.0, 0.0)

    return OAFeedbackTrajectory(
        time_years=sol.t,
        mechanical_exposure=mechanical_exposure,
        overload=overload,
        cartilage_degradation=degradation,
        inflammation=inflammation,
        subchondral_bone_adaptation=bone,
        pain_activity_adaptation=pain,
        cartilage_property_fraction=property_fraction,
        domain_warnings=tuple(
            [
                "Phenomenological OA feedback is not calibrated to longitudinal clinical data.",
                *(
                    [
                        "Mechanical exposure exceeds the unit reference; that reference is a "
                        "model convention, not a universal biological threshold."
                    ]
                    if exposure_value > 1.0
                    else []
                ),
                *(
                    [
                        "The simulated horizon exceeds 20 years; long-horizon trajectories are "
                        "hypothesis-generating extrapolations."
                    ]
                    if years_value > 20.0
                    else []
                ),
            ]
        ),
    )
