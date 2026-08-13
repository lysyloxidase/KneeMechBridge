from collections.abc import Mapping

import numpy as np
import pytest

from kneemechbridge.oa_feedback import (
    OAFeedbackInitialState,
    OAFeedbackParameters,
    OAFeedbackTrajectory,
    simulate_oa_feedback,
)


def test_oa_feedback_outputs_are_typed_bounded_and_backward_compatible():
    out = simulate_oa_feedback(5, baseline_mechanical_exposure=1.2, systemic_modifier=0.01)

    assert isinstance(out, OAFeedbackTrajectory)
    assert isinstance(out, Mapping)
    assert out["damage"] is out.cartilage_degradation
    assert out.model_type == "phenomenological"
    assert out.maturity == "hypothesis_generating"
    assert out.calibrated_to_longitudinal_clinical_data is False
    assert any("not calibrated" in warning for warning in out.domain_warnings)
    assert any("not a universal" in warning for warning in out.domain_warnings)

    bounded = [
        "cartilage_degradation",
        "inflammation",
        "subchondral_bone_adaptation",
        "pain_activity_adaptation",
        "cartilage_property_fraction",
    ]
    for key in bounded:
        assert np.all(np.isfinite(out[key]))
        assert out[key].min() >= 0.0
        assert out[key].max() <= 1.0
    assert np.all(out["mechanical_exposure"] >= 0.0)
    assert np.allclose(out["overload"], np.maximum(out["mechanical_exposure"] - 1.0, 0.0))


def test_zero_insult_is_an_equilibrium():
    initial = OAFeedbackInitialState(
        damage=0.0,
        inflammation=0.0,
        pain_activity_adaptation=0.0,
        subchondral_bone_adaptation=0.0,
        cartilage_property_fraction=1.0,
    )
    out = simulate_oa_feedback(
        100,
        baseline_mechanical_exposure=0.0,
        systemic_modifier=0.0,
        initial=initial,
    )

    for key in [
        "cartilage_degradation",
        "inflammation",
        "subchondral_bone_adaptation",
        "pain_activity_adaptation",
    ]:
        assert np.array_equal(out[key], np.zeros_like(out[key]))
    assert np.array_equal(
        out["cartilage_property_fraction"],
        np.ones_like(out["cartilage_property_fraction"]),
    )


def test_strong_long_horizon_feedback_remains_invariant_without_saturation_clipping():
    out = simulate_oa_feedback(
        200,
        baseline_mechanical_exposure=2.0,
        systemic_modifier=0.1,
        points=500,
    )

    for key in [
        "cartilage_degradation",
        "inflammation",
        "subchondral_bone_adaptation",
        "pain_activity_adaptation",
        "cartilage_property_fraction",
    ]:
        assert np.all((out[key] >= 0.0) & (out[key] <= 1.0))
        assert not np.any(out[key] == 1.0)


def test_higher_mechanical_exposure_increases_cartilage_degradation():
    low = simulate_oa_feedback(20, baseline_mechanical_exposure=0.8)
    high = simulate_oa_feedback(20, baseline_mechanical_exposure=1.6)
    assert high.cartilage_degradation[-1] > low.cartilage_degradation[-1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"years": 0.0}, "years"),
        ({"years": float("nan")}, "years"),
        ({"years": float("inf")}, "years"),
        ({"years": 1.0, "baseline_mechanical_exposure": -0.1}, "mechanical_exposure"),
        ({"years": 1.0, "baseline_mechanical_exposure": float("nan")}, "mechanical_exposure"),
        ({"years": 1.0, "systemic_modifier": -0.1}, "systemic_modifier"),
        ({"years": 1.0, "systemic_modifier": float("inf")}, "systemic_modifier"),
        ({"years": 1.0, "points": 1}, "points"),
        ({"years": 1.0, "points": 2.5}, "points"),
        ({"years": 1.0, "points": True}, "points"),
    ],
)
def test_invalid_simulation_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate_oa_feedback(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mech_damage_rate": -0.1},
        {"repair_rate": float("nan")},
        {"bone_recovery_rate": float("inf")},
        {"pain_load_reduction": 1.01},
    ],
)
def test_invalid_phenomenological_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OAFeedbackParameters(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"damage": -0.1},
        {"inflammation": 1.1},
        {"subchondral_bone_adaptation": float("nan")},
        {"pain_activity_adaptation": float("inf")},
        {"cartilage_property_fraction": -0.01},
    ],
)
def test_invalid_initial_states_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OAFeedbackInitialState(**kwargs)
