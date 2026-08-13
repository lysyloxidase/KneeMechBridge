from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from kneemechbridge.digital_shadow import (
    DigitalShadow,
    DigitalTwinMaturity,
    Observation,
)


def test_assimilation_matches_analytical_scalar_gaussian_posterior():
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    shadow = DigitalShadow()
    shadow.initialise("x", 1.0, 1.0, timestamp=timestamp)
    after = shadow.assimilate(Observation("x", 3.0, 0.5, timestamp=timestamp + timedelta(days=1)))

    assert after.value == pytest.approx(2.6)
    assert after.variance == pytest.approx(0.2)
    assert after.uncertainty_sd == pytest.approx(0.2**0.5)
    assert after.updated_at == timestamp + timedelta(days=1)
    with pytest.raises(FrozenInstanceError):
        after.value = 0.0


def test_process_variance_prediction_and_update_are_explicit():
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    shadow = DigitalShadow(process_variance=0.25)
    shadow.initialise("x", 1.0, 1.0, timestamp=timestamp)

    predicted = shadow.predict("x", timestamp=timestamp + timedelta(days=1))
    assert predicted.value == 1.0
    assert predicted.variance == pytest.approx(1.25)

    after = shadow.assimilate(Observation("x", 1.0, 1.0, timestamp=timestamp + timedelta(days=2)))
    # Assimilation represents another interval, so it first adds the default 0.25.
    assert after.variance == pytest.approx(0.6)


def test_positive_process_variance_prevents_repeated_observation_variance_collapse():
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    shadow = DigitalShadow(process_variance=0.1)
    shadow.initialise("x", 1.0, 1.0, timestamp=timestamp)
    for day in range(1, 101):
        shadow.assimilate(Observation("x", 1.0, 0.5, timestamp=timestamp + timedelta(days=day)))
    assert shadow.state("x").variance > 0.0


def test_maturity_is_derived_from_history_and_remains_conservative():
    assert {level.value for level in DigitalTwinMaturity} == {
        "static_model",
        "digital_shadow",
        "research_twin",
        "clinically_validated_twin",
    }

    shadow = DigitalShadow()
    empty = shadow.maturity_report()
    assert shadow.maturity is DigitalTwinMaturity.STATIC_MODEL
    assert empty["label"] == "static_model"
    assert empty["data_assimilation"] is False
    assert empty["repeated_state_update"] is False

    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    shadow.assimilate(Observation("x", 1.0, 0.2, timestamp=timestamp))
    once = shadow.maturity_report()
    assert shadow.maturity is DigitalTwinMaturity.DIGITAL_SHADOW
    assert once["data_assimilation"] is True
    assert once["repeated_state_update"] is False

    shadow.assimilate(Observation("x", 1.1, 0.2, timestamp=timestamp + timedelta(days=1)))
    repeated = shadow.maturity_report()
    assert repeated["repeated_state_update"] is True
    assert repeated["repeated_patient_state_update"] is True
    assert repeated["counterfactual_prediction"] is False
    assert repeated["prospective_external_validation"] is False
    assert repeated["label"] == "digital_shadow"
    assert repeated["label"] != DigitalTwinMaturity.CLINICALLY_VALIDATED_TWIN.value


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DigitalShadow(process_variance=-1.0),
        lambda: DigitalShadow(process_variance=float("nan")),
        lambda: DigitalShadow(process_variance=float("inf")),
        lambda: Observation("", 1.0, 0.1),
        lambda: Observation("x", float("nan"), 0.1),
        lambda: Observation("x", float("inf"), 0.1),
        lambda: Observation("x", 1.0, 0.0),
        lambda: Observation("x", 1.0, float("nan")),
        lambda: Observation("x", 1.0, float("inf")),
        lambda: Observation("x", 1.0, 0.1, timestamp=datetime(2026, 1, 1)),
    ],
)
def test_invalid_shadow_and_observation_inputs_are_rejected(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    ("name", "value", "uncertainty_sd"),
    [
        ("", 1.0, 0.1),
        ("x", float("nan"), 0.1),
        ("x", 1.0, 0.0),
        ("x", 1.0, float("inf")),
    ],
)
def test_invalid_prior_inputs_are_rejected(name, value, uncertainty_sd):
    with pytest.raises(ValueError):
        DigitalShadow().initialise(name, value, uncertainty_sd)


def test_out_of_order_observation_and_prediction_are_rejected():
    timestamp = datetime(2026, 1, 2, tzinfo=UTC)
    shadow = DigitalShadow()
    shadow.initialise("x", 1.0, 0.2, timestamp=timestamp)

    with pytest.raises(ValueError, match="observation timestamp"):
        shadow.assimilate(Observation("x", 1.1, 0.2, timestamp=timestamp - timedelta(days=1)))
    with pytest.raises(ValueError, match="prediction timestamp"):
        shadow.predict("x", timestamp=timestamp - timedelta(days=1))


def test_assimilate_requires_an_observation():
    with pytest.raises(TypeError, match="Observation"):
        DigitalShadow().assimilate(object())
