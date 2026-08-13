import numpy as np
import pandas as pd
import pytest

from kneemechbridge.multiscale import SimulationConfig
from kneemechbridge.surrogate import (
    FEATURES,
    SurrogateOODWarning,
    train_surrogate,
)
from kneemechbridge.uncertainty import monte_carlo, sensitivity_summary, summarize


@pytest.fixture(scope="module")
def benchmark():
    return train_surrogate(SimulationConfig(), n_samples=800, seed=5)


def test_monte_carlo_reproducible_with_explicit_metadata():
    config = SimulationConfig()
    first = monte_carlo(config, n=30, seed=3)
    second = monte_carlo(config, n=30, seed=3)

    pd.testing.assert_frame_equal(first, second, check_exact=True)
    metadata = first.attrs["uncertainty"]
    assert metadata["seed"] == 3
    assert metadata["sample_count"] == 30
    assert metadata["calibrated"] is False
    assert metadata["independent_inputs"] is True
    distribution_names = {item["variable"] for item in metadata["distributions"]}
    assert {"loading_scale", "cartilage_thickness_mm"} <= distribution_names
    assert "not a clinical confidence or credible interval" in metadata["interval_interpretation"]


def test_uncertainty_propagates_from_joint_to_cell_when_enabled():
    samples = monte_carlo(
        SimulationConfig(allow_heuristic_cell_transfer=True),
        n=80,
        seed=13,
    )

    propagated = [
        "loading_scale",
        "contact_force_n",
        "cartilage_thickness_mm",
        "fluid_pressure_mpa",
        "membrane_tension_mn_m",
        "piezo_open_probability",
    ]
    assert np.all(np.isfinite(samples[propagated].to_numpy(dtype=float)))
    assert samples["contact_force_n"].std() > 0
    assert samples["cartilage_thickness_mm"].std() > 0
    assert samples["membrane_tension_mn_m"].std() > 0


def test_zero_cv_preserves_configured_positive_inputs():
    config = SimulationConfig(
        contact_area_mm2=1234.0,
        loading_scale=1.2,
        cartilage_thickness_mm=2.4,
    )
    samples = monte_carlo(
        config,
        n=10,
        seed=2,
        area_cv=0,
        loading_scale_cv=0,
        thickness_cv=0,
    )
    assert np.all(samples["contact_area_mm2"] == config.contact_area_mm2)
    assert np.all(samples["loading_scale"] == config.loading_scale)
    assert np.all(samples["cartilage_thickness_mm"] == config.cartilage_thickness_mm)


@pytest.mark.parametrize(
    ("config", "kwargs", "message"),
    [
        (SimulationConfig(), {"n": 0}, "positive integer"),
        (SimulationConfig(), {"seed": -1}, "non-negative integer"),
        (SimulationConfig(), {"area_cv": np.nan}, "finite"),
        (SimulationConfig(), {"loading_scale_cv": -0.1}, "non-negative"),
        (SimulationConfig(), {"thickness_cv": np.inf}, "finite"),
    ],
)
def test_monte_carlo_rejects_invalid_inputs(config, kwargs, message):
    arguments = {"n": 5}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        monte_carlo(config, **arguments)


def test_monte_carlo_defensively_rejects_nonfinite_base_config():
    config = SimulationConfig()
    object.__setattr__(config, "contact_area_mm2", np.nan)
    with pytest.raises(ValueError, match="finite"):
        monte_carlo(config, n=5)


def test_summary_quantile_order_and_interpretation():
    summary = summarize(monte_carlo(SimulationConfig(), n=100, seed=1))
    assert np.all(summary["q05"] <= summary["median"])
    assert np.all(summary["median"] <= summary["q95"])
    assert "not a calibrated" in summary.attrs["interval_interpretation"]


@pytest.mark.parametrize(
    "samples",
    [
        pd.DataFrame({"x": []}),
        pd.DataFrame({"x": ["not numeric"]}),
        pd.DataFrame({"x": [np.inf]}),
    ],
)
def test_summary_rejects_empty_or_nonfinite_values(samples):
    with pytest.raises(ValueError):
        summarize(samples, columns=["x"])


def test_summary_reports_unknown_column_clearly():
    with pytest.raises(KeyError, match="Unknown sample column"):
        summarize(pd.DataFrame({"x": [1.0]}), columns=["missing"])


def test_spearman_sensitivity_recovers_monotonic_loading_relation():
    samples = monte_carlo(SimulationConfig(), n=120, seed=17)
    sensitivity = sensitivity_summary(
        samples,
        inputs=["loading_scale"],
        outputs=["contact_force_n"],
    )
    assert sensitivity.loc[0, "spearman_rho"] == pytest.approx(1.0)
    assert sensitivity.loc[0, "status"] == "estimated"
    assert "not a causal" in sensitivity.attrs["interpretation"]


def test_surrogate_has_high_parent_model_fidelity_and_required_metrics(benchmark):
    assert benchmark.r2 > 0.90
    assert benchmark.mae >= 0
    assert benchmark.rmse >= benchmark.mae
    assert benchmark.train_n + benchmark.test_n == 800
    assert benchmark.feature_names == FEATURES
    assert set(benchmark.training_bounds) == set(FEATURES)
    assert benchmark.scenario_context["activity"] == "level_walking"


@pytest.mark.parametrize("target", ["contact_area_mm2", "cartilage_modulus_mpa"])
def test_surrogate_rejects_target_feature_leakage(target):
    with pytest.raises(ValueError, match="Target leakage"):
        train_surrogate(SimulationConfig(), target=target, n_samples=20)


def test_surrogate_restricts_targets_and_requires_enough_samples():
    with pytest.raises(ValueError, match="Unsupported surrogate target"):
        train_surrogate(SimulationConfig(), target="activity", n_samples=20)
    with pytest.raises(ValueError, match="n_samples"):
        train_surrogate(SimulationConfig(), n_samples=7)


def test_surrogate_training_is_reproducible():
    config = SimulationConfig()
    first = train_surrogate(config, n_samples=200, seed=11)
    second = train_surrogate(config, n_samples=200, seed=11)
    frame = pd.DataFrame(
        {name: [sum(first.training_bounds[name]) / 2] for name in first.feature_names}
    )

    assert first.r2 == second.r2
    assert first.mae == second.mae
    assert first.rmse == second.rmse
    np.testing.assert_array_equal(first.predict(frame), second.predict(frame))


def test_surrogate_flags_range_based_ood_and_validates_features(benchmark):
    midpoint = pd.DataFrame(
        {name: [sum(benchmark.training_bounds[name]) / 2] for name in benchmark.feature_names}
    )
    assert not benchmark.out_of_distribution_mask(midpoint).any()
    assert np.all(np.isfinite(benchmark.predict(midpoint)))

    ood = midpoint.copy()
    feature = benchmark.feature_names[0]
    high = benchmark.training_bounds[feature][1]
    ood.loc[0, feature] = high + max(abs(high), 1.0)
    assert benchmark.out_of_distribution_mask(ood).tolist() == [True]
    assert any("outside" in message for message in benchmark.domain_warnings(ood))
    assert any("not biological" in message for message in benchmark.domain_warnings(midpoint))
    with pytest.warns(SurrogateOODWarning, match="outside"):
        benchmark.predict(ood)

    with pytest.raises(ValueError, match="Missing surrogate features"):
        benchmark.predict(midpoint.drop(columns=[feature]))
    invalid = midpoint.copy()
    invalid.loc[0, feature] = np.inf
    with pytest.raises(ValueError, match="numeric and finite"):
        benchmark.predict(invalid)
