"""Machine-learning surrogate benchmark trained on synthetic mechanistic outputs."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .multiscale import SimulationConfig
from .uncertainty import monte_carlo

FEATURES = (
    "cartilage_modulus_mpa",
    "cartilage_permeability_m4_ns",
    "cartilage_fluid_fraction",
    "contact_area_mm2",
    "loading_scale",
    "cartilage_thickness_mm",
)

SUPPORTED_TARGETS = (
    "contact_force_n",
    "mean_contact_pressure_mpa",
    "consolidation_time_s",
    "fluid_support_fraction",
    "fluid_pressure_mpa",
    "solid_stress_mpa",
    "apparent_solid_strain",
    "darcy_flux_m_s",
    "membrane_tension_mn_m",
    "piezo_open_probability",
    "trpv4_open_probability",
)

MIN_SURROGATE_SAMPLES = 8


class SurrogateOODWarning(UserWarning):
    """Warning emitted for rows outside the axis-aligned training range."""


@dataclass
class SurrogateBenchmark:
    """Held-out fidelity benchmark and safe prediction wrapper.

    The metrics quantify reproduction of the configured parent simulation only.
    They do not establish biological correctness or clinical validity.
    """

    model: ExtraTreesRegressor
    target: str
    r2: float
    mae: float
    train_n: int
    test_n: int
    rmse: float = float("nan")
    feature_names: tuple[str, ...] = FEATURES
    training_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    scenario_context: dict[str, float | int | str | bool] = field(default_factory=dict)
    uncertainty_metadata: dict[str, object] = field(default_factory=dict)

    def _validated_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        if frame.empty:
            raise ValueError("frame must contain at least one row")
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing surrogate features: {', '.join(missing)}")
        try:
            features = frame.loc[:, list(self.feature_names)].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Surrogate features must be numeric and finite") from exc
        # ``DataFrame.apply`` is typed dynamically by pandas-stubs even though
        # column-wise ``to_numeric`` deterministically returns a DataFrame here.
        numeric_features = pd.DataFrame(features, copy=False)
        values = numeric_features.to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Surrogate features must be numeric and finite")
        return numeric_features

    def _ood_mask_from_features(self, features: pd.DataFrame) -> np.ndarray:
        missing_bounds = [name for name in self.feature_names if name not in self.training_bounds]
        if missing_bounds:
            raise RuntimeError(
                "Training bounds are unavailable for features: " + ", ".join(missing_bounds)
            )
        mask = np.zeros(len(features), dtype=bool)
        for name in self.feature_names:
            low, high = self.training_bounds[name]
            values = features[name].to_numpy(dtype=float)
            mask |= (values < low) | (values > high)
        return mask

    def out_of_distribution_mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Flag rows outside any axis-aligned feature range seen during training."""
        return self._ood_mask_from_features(self._validated_features(frame))

    def domain_warnings(self, frame: pd.DataFrame) -> tuple[str, ...]:
        """Return explicit validity messages for the requested prediction rows."""
        features = self._validated_features(frame)
        ood_mask = self._ood_mask_from_features(features)
        messages = [
            "Surrogate fidelity metrics describe the synthetic parent model, not biological "
            "or clinical validity."
        ]
        if np.any(ood_mask):
            messages.append(
                f"{int(np.count_nonzero(ood_mask))} of {len(features)} prediction rows are "
                "outside the axis-aligned training support."
            )
        return tuple(messages)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict the parent-model output and warn about simple range-based OOD."""
        features = self._validated_features(frame)
        ood_mask = self._ood_mask_from_features(features)
        if np.any(ood_mask):
            count = int(np.count_nonzero(ood_mask))
            warnings.warn(
                f"{count} of {len(features)} prediction rows are outside the axis-aligned "
                "training range; ExtraTrees extrapolation is not validated.",
                SurrogateOODWarning,
                stacklevel=2,
            )
        predictions = self.model.predict(features)
        if not np.all(np.isfinite(predictions)):
            raise RuntimeError("surrogate produced non-finite predictions")
        return predictions


def _scenario_context(
    config: SimulationConfig, *, seed: int, n_samples: int
) -> dict[str, float | int | str | bool]:
    transfer = config.membrane_transfer
    return {
        "activity": config.activity,
        "body_mass_kg": float(config.body_mass_kg),
        "elapsed_loading_s": float(config.elapsed_loading_s),
        "allow_heuristic_cell_transfer": config.allow_heuristic_cell_transfer,
        "base_contact_area_mm2": float(config.contact_area_mm2),
        "base_loading_scale": float(config.loading_scale),
        "base_cartilage_thickness_mm": float(config.cartilage_thickness_mm),
        "chondrocyte_modulus_kpa": float(config.parameters.chondrocyte_modulus_kpa),
        "pcm_modulus_kpa": float(config.parameters.pcm_modulus_kpa),
        "cell_radius_um": float(transfer.cell_radius_um),
        "coupling_fraction": float(transfer.coupling_fraction),
        "piezo_gamma50_mn_m": float(transfer.piezo_gamma50_mn_m),
        "piezo_slope_mn_m": float(transfer.piezo_slope_mn_m),
        "trpv4_gamma50_mn_m": float(transfer.trpv4_gamma50_mn_m),
        "trpv4_slope_mn_m": float(transfer.trpv4_slope_mn_m),
        "seed": seed,
        "n_samples": n_samples,
    }


def train_surrogate(
    config: SimulationConfig,
    target: str = "fluid_pressure_mpa",
    n_samples: int = 2500,
    seed: int = 42,
) -> SurrogateBenchmark:
    """Train/test an ExtraTrees surrogate on outputs of the reduced mechanistic model.

    High R² here indicates fidelity to the *parent model* only. A surrogate can
    faithfully reproduce its parent simulation while the parent simulation itself
    may still be biologically incorrect or insufficiently validated.
    """
    if target in FEATURES:
        raise ValueError(f"Target leakage: {target!r} is also a surrogate feature")
    if target not in SUPPORTED_TARGETS:
        raise ValueError(
            f"Unsupported surrogate target {target!r}; choose one of: "
            + ", ".join(SUPPORTED_TARGETS)
        )
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, (int, np.integer))
        or n_samples < MIN_SURROGATE_SAMPLES
    ):
        raise ValueError(f"n_samples must be an integer >= {MIN_SURROGATE_SAMPLES}")

    sample_count = int(n_samples)
    data = monte_carlo(config, n=sample_count, seed=seed)
    required_columns = [*FEATURES, target]
    missing = [name for name in required_columns if name not in data.columns]
    if missing:
        raise ValueError(f"Generated data are missing columns: {', '.join(missing)}")
    try:
        numeric = data.loc[:, required_columns].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Generated surrogate features and target must be numeric") from exc
    if not np.all(np.isfinite(numeric.to_numpy(dtype=float))):
        raise ValueError(
            f"Target {target!r} is unavailable or generated data contain non-finite values"
        )

    features = numeric.loc[:, list(FEATURES)]
    target_values = numeric[target]
    if target_values.nunique() < 2:
        raise ValueError(f"Target {target!r} must contain at least two distinct values")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target_values,
        test_size=0.25,
        random_state=seed,
    )
    if len(x_test) < 2:
        raise ValueError("Held-out test set must contain at least two samples")

    model = ExtraTreesRegressor(
        n_estimators=250,
        random_state=seed,
        n_jobs=1,
        min_samples_leaf=2,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError("surrogate produced non-finite held-out predictions")

    r2 = float(r2_score(y_test, predictions))
    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    if not np.all(np.isfinite([r2, mae, rmse])):
        raise RuntimeError("surrogate fidelity metrics are non-finite")

    training_bounds = {
        name: (float(x_train[name].min()), float(x_train[name].max())) for name in FEATURES
    }
    return SurrogateBenchmark(
        model=model,
        target=target,
        r2=r2,
        mae=mae,
        train_n=len(x_train),
        test_n=len(x_test),
        rmse=rmse,
        feature_names=FEATURES,
        training_bounds=training_bounds,
        scenario_context=_scenario_context(config, seed=int(seed), n_samples=sample_count),
        uncertainty_metadata=dict(data.attrs.get("uncertainty", {})),
    )
