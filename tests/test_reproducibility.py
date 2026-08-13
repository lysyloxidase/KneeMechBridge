import json
from datetime import UTC, datetime

import numpy as np
import pytest

from kneemechbridge.evidence import ValidationStage
from kneemechbridge.multiscale import MultiscaleKneeModel, SimulationConfig
from kneemechbridge.reproducibility import ReproducibilityMetadata


def test_simulation_exposes_structured_domain_warnings():
    result = MultiscaleKneeModel().simulate(SimulationConfig())
    codes = {warning.code for warning in result.domain_warnings}

    assert "activity_population_scope" in codes
    assert "effective_area_not_local_field" in codes
    assert "cell_transfer_not_evaluated" in codes
    assert all(warning.stage in ValidationStage for warning in result.domain_warnings)
    assert result.warnings == tuple(warning.message for warning in result.domain_warnings)


def test_heuristic_and_linear_strain_warnings_are_programmatic():
    result = MultiscaleKneeModel().simulate(
        SimulationConfig(
            activity="deep_knee_bend",
            contact_area_mm2=200.0,
            elapsed_loading_s=100_000.0,
            allow_heuristic_cell_transfer=True,
        )
    )
    codes = {warning.code for warning in result.domain_warnings}

    assert "linear_strain_domain_exceeded" in codes
    assert "heuristic_cell_transfer_enabled" in codes


def test_recorded_simulation_round_trips_as_strict_json(tmp_path):
    result = MultiscaleKneeModel().simulate(
        SimulationConfig(activity="two_leg_stance"),
        record_reproducibility=True,
        random_seed=np.int64(17),
    )

    assert result.reproducibility is not None
    assert result.reproducibility.random_seed == 17
    assert result.reproducibility.python_version
    assert dict(result.reproducibility.dependency_versions)["numpy"] != "not-installed"
    assert result.reproducibility.validation_maturity
    assert result.reproducibility.input_parameters["activity"] == "two_leg_stance"
    assert result.reproducibility.model_configuration["model_registry_schema"] == "1.0.0"
    assert "activity_tkr_loading" in result.reproducibility.model_configuration["active_model_ids"]

    payload = json.loads(result.to_json())
    assert payload["reproducibility"]["random_seed"] == 17
    assert payload["outputs"]["activity"] == "two_leg_stance"
    assert payload["domain_warnings"]

    path = result.save_json(tmp_path / "nested" / "simulation.json")
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def test_reproducibility_metadata_rejects_invalid_seed_and_naive_time():
    common = {
        "model_configuration": {},
        "input_parameters": {},
        "warnings": (),
        "validation_maturity": {},
    }
    with pytest.raises(ValueError, match="random_seed"):
        ReproducibilityMetadata.capture(**common, random_seed=-1)
    with pytest.raises(ValueError, match="timezone-aware"):
        ReproducibilityMetadata.capture(**common, timestamp=datetime(2026, 1, 1))

    aware = ReproducibilityMetadata.capture(
        **common,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert aware.timestamp_utc == "2026-01-01T00:00:00+00:00"


def test_reproducibility_metadata_is_opt_in():
    assert MultiscaleKneeModel().simulate(SimulationConfig()).reproducibility is None
