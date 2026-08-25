from pathlib import Path

import pandas as pd
import pytest

from kneemechbridge.activities import ACTIVITY_LOADS, ActivityLoad
from kneemechbridge.evidence import DEFAULT_VALIDATION_LADDER
from kneemechbridge.parameters import PARAMETER_RANGES, MechanicalParameters, Range

ROOT = Path(__file__).resolve().parents[1]


def test_activity_csv_and_runtime_values_are_synchronized():
    frame = pd.read_csv(ROOT / "data" / "activity_loads.csv").set_index("activity")
    assert set(frame.index) == set(ACTIVITY_LOADS)
    for key, activity in ACTIVITY_LOADS.items():
        assert activity.key == key
        assert activity.mean_peak_force_percent_bw == pytest.approx(
            frame.loc[key, "mean_peak_force_percent_bw"]
        )
        assert activity.reference_id == frame.loc[key, "reference_id"]
        assert activity.source_doi == frame.loc[key, "source_doi"]
        assert "five instrumented TKR subjects" in frame.loc[key, "population_scope"]


def test_activity_mapping_is_read_only():
    with pytest.raises(TypeError):
        ACTIVITY_LOADS["invented"] = ACTIVITY_LOADS["level_walking"]


def test_activity_metadata_is_validated():
    with pytest.raises(ValueError, match="source_doi"):
        ActivityLoad("x", "X", 100.0, "qualified", source_doi="not-a-doi")


def test_validation_csv_and_runtime_have_same_ordered_scales():
    frame = pd.read_csv(ROOT / "data" / "evidence_ladder.csv")
    assert frame["stage"].tolist() == [gate.stage.value for gate in DEFAULT_VALIDATION_LADDER]


def test_active_parameter_ranges_match_reference_csv():
    frame = pd.read_csv(ROOT / "data" / "parameter_ranges.csv")
    assert set(frame["source_status"]) == {"pending_row_level_source_mapping"}
    assert frame["source_ids"].isna().all()
    mappings = {
        ("cartilage", "aggregate_equilibrium_modulus"): "cartilage_modulus_mpa",
        ("cartilage", "hydraulic_permeability"): "cartilage_permeability_m4_ns",
        ("cartilage", "fluid_volume_fraction"): "cartilage_fluid_fraction",
        ("chondrocyte", "youngs_modulus"): "chondrocyte_modulus_kpa",
        ("pericellular_matrix", "youngs_modulus"): "pcm_modulus_kpa",
    }
    for (material, parameter), runtime_name in mappings.items():
        row = frame[(frame["material"] == material) & (frame["parameter"] == parameter)].iloc[0]
        runtime_range = PARAMETER_RANGES[runtime_name]
        assert runtime_range.low == pytest.approx(row["min_value"])
        assert runtime_range.high == pytest.approx(row["max_value"])


def test_range_validation_and_outside_range_warning():
    with pytest.raises(ValueError):
        Range(2.0, 1.0, "MPa")
    assert PARAMETER_RANGES["cartilage_modulus_mpa"].contains(1.0)
    params = MechanicalParameters(cartilage_modulus_mpa=3.0)
    assert any("cartilage_modulus_mpa" in item for item in params.representative_range_warnings())
