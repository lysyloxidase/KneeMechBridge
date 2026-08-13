import numpy as np
import pytest

from kneemechbridge.activities import ACTIVITY_LOADS
from kneemechbridge.evidence import ValidationStage, ValidationStatus
from kneemechbridge.multiscale import (
    MembraneTransferConfig,
    MultiscaleKneeModel,
    SimulationConfig,
)
from kneemechbridge.parameters import MechanicalParameters


def test_activity_table_values():
    assert ACTIVITY_LOADS["stair_descent"].mean_peak_force_percent_bw == 346
    assert ACTIVITY_LOADS["two_leg_stance"].mean_peak_force_percent_bw == 107


def test_level_walking_contact_force_matches_bw_multiplier():
    cfg = SimulationConfig(body_mass_kg=75, activity="level_walking")
    result = MultiscaleKneeModel().simulate(cfg)
    expected = 75 * 9.80665 * 2.61
    assert result.contact_force_n == pytest.approx(expected)


def test_default_pipeline_withholds_cell_transfer():
    result = MultiscaleKneeModel().simulate(SimulationConfig())
    assert result.membrane_tension_mn_m is None
    assert result.piezo_open_probability is None
    assert result.trpv4_open_probability is None


def test_heuristic_cell_transfer_is_bounded():
    cfg = SimulationConfig(allow_heuristic_cell_transfer=True, activity="stair_descent")
    result = MultiscaleKneeModel().simulate(cfg)
    assert result.membrane_tension_mn_m is not None
    assert 0 <= result.piezo_open_probability <= 1
    assert 0 <= result.trpv4_open_probability <= 1


def test_more_contact_area_reduces_mean_pressure():
    model = MultiscaleKneeModel()
    a = model.simulate(SimulationConfig(contact_area_mm2=800)).mean_contact_pressure_mpa
    b = model.simulate(SimulationConfig(contact_area_mm2=1600)).mean_contact_pressure_mpa
    assert np.isclose(a, 2 * b)


def test_pressure_partition_and_linear_strain_identity():
    cfg = SimulationConfig()
    result = MultiscaleKneeModel().simulate(cfg)
    assert result.fluid_pressure_mpa + result.solid_stress_mpa == pytest.approx(
        result.mean_contact_pressure_mpa
    )
    assert result.apparent_solid_strain == pytest.approx(
        result.solid_stress_mpa / cfg.parameters.cartilage_aggregate_modulus_mpa
    )


def test_fluid_support_decays_and_solid_stress_increases_with_time():
    model = MultiscaleKneeModel()
    early = model.simulate(SimulationConfig(elapsed_loading_s=0.0))
    late = model.simulate(SimulationConfig(elapsed_loading_s=1000.0))
    assert early.fluid_support_fraction > late.fluid_support_fraction
    assert early.solid_stress_mpa < late.solid_stress_mpa


def test_zero_loading_has_zero_mechanical_outputs():
    result = MultiscaleKneeModel().simulate(SimulationConfig(loading_scale=0.0))
    assert result.contact_force_n == 0.0
    assert result.mean_contact_pressure_mpa == 0.0
    assert result.fluid_pressure_mpa == 0.0
    assert result.solid_stress_mpa == 0.0
    assert result.apparent_solid_strain == 0.0
    assert result.darcy_flux_m_s == 0.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("body_mass_kg", np.nan),
        ("body_mass_kg", np.inf),
        ("loading_scale", -1.0),
        ("contact_area_mm2", 0.0),
        ("cartilage_thickness_mm", -1.0),
        ("elapsed_loading_s", -0.1),
    ],
)
def test_simulation_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        SimulationConfig(**{field: value})


@pytest.mark.parametrize(
    "parameters",
    [
        {"cartilage_modulus_mpa": 0.0},
        {"cartilage_permeability_m4_ns": -1e-15},
        {"cartilage_fluid_fraction": 1.1},
        {"chondrocyte_modulus_kpa": np.nan},
    ],
)
def test_mechanical_parameters_reject_invalid_values(parameters):
    with pytest.raises(ValueError):
        MechanicalParameters(**parameters)


def test_membrane_transfer_rejects_negative_coupling():
    with pytest.raises(ValueError):
        MembraneTransferConfig(coupling_fraction=-0.1)


def test_validation_is_runtime_specific_and_does_not_jump_scales():
    model = MultiscaleKneeModel()
    default = model.simulate(SimulationConfig())
    heuristic = model.simulate(SimulationConfig(allow_heuristic_cell_transfer=True))
    default_status = {gate.stage: gate.status for gate in default.validation_gates}
    heuristic_status = {gate.stage: gate.status for gate in heuristic.validation_gates}
    assert default_status[ValidationStage.CHONDRON] == ValidationStatus.NOT_EVALUATED
    assert heuristic_status[ValidationStage.CHONDRON] == ValidationStatus.UNCALIBRATED
    assert heuristic_status[ValidationStage.CELL] == ValidationStatus.ILLUSTRATIVE
    assert heuristic_status[ValidationStage.TURNOVER] == ValidationStatus.NOT_EVALUATED
    assert heuristic_status[ValidationStage.CLINICAL_PROGRESSION] == ValidationStatus.NOT_EVALUATED


def test_typed_stage_metadata_is_ordered_and_complete():
    result = MultiscaleKneeModel().simulate(SimulationConfig())
    assert [metadata.stage for metadata in result.stage_metadata()] == [
        ValidationStage.WHOLE_JOINT,
        ValidationStage.TISSUE,
        ValidationStage.CHONDRON,
        ValidationStage.CELL,
        ValidationStage.TURNOVER,
    ]
    assert all(metadata.units for metadata in result.stage_metadata())
    assert result.turnover.net_matrix_turnover is None
    assert "Withheld" in result.turnover.reason
