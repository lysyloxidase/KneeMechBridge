import math

import numpy as np
import pytest

from kneemechbridge.equations import (
    ScientificDomainWarning,
    bone_density_rate,
    channel_open_probability,
    conical_indentation_force,
    consolidation_time_s,
    darcy_flux,
    finite_growth_decomposition,
    floating_axis,
    generalized_loads,
    hertz_contact_radius,
    hertz_peak_pressure,
    hgo_strain_energy,
    hill_muscle_force,
    micropipette_modulus,
    newton_euler_force,
    newton_euler_moment,
    qlv_stress,
    spherical_indentation_force,
    standard_linear_solid_relaxation,
    static_muscle_optimization,
)


def test_floating_axis_has_expected_orientation_and_batch_normalization():
    e1 = np.array([[1e-20, 0.0, 0.0], [0.0, 2.0, 0.0]])
    e3 = np.array([[0.0, 0.0, 1e-20], [0.0, 0.0, 3.0]])

    e2 = floating_axis(e1, e3)

    np.testing.assert_allclose(e2, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    np.testing.assert_allclose(np.linalg.norm(e2, axis=-1), 1.0)
    np.testing.assert_allclose(np.sum(e2 * e1, axis=-1), 0.0)
    np.testing.assert_allclose(np.sum(e2 * e3, axis=-1), 0.0)


def test_floating_axis_broadcasts_one_axis_across_a_batch():
    e1 = np.array([1.0, 0.0, 0.0])
    e3 = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    np.testing.assert_allclose(
        floating_axis(e1, e3),
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )


@pytest.mark.parametrize(
    ("e1", "e3"),
    [
        ([1, 0, 0], [2, 0, 0]),
        ([0, 0, 0], [0, 0, 1]),
        ([1, 0], [0, 1]),
        ([np.nan, 0, 0], [0, 0, 1]),
    ],
)
def test_floating_axis_rejects_invalid_axes(e1, e3):
    with pytest.raises(ValueError):
        floating_axis(e1, e3)


def test_newton_euler_force_supports_batches_and_zero_mass():
    acceleration = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    np.testing.assert_allclose(newton_euler_force(2.0, acceleration), 2.0 * acceleration)
    np.testing.assert_allclose(newton_euler_force(0.0, acceleration), 0.0)


@pytest.mark.parametrize(
    ("mass", "acceleration"),
    [(-1.0, [1, 2, 3]), (1.0, [1, 2]), (np.nan, [1, 2, 3])],
)
def test_newton_euler_force_rejects_invalid_inputs(mass, acceleration):
    with pytest.raises(ValueError):
        newton_euler_force(mass, acceleration)


def test_newton_euler_moment_includes_gyroscopic_term():
    inertia = np.diag([2.0, 3.0, 4.0])
    moment = newton_euler_moment(inertia, [0, 0, 0], [1, 2, 3])
    np.testing.assert_allclose(moment, [6.0, -6.0, 2.0])


def test_newton_euler_moment_broadcasts_inertia_and_vectors():
    inertia = np.stack([np.eye(3), 2.0 * np.eye(3)])
    alpha = np.array([1.0, 2.0, 3.0])
    omega = np.zeros((2, 3))
    np.testing.assert_allclose(
        newton_euler_moment(inertia, alpha, omega),
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]],
    )


@pytest.mark.parametrize(
    "inertia",
    [
        np.ones((2, 3)),
        np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.diag([1.0, 1.0, -1.0]),
    ],
)
def test_newton_euler_moment_rejects_invalid_inertia(inertia):
    with pytest.raises(ValueError):
        newton_euler_moment(inertia, [0, 0, 0], [0, 0, 0])


def test_generalized_loads_known_case_and_batch_broadcast():
    mass = np.stack([2.0 * np.eye(2), 3.0 * np.eye(2)])
    coriolis = np.eye(2)
    acceleration = np.array([[1.0, 2.0], [1.0, 2.0]])
    velocity = np.array([0.5, 0.25])
    gravity = np.array([3.0, 4.0])
    np.testing.assert_allclose(
        generalized_loads(mass, acceleration, coriolis, velocity, gravity),
        [[5.5, 8.25], [6.5, 10.25]],
    )


def test_generalized_loads_rejects_silent_column_broadcast():
    with pytest.raises(ValueError, match="G must have shape"):
        generalized_loads(np.eye(2), [1, 2], np.eye(2), [0, 0], [[3], [4]])


def test_static_muscle_optimization_matches_quadratic_solution():
    moment_arms = np.array([0.04, 0.03])
    max_forces = np.array([1500.0, 1000.0])
    activations = static_muscle_optimization(moment_arms, max_forces, 45.0)
    np.testing.assert_allclose(activations, [0.6, 0.3], atol=1e-7)
    assert np.dot(moment_arms * max_forces, activations) == pytest.approx(45.0)


def test_static_muscle_optimization_handles_zero_and_signed_moments():
    np.testing.assert_array_equal(
        static_muscle_optimization([0.04, 0.03], [1500.0, 1000.0], 0.0),
        [0.0, 0.0],
    )
    np.testing.assert_allclose(
        static_muscle_optimization([-0.04, -0.03], [1500.0, 1000.0], -45.0),
        [0.6, 0.3],
        atol=1e-7,
    )


@pytest.mark.parametrize(
    ("arms", "forces", "target", "exponent"),
    [
        ([0.04], [1000.0], 41.0, 2.0),
        ([[0.04]], [[1000.0]], 1.0, 2.0),
        ([0.04], [-1000.0], -1.0, 2.0),
        ([0.04], [1000.0], 1.0, 1.0),
        ([np.nan], [1000.0], 1.0, 2.0),
    ],
)
def test_static_muscle_optimization_rejects_invalid_inputs(arms, forces, target, exponent):
    with pytest.raises(ValueError):
        static_muscle_optimization(arms, forces, target, exponent)


def test_hill_force_uses_normalized_active_and_passive_terms():
    force = hill_muscle_force(
        1000.0,
        0.5,
        1.0,
        1.0,
        passive_force=0.1,
        pennation_rad=0.0,
    )
    assert force == pytest.approx(600.0)
    assert hill_muscle_force(1000.0, 0.0, 1.0, 1.0) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fmax_n": -1.0},
        {"activation": 1.1},
        {"force_length": -1.0},
        {"force_velocity": np.nan},
        {"passive_force": -0.1},
        {"pennation_rad": math.pi},
    ],
)
def test_hill_force_rejects_nonphysical_inputs(kwargs):
    inputs = {
        "fmax_n": 1000.0,
        "activation": 0.5,
        "force_length": 1.0,
        "force_velocity": 1.0,
    }
    inputs.update(kwargs)
    with pytest.raises(ValueError):
        hill_muscle_force(**inputs)


def test_hertz_relations_satisfy_analytical_identities_and_zero_limit():
    force = 0.1
    radius = 0.02
    modulus = 1e6
    contact_radius = hertz_contact_radius(force, radius, modulus)
    pressure = hertz_peak_pressure(force, contact_radius)
    assert contact_radius**3 == pytest.approx(3.0 * force * radius / (4.0 * modulus))
    assert pressure == pytest.approx(3.0 * force / (2.0 * math.pi * contact_radius**2))
    assert hertz_contact_radius(0.0, radius, modulus) == 0.0
    assert hertz_peak_pressure(0.0, 0.0) == 0.0


def test_hertz_warns_when_local_small_contact_assumption_is_exceeded():
    with pytest.warns(ScientificDomainWarning, match="small-contact"):
        hertz_contact_radius(1000.0, 0.02, 1e6)


@pytest.mark.parametrize(
    ("force", "radius", "modulus"),
    [(-1.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, np.nan)],
)
def test_hertz_radius_rejects_invalid_inputs(force, radius, modulus):
    with pytest.raises(ValueError):
        hertz_contact_radius(force, radius, modulus)


def test_hertz_pressure_rejects_zero_radius_under_load():
    with pytest.raises(ValueError):
        hertz_peak_pressure(1.0, 0.0)


def test_darcy_flux_is_exact_vectorized_and_type_consistent():
    scalar = darcy_flux(1e-15, 2e8)
    assert type(scalar) is float
    assert scalar == pytest.approx(-2e-7)
    gradient = np.array([-2e8, 0.0, 2e8])
    np.testing.assert_allclose(darcy_flux(1e-15, gradient), [2e-7, 0.0, -2e-7])
    np.testing.assert_array_equal(darcy_flux(0.0, gradient), np.zeros(3))


@pytest.mark.parametrize("permeability", [-1.0, np.nan])
def test_darcy_flux_rejects_invalid_permeability(permeability):
    with pytest.raises(ValueError):
        darcy_flux(permeability, 1.0)


def test_consolidation_time_has_expected_value_and_scaling():
    baseline = consolidation_time_s(2e-3, 1e6, 1e-15)
    assert baseline == pytest.approx(4000.0)
    assert consolidation_time_s(4e-3, 1e6, 1e-15) == pytest.approx(4.0 * baseline)
    assert consolidation_time_s(2e-3, 2e6, 1e-15) == pytest.approx(0.5 * baseline)


@pytest.mark.parametrize(
    ("thickness", "modulus", "permeability"),
    [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 0.0), (1.0, np.inf, 1.0)],
)
def test_consolidation_time_rejects_invalid_inputs(thickness, modulus, permeability):
    with pytest.raises(ValueError):
        consolidation_time_s(thickness, modulus, permeability)


def test_qlv_constant_integrand_has_no_fictitious_initial_interval():
    time = np.array([0.0, 0.25, 1.0, 2.5])
    stress = qlv_stress(
        time,
        strain_rate=np.full_like(time, 3.0),
        d_sigma_e_d_epsilon=np.full_like(time, 2.0),
        relaxation=lambda lag: np.ones_like(lag),
    )
    np.testing.assert_allclose(stress, 6.0 * time)
    assert stress[0] == 0.0


def test_qlv_exponential_relaxation_converges_to_analytical_ramp_response():
    time = np.linspace(0.0, 2.0, 2001)
    tau = 0.5
    tangent = 10.0
    strain_rate = 0.2
    stress = qlv_stress(
        time,
        np.full_like(time, strain_rate),
        np.full_like(time, tangent),
        lambda lag: np.exp(-lag / tau),
    )
    expected = tangent * strain_rate * tau * (1.0 - np.exp(-time / tau))
    np.testing.assert_allclose(stress, expected, rtol=4e-7, atol=1e-9)


@pytest.mark.parametrize(
    "call",
    [
        lambda: qlv_stress([0.0], [1.0], [1.0], lambda lag: np.ones_like(lag)),
        lambda: qlv_stress([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], lambda lag: 1.0),
        lambda: qlv_stress([0.0, 1.0], [1.0], [1.0, 1.0], lambda lag: 1.0),
        lambda: qlv_stress([0.0, 1.0], [1.0, np.nan], [1.0, 1.0], lambda lag: 1.0),
        lambda: qlv_stress([0.0, 1.0], [1.0, 1.0], [1.0, 1.0], lambda lag: 10.0),
        lambda: qlv_stress([0.0, 1.0], [1.0, 1.0], [1.0, 1.0], lambda lag: -np.ones_like(lag)),
    ],
)
def test_qlv_rejects_invalid_histories_and_non_reduced_relaxation(call):
    with pytest.raises(ValueError):
        call()


def test_hgo_reference_compression_and_analytical_tension_cases():
    assert hgo_strain_energy(3.0, (1.0, 1.0), 2.0, 4.0, 3.0, 0.0) == 0.0
    assert hgo_strain_energy(3.0, (0.9, 0.8), 2.0, 4.0, 3.0, 0.0) == 0.0
    expected = (4.0 / (2.0 * 3.0)) * math.expm1(3.0 * 0.1**2)
    assert hgo_strain_energy(3.0, (1.1, 0.9), 2.0, 4.0, 3.0, 0.0) == pytest.approx(expected)


def test_hgo_uses_stable_small_strain_exponential():
    energy = hgo_strain_energy(3.0, (1.0 + 1e-8, 1.0), 0.0, 1.0, 1.0, 0.0)
    assert energy > 0.0
    assert energy == pytest.approx(0.5e-16, rel=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"I1_bar": 2.9},
        {"I4_bars": (1.0,)},
        {"I4_bars": (1.0, 0.0)},
        {"mu_pa": -1.0},
        {"k1_pa": -1.0},
        {"k2": 0.0},
        {"kappa": 0.34},
        {"I1_bar": np.nan},
    ],
)
def test_hgo_rejects_nonphysical_inputs(kwargs):
    inputs = {
        "I1_bar": 3.0,
        "I4_bars": (1.0, 1.0),
        "mu_pa": 1.0,
        "k1_pa": 1.0,
        "k2": 1.0,
        "kappa": 0.0,
    }
    inputs.update(kwargs)
    with pytest.raises(ValueError):
        hgo_strain_energy(**inputs)


def test_bone_density_rate_uses_tensor_double_contraction():
    stress = np.diag([2.0, 4.0, 6.0])
    strain = np.diag([0.1, 0.2, 0.3])
    assert bone_density_rate(2.0, stress, strain, 3.0, 0.5) == pytest.approx(0.6)
    assert bone_density_rate(1.0, [1.0], [1.0], 2.0, 1.0) == pytest.approx(-1.0)


def test_bone_density_rate_honors_lazy_zone_boundary():
    assert bone_density_rate(1.0, [2.0], [1.0], 1.0, 1.0, 0.1) == 0.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: bone_density_rate(0.0, [1.0], [1.0], 1.0, 1.0),
        lambda: bone_density_rate(1.0, [1.0], [1.0, 2.0], 1.0, 1.0),
        lambda: bone_density_rate(1.0, [1.0], [-1.0], 1.0, 1.0),
        lambda: bone_density_rate(1.0, [1.0], [1.0], -1.0, 1.0),
        lambda: bone_density_rate(1.0, [1.0], [1.0], 1.0, 1.0, -0.1),
    ],
)
def test_bone_density_rate_rejects_nonphysical_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_micropipette_modulus_matches_prefactor_and_scaling():
    pressure = 100.0
    length = 5e-6
    radius = 2.5e-6
    expected = (3.0 * 2.0 / (2.0 * math.pi)) * pressure * radius / length
    baseline = micropipette_modulus(pressure, length, radius)
    assert baseline == pytest.approx(expected)
    assert micropipette_modulus(2.0 * pressure, length, radius) == pytest.approx(2 * baseline)
    assert micropipette_modulus(pressure, 2.0 * length, radius) == pytest.approx(0.5 * baseline)
    assert micropipette_modulus(0.0, length, radius) == 0.0


@pytest.mark.parametrize(
    ("pressure", "length", "radius", "phi"),
    [(-1.0, 1.0, 1.0, 2.0), (1.0, 0.0, 1.0, 2.0), (1.0, 1.0, 0.0, 2.0), (1.0, 1.0, 1.0, np.nan)],
)
def test_micropipette_modulus_rejects_invalid_inputs(pressure, length, radius, phi):
    with pytest.raises(ValueError):
        micropipette_modulus(pressure, length, radius, phi)


def test_standard_linear_solid_endpoints_monotonicity_and_scalar_type():
    time = np.array([0.0, 1.0, 3.0, 100.0])
    modulus = standard_linear_solid_relaxation(time, 10.0, 2.0, 3.0)
    assert np.all(np.diff(modulus) < 0)
    assert modulus[0] == pytest.approx(10.0)
    assert modulus[2] == pytest.approx(2.0 + 8.0 / math.e)
    assert modulus[-1] == pytest.approx(2.0, rel=1e-12)
    assert type(standard_linear_solid_relaxation(0.0, 10.0, 2.0, 3.0)) is float


@pytest.mark.parametrize(
    "call",
    [
        lambda: standard_linear_solid_relaxation(-1.0, 10.0, 2.0, 3.0),
        lambda: standard_linear_solid_relaxation(1.0, 2.0, 10.0, 3.0),
        lambda: standard_linear_solid_relaxation(1.0, 10.0, -1.0, 3.0),
        lambda: standard_linear_solid_relaxation(1.0, 10.0, 2.0, 0.0),
    ],
)
def test_standard_linear_solid_rejects_nonphysical_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_indentation_forces_have_analytical_depth_scaling_and_zero_limits():
    cone = conical_indentation_force(1000.0, 0.3, math.radians(20), 1e-6)
    sphere = spherical_indentation_force(1000.0, 0.3, 50e-6, 1e-6)
    assert conical_indentation_force(1000.0, 0.3, math.radians(20), 2e-6) == pytest.approx(
        4.0 * cone
    )
    assert spherical_indentation_force(1000.0, 0.3, 50e-6, 2e-6) == pytest.approx(2.0**1.5 * sphere)
    assert conical_indentation_force(1000.0, 0.3, math.radians(20), 0.0) == 0.0
    assert spherical_indentation_force(1000.0, 0.3, 50e-6, 0.0) == 0.0


def test_spherical_indentation_warns_outside_small_indentation_domain():
    with pytest.warns(ScientificDomainWarning, match="small-indentation"):
        spherical_indentation_force(1000.0, 0.3, 5e-6, 1e-6)


@pytest.mark.parametrize(
    "call",
    [
        lambda: conical_indentation_force(-1.0, 0.3, 0.5, 1.0),
        lambda: conical_indentation_force(1.0, 0.5, 0.5, 1.0),
        lambda: conical_indentation_force(1.0, 0.3, 0.0, 1.0),
        lambda: conical_indentation_force(1.0, 0.3, 0.5, -1.0),
        lambda: spherical_indentation_force(-1.0, 0.3, 1.0, 1.0),
        lambda: spherical_indentation_force(1.0, 0.3, 0.0, 1.0),
        lambda: spherical_indentation_force(1.0, 0.3, 1.0, -1.0),
    ],
)
def test_indentation_rejects_nonphysical_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_finite_growth_uses_noncommuting_fe_times_fg_order():
    elastic = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    growth = np.diag([2.0, 3.0, 1.0])
    result = finite_growth_decomposition(elastic, growth)
    np.testing.assert_allclose(result, elastic @ growth)
    assert not np.allclose(result, growth @ elastic)
    assert np.linalg.det(result) == pytest.approx(np.linalg.det(elastic) * np.linalg.det(growth))


def test_finite_growth_broadcasts_batches():
    elastic = np.stack([np.eye(3), 2.0 * np.eye(3)])
    growth = np.diag([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        finite_growth_decomposition(elastic, growth),
        np.stack([growth, 2.0 * growth]),
    )


@pytest.mark.parametrize(
    ("elastic", "growth"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        (np.ones((2, 3)), np.ones((3, 2))),
        (np.diag([-1.0, 1.0, 1.0]), np.eye(3)),
        (np.eye(3), np.full((3, 3), np.nan)),
    ],
)
def test_finite_growth_rejects_invalid_gradients(elastic, growth):
    with pytest.raises(ValueError):
        finite_growth_decomposition(elastic, growth)


def test_channel_probability_is_vectorized_monotonic_and_symmetric():
    midpoint = 0.004
    slope = 0.001
    tension = np.array([0.0, midpoint - slope, midpoint, midpoint + slope, 1.0])
    probability = channel_open_probability(tension, midpoint, slope)
    assert np.all(np.diff(probability) > 0)
    assert probability[2] == pytest.approx(0.5)
    assert probability[1] + probability[3] == pytest.approx(1.0)
    assert probability[-1] > 1.0 - 1e-12
    assert type(channel_open_probability(midpoint, midpoint, slope)) is float


@pytest.mark.parametrize(
    ("tension", "midpoint", "slope"),
    [(-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 0.0), (np.nan, 1.0, 1.0)],
)
def test_channel_probability_rejects_nonphysical_inputs(tension, midpoint, slope):
    with pytest.raises(ValueError):
        channel_open_probability(tension, midpoint, slope)
