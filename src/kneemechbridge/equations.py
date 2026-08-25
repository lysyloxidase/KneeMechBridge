"""Mathematical relations operationalized from the published review article.

The review states that Appendix-A formulations are schematic and require boundary
conditions, parameter definitions and numerical details from primary sources for
full implementation. Functions here therefore expose the equations directly and
avoid implying a complete FE or musculoskeletal solver.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, TypeAlias, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit

Array: TypeAlias = NDArray[np.float64]
FloatVector: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]


class _SLSQPOptions(TypedDict, total=False):
    """Subset of SciPy's SLSQP options used by this module."""

    ftol: float
    maxiter: int


class ScientificDomainWarning(UserWarning):
    """Warning that a valid numerical input exceeds a stated model approximation."""


def _finite_scalar(value: float, name: str) -> float:
    """Convert a scalar input and reject arrays and non-finite values."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar")
    return float(array)


def _finite_array(value: ArrayLike, name: str) -> Array:
    """Convert an array-like input and reject non-finite values."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def _scalar_or_array(value: Array, name: str) -> float | Array:
    """Return a Python float for a scalar result and an ndarray otherwise."""
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} produced a non-finite result")
    return float(array) if array.ndim == 0 else array


def _unit_vectors(vectors: Array, name: str) -> Array:
    """Normalize vectors stably along their final axis."""
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3)")
    scale = np.max(np.abs(vectors), axis=-1)
    if np.any(scale == 0):
        raise ValueError(f"{name} must contain non-zero vectors")
    scaled = vectors / scale[..., None]
    return np.asarray(
        scaled / np.linalg.norm(scaled, axis=-1, keepdims=True),
        dtype=np.float64,
    )


def _matvec(matrix: Array, vector: Array) -> Array:
    """Matrix-vector multiplication with NumPy batch broadcasting."""
    return np.asarray(np.matmul(matrix, vector[..., None])[..., 0], dtype=np.float64)


def floating_axis(e1: Array, e3: Array) -> Array:
    """Return the Grood-Suntay axis ``e2 = unit(e3 × e1)`` (A1).

    Inputs are non-zero 3-vectors, optionally with broadcastable leading batch
    dimensions. Their magnitudes do not matter. Parallel and ill-conditioned
    near-parallel pairs have no reliable floating axis and are rejected.
    """
    e1_array = _unit_vectors(_finite_array(e1, "e1"), "e1")
    e3_array = _unit_vectors(_finite_array(e3, "e3"), "e3")
    try:
        np.broadcast_shapes(e1_array.shape[:-1], e3_array.shape[:-1])
    except ValueError as exc:
        raise ValueError("e1 and e3 batch dimensions must be broadcastable") from exc

    cross = np.cross(e3_array, e1_array)
    norm = np.linalg.norm(cross, axis=-1)
    if np.any(norm <= math.sqrt(np.finfo(float).eps)):
        raise ValueError("e1 and e3 are parallel or numerically degenerate")
    return np.asarray(cross / norm[..., None], dtype=np.float64)


def newton_euler_force(mass_kg: float, acceleration_m_s2: Array) -> Array:
    """Return resultant force ``ΣF = m a_cm`` in N from A2.

    Acceleration must contain 3-vectors in m/s² and may have leading batch
    dimensions. Mass is a non-negative scalar in kg.
    """
    mass = _finite_scalar(mass_kg, "mass_kg")
    acceleration = _finite_array(acceleration_m_s2, "acceleration_m_s2")
    if mass < 0:
        raise ValueError("mass_kg must be non-negative")
    if acceleration.ndim < 1 or acceleration.shape[-1] != 3:
        raise ValueError("acceleration_m_s2 must have shape (..., 3)")
    force = mass * acceleration
    if not np.all(np.isfinite(force)):
        raise ValueError("force calculation produced a non-finite result")
    return force


def newton_euler_moment(inertia: Array, alpha: Array, omega: Array) -> Array:
    """Return ``ΣM_cm = I α + ω × (I ω)`` in N m from A2.

    ``I`` is a symmetric positive-definite inertia tensor in kg m². All inputs
    must use the same frame and may have broadcastable leading batch dimensions.
    """
    inertia_array = _finite_array(inertia, "inertia")
    alpha_array = _finite_array(alpha, "alpha")
    omega_array = _finite_array(omega, "omega")
    if inertia_array.ndim < 2 or inertia_array.shape[-2:] != (3, 3):
        raise ValueError("inertia must have shape (..., 3, 3)")
    if alpha_array.ndim < 1 or alpha_array.shape[-1] != 3:
        raise ValueError("alpha must have shape (..., 3)")
    if omega_array.ndim < 1 or omega_array.shape[-1] != 3:
        raise ValueError("omega must have shape (..., 3)")
    if not np.allclose(inertia_array, np.swapaxes(inertia_array, -1, -2)):
        raise ValueError("inertia must be symmetric")
    if np.any(np.linalg.eigvalsh(inertia_array) <= 0):
        raise ValueError("inertia must be positive definite")
    try:
        np.broadcast_shapes(
            inertia_array.shape[:-2], alpha_array.shape[:-1], omega_array.shape[:-1]
        )
    except ValueError as exc:
        raise ValueError("inertia, alpha and omega batch dimensions must be broadcastable") from exc

    i_alpha = _matvec(inertia_array, alpha_array)
    i_omega = _matvec(inertia_array, omega_array)
    moment = i_alpha + np.cross(omega_array, i_omega)
    if not np.all(np.isfinite(moment)):
        raise ValueError("moment calculation produced a non-finite result")
    return moment


def generalized_loads(M: Array, qddot: Array, C: Array, qdot: Array, G: Array) -> Array:
    """Return ``τ = M q̈ + C q̇ + G`` for the inverse-dynamics relation.

    ``M`` and ``C`` are square ``(..., n, n)`` matrices and the remaining inputs
    are ``(..., n)`` vectors with broadcastable batch dimensions. Generalized
    load units depend on the associated coordinates. ``M`` is required to be a
    symmetric positive-definite mass matrix; ``C`` is the Coriolis matrix form.
    """
    mass_matrix = _finite_array(M, "M")
    coriolis = _finite_array(C, "C")
    acceleration = _finite_array(qddot, "qddot")
    velocity = _finite_array(qdot, "qdot")
    gravity = _finite_array(G, "G")
    if mass_matrix.ndim < 2 or mass_matrix.shape[-2] != mass_matrix.shape[-1]:
        raise ValueError("M must have shape (..., n, n)")
    n = mass_matrix.shape[-1]
    if coriolis.ndim < 2 or coriolis.shape[-2:] != (n, n):
        raise ValueError("C must have shape (..., n, n) matching M")
    for name, vector in (("qddot", acceleration), ("qdot", velocity), ("G", gravity)):
        if vector.ndim < 1 or vector.shape[-1] != n:
            raise ValueError(f"{name} must have shape (..., {n})")
    if not np.allclose(mass_matrix, np.swapaxes(mass_matrix, -1, -2)):
        raise ValueError("M must be symmetric")
    if np.any(np.linalg.eigvalsh(mass_matrix) <= 0):
        raise ValueError("M must be positive definite")
    try:
        np.broadcast_shapes(
            mass_matrix.shape[:-2],
            coriolis.shape[:-2],
            acceleration.shape[:-1],
            velocity.shape[:-1],
            gravity.shape[:-1],
        )
    except ValueError as exc:
        raise ValueError("inverse-dynamics batch dimensions must be broadcastable") from exc

    loads = np.asarray(
        _matvec(mass_matrix, acceleration) + _matvec(coriolis, velocity) + gravity,
        dtype=np.float64,
    )
    if not np.all(np.isfinite(loads)):
        raise ValueError("generalized-load calculation produced a non-finite result")
    return loads


def static_muscle_optimization(
    moment_arms_m: Array,
    max_forces_n: Array,
    target_moment_nm: float,
    exponent: float = 2.0,
) -> Array:
    """Resolve muscle redundancy using a bounded activation cost (A4).

    Solves ``min Σa_iⁿ`` subject to ``Σr_i Fmax_i a_i = M_net`` and
    ``0 <= a <= 1``. Moment arms may be signed, maximum forces are positive,
    and the model intentionally omits EMG, passive moments and nonlinear actuators.
    """
    r = _finite_array(moment_arms_m, "moment_arms_m")
    fmax = _finite_array(max_forces_n, "max_forces_n")
    target = _finite_scalar(target_moment_nm, "target_moment_nm")
    power = _finite_scalar(exponent, "exponent")
    if r.ndim != 1 or fmax.ndim != 1 or r.shape != fmax.shape or r.size == 0:
        raise ValueError("moment arms and maximum forces must be equal non-empty 1D arrays")
    if np.any(fmax <= 0):
        raise ValueError("max_forces_n must be positive")
    if power <= 1:
        raise ValueError("exponent must be greater than 1")

    coefficients = r * fmax
    minimum = float(np.sum(np.minimum(coefficients, 0.0)))
    maximum = float(np.sum(np.maximum(coefficients, 0.0)))
    scale = max(1.0, abs(minimum), abs(maximum), abs(target))
    tolerance = 1e-9 * scale
    if target < minimum - tolerance or target > maximum + tolerance:
        raise ValueError(
            f"target_moment_nm is infeasible; achievable range is [{minimum}, {maximum}]"
        )
    if target == 0.0:
        return np.zeros_like(r)

    def objective(a: FloatVector) -> float:
        return float(np.sum(a**power))

    constraint = LinearConstraint(coefficients, target, target)
    x0: FloatVector = np.full(len(r), 0.25, dtype=np.float64)
    options: _SLSQPOptions = {"ftol": 1e-12, "maxiter": 1000}
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(r),
        constraints=constraint,
        # SciPy accepts method-specific option mappings at runtime, while its
        # public typing surface exposes only one private aggregate TypedDict.
        options=cast(Any, options),
    )
    activations = np.asarray(result.x, dtype=float)
    residual = float(np.dot(coefficients, activations) - target)
    if not result.success or not np.all(np.isfinite(activations)) or abs(residual) > tolerance:
        raise ValueError(f"static optimization failed: {result.message}")
    return activations


def hill_muscle_force(
    fmax_n: float,
    activation: float,
    force_length: float,
    force_velocity: float,
    passive_force: float = 0.0,
    pennation_rad: float = 0.0,
) -> float:
    """Return tendon-directed Hill-type actuator force in N from A5.

    ``force_length``, ``force_velocity`` and ``passive_force`` are non-negative
    dimensionless multipliers normalized by ``fmax_n``. Pennation is the
    non-negative fibre angle relative to the tendon.
    """
    fmax = _finite_scalar(fmax_n, "fmax_n")
    active = _finite_scalar(activation, "activation")
    length_factor = _finite_scalar(force_length, "force_length")
    velocity_factor = _finite_scalar(force_velocity, "force_velocity")
    passive_factor = _finite_scalar(passive_force, "passive_force")
    pennation = _finite_scalar(pennation_rad, "pennation_rad")
    if fmax < 0:
        raise ValueError("fmax_n must be non-negative")
    if not 0 <= active <= 1:
        raise ValueError("activation must be in [0, 1]")
    if min(length_factor, velocity_factor, passive_factor) < 0:
        raise ValueError("force multipliers must be non-negative")
    if not 0 <= pennation <= math.pi / 2:
        raise ValueError("pennation_rad must lie in [0, pi/2]")
    force = fmax * (active * length_factor * velocity_factor + passive_factor) * math.cos(pennation)
    if not math.isfinite(force):
        raise ValueError("Hill-force calculation produced a non-finite result")
    return float(force)


def hertz_contact_radius(
    force_n: float, effective_radius_m: float, effective_modulus_pa: float
) -> float:
    """Return Hertz radius ``a = (3 F R / 4 E*)^(1/3)`` in m (A6).

    This reference relation assumes compressive, frictionless, non-adhesive,
    small-strain elastic contact of locally spherical half-spaces. It is not a
    biphasic cartilage-contact model. Zero force has the continuous limit ``a=0``.
    A nominal ``a/R > 0.1`` warning is a conservative software diagnostic, not a
    universal sharp validity boundary.
    """
    force = _finite_scalar(force_n, "force_n")
    radius = _finite_scalar(effective_radius_m, "effective_radius_m")
    modulus = _finite_scalar(effective_modulus_pa, "effective_modulus_pa")
    if force < 0:
        raise ValueError("force_n must be non-negative")
    if radius <= 0 or modulus <= 0:
        raise ValueError("effective radius and modulus must be positive")
    if force == 0:
        return 0.0
    result = (3.0 * force * radius / (4.0 * modulus)) ** (1.0 / 3.0)
    if not math.isfinite(result):
        raise ValueError("Hertz-radius calculation produced a non-finite result")
    if result / radius > 0.1:
        warnings.warn(
            "Hertz contact radius exceeds 10% of the effective radius; the local "
            "small-contact half-space approximation may be outside its intended domain.",
            ScientificDomainWarning,
            stacklevel=2,
        )
    return float(result)


def hertz_peak_pressure(force_n: float, contact_radius_m: float) -> float:
    """Return Hertz peak pressure ``p0 = 3F/(2πa²)`` in Pa (A6).

    Assumptions match :func:`hertz_contact_radius`. The paired no-contact limit
    ``F=0, a=0`` is defined as zero pressure.
    """
    force = _finite_scalar(force_n, "force_n")
    radius = _finite_scalar(contact_radius_m, "contact_radius_m")
    if force < 0 or radius < 0:
        raise ValueError("force and contact radius must be non-negative")
    if force == 0:
        return 0.0
    if radius == 0:
        raise ValueError("contact_radius_m must be positive for non-zero force")
    result = 3.0 * force / (2.0 * math.pi * radius**2)
    if not math.isfinite(result):
        raise ValueError("Hertz-pressure calculation produced a non-finite result")
    return float(result)


def darcy_flux(permeability_m4_ns: float, pressure_gradient_pa_m: float | Array) -> float | Array:
    """Return Darcy flux ``q = -k ∇p`` in m/s, main-text Eq. 2.

    ``k`` is hydraulic permeability in m⁴/(N s), so viscosity is already
    included; it is not intrinsic permeability in m². The gradient may be a
    scalar or any array shape and zero permeability gives zero flux.
    """
    permeability = _finite_scalar(permeability_m4_ns, "permeability_m4_ns")
    gradient = _finite_array(pressure_gradient_pa_m, "pressure_gradient_pa_m")
    if permeability < 0:
        raise ValueError("permeability_m4_ns must be non-negative")
    return _scalar_or_array(-permeability * gradient, "Darcy-flux calculation")


def consolidation_time_s(
    thickness_m: float, aggregate_modulus_pa: float, permeability_m4_ns: float
) -> float:
    """Return the biphasic time scale ``t ~ h²/(H_A k)`` in seconds.

    The inputs are positive SI scalars. This is the simplest scale estimate and
    deliberately omits the boundary-condition- and geometry-specific factor of an
    exact consolidation solution.
    """
    thickness = _finite_scalar(thickness_m, "thickness_m")
    modulus = _finite_scalar(aggregate_modulus_pa, "aggregate_modulus_pa")
    permeability = _finite_scalar(permeability_m4_ns, "permeability_m4_ns")
    if thickness <= 0 or modulus <= 0 or permeability <= 0:
        raise ValueError("thickness, modulus and permeability must be positive")
    result = thickness**2 / (modulus * permeability)
    if not math.isfinite(result):
        raise ValueError("consolidation-time calculation produced a non-finite result")
    return float(result)


def qlv_stress(
    time_s: Array,
    strain_rate: Array,
    d_sigma_e_d_epsilon: Array,
    relaxation: Callable[[Array], float | Array],
) -> Array:
    """Evaluate the one-dimensional QLV hereditary integral from A8.

    ``relaxation`` must return the dimensionless reduced relaxation ``g`` with
    ``g(0)=1``; it must not return a relaxation modulus in Pa. Elastic tangent is
    in Pa, strain rate in 1/s and the result in Pa. The history starts at the first
    strictly increasing time sample with zero initial hereditary stress. Composite
    trapezoidal quadrature supports both uniform and non-uniform grids.
    """
    t = _finite_array(time_s, "time_s")
    erate = _finite_array(strain_rate, "strain_rate")
    tangent = _finite_array(d_sigma_e_d_epsilon, "d_sigma_e_d_epsilon")
    if not (t.ndim == erate.ndim == tangent.ndim == 1 and len(t) == len(erate) == len(tangent)):
        raise ValueError(
            "time_s, strain_rate and d_sigma_e_d_epsilon must be equal-length 1D arrays"
        )
    if len(t) < 2:
        raise ValueError("at least two time points are required")
    if np.any(np.diff(t) <= 0):
        raise ValueError("time_s must be strictly increasing")
    if not callable(relaxation):
        raise ValueError("relaxation must be callable")

    stress = np.zeros_like(t)
    for j in range(len(t)):
        lags = t[j] - t[: j + 1]
        try:
            reduced = np.asarray(relaxation(lags), dtype=float)
            reduced = np.broadcast_to(reduced, lags.shape)
        except (TypeError, ValueError) as exc:
            raise ValueError("relaxation must return values broadcastable to its input") from exc
        if not np.all(np.isfinite(reduced)) or np.any(reduced < 0):
            raise ValueError("relaxation must return finite non-negative values")
        if not math.isclose(float(reduced[-1]), 1.0, rel_tol=1e-7, abs_tol=1e-12):
            raise ValueError("relaxation must be reduced and satisfy g(0)=1")
        integrand = reduced * tangent[: j + 1] * erate[: j + 1]
        if not np.all(np.isfinite(integrand)):
            raise ValueError("QLV integrand produced non-finite values")
        stress[j] = np.trapezoid(integrand, x=t[: j + 1])
    if not np.all(np.isfinite(stress)):
        raise ValueError("QLV quadrature produced non-finite stress")
    return stress


def hgo_strain_energy(
    I1_bar: float,
    I4_bars: tuple[float, float],
    mu_pa: float,
    k1_pa: float,
    k2: float,
    kappa: float,
) -> float:
    """Return two-family isochoric HGO strain-energy density in Pa (A9).

    Barred invariants describe an orientation-preserving isochoric deformation.
    ``mu`` and ``k1`` are non-negative Pa-valued stiffnesses, while ``k2`` and
    ``kappa`` are dimensionless. A tension-only Macaulay bracket is used. This is
    distortional energy only; a compressible model requires a separate volumetric term.
    """
    i1 = _finite_scalar(I1_bar, "I1_bar")
    i4 = _finite_array(I4_bars, "I4_bars")
    mu = _finite_scalar(mu_pa, "mu_pa")
    k1_value = _finite_scalar(k1_pa, "k1_pa")
    k2_value = _finite_scalar(k2, "k2")
    dispersion = _finite_scalar(kappa, "kappa")
    if i4.shape != (2,):
        raise ValueError("I4_bars must contain exactly two fibre invariants")
    if i1 < 3 or np.any(i4 <= 0):
        raise ValueError("physical barred invariants require I1_bar >= 3 and I4_bars > 0")
    if mu < 0 or k1_value < 0 or k2_value <= 0:
        raise ValueError("mu_pa and k1_pa must be non-negative and k2 must be positive")
    if not 0 <= dispersion <= 1 / 3:
        raise ValueError("kappa must be in [0, 1/3]")

    matrix = 0.5 * mu * (i1 - 3.0)
    fibres = 0.0
    if k1_value > 0:
        for invariant in i4:
            strain_measure = dispersion * (i1 - 3.0) + (1.0 - 3.0 * dispersion) * (
                float(invariant) - 1.0
            )
            exponent = k2_value * max(strain_measure, 0.0) ** 2
            try:
                fibres += (k1_value / (2.0 * k2_value)) * math.expm1(exponent)
            except OverflowError as exc:
                raise ValueError("HGO exponential overflowed for the supplied parameters") from exc
    energy = matrix + fibres
    if not math.isfinite(energy):
        raise ValueError("HGO calculation produced non-finite energy")
    return float(energy)


def bone_density_rate(
    density: float,
    stress_pa: Array,
    strain: Array,
    B: float,
    homeostatic_target: float,
    lazy_zone: float = 0.0,
) -> float:
    """Return the SED-driven density-adaptation rate from A10.

    ``U = 1/2 σ:ε`` is computed by full component contraction and
    ``dρ/dt = B(U/ρ-k)`` outside the lazy zone. Full tensors are unambiguous;
    six-component inputs require the caller's stress/engineering-strain Voigt
    convention to account for shear weights. ``k`` and the lazy-zone width have
    the units of ``U/ρ`` and ``B`` supplies the remaining rate units.
    """
    density_value = _finite_scalar(density, "density")
    stress = _finite_array(stress_pa, "stress_pa")
    strain_array = _finite_array(strain, "strain")
    rate_coefficient = _finite_scalar(B, "B")
    target = _finite_scalar(homeostatic_target, "homeostatic_target")
    zone = _finite_scalar(lazy_zone, "lazy_zone")
    if density_value <= 0:
        raise ValueError("density must be positive")
    if stress.shape != strain_array.shape or stress.size == 0:
        raise ValueError("stress and strain must be matching non-empty arrays")
    if rate_coefficient < 0 or target < 0 or zone < 0:
        raise ValueError("B, homeostatic_target and lazy_zone must be non-negative")
    energy_density = 0.5 * float(np.sum(stress * strain_array))
    if energy_density < 0:
        raise ValueError("stress and strain imply negative strain-energy density")
    stimulus = energy_density / density_value - target
    if abs(stimulus) <= zone:
        return 0.0
    result = rate_coefficient * stimulus
    if not math.isfinite(result):
        raise ValueError("bone-density calculation produced a non-finite result")
    return float(result)


def micropipette_modulus(
    delta_pressure_pa: float,
    aspirated_length_m: float,
    pipette_radius_m: float,
    phi: float = 2.0,
) -> float:
    """Return the elastic micropipette-aspiration modulus in Pa from A11.

    Pressure is the non-negative suction-pressure magnitude and ``phi`` is the
    dimensionless pipette-wall factor. The relation assumes a homogeneous,
    isotropic, incompressible, linear-elastic half-space; zero pressure gives the
    algebraic zero-modulus limit for a supplied non-zero aspiration length.
    """
    pressure = _finite_scalar(delta_pressure_pa, "delta_pressure_pa")
    length = _finite_scalar(aspirated_length_m, "aspirated_length_m")
    radius = _finite_scalar(pipette_radius_m, "pipette_radius_m")
    wall_factor = _finite_scalar(phi, "phi")
    if pressure < 0:
        raise ValueError("delta_pressure_pa must be a non-negative magnitude")
    if length <= 0 or radius <= 0 or wall_factor <= 0:
        raise ValueError("length, radius and phi must be positive")
    result = (3.0 * wall_factor / (2.0 * math.pi)) * pressure * radius / length
    if not math.isfinite(result):
        raise ValueError("micropipette calculation produced a non-finite modulus")
    return float(result)


def standard_linear_solid_relaxation(
    time_s: float | Array, G0_pa: float, Ginf_pa: float, tau_s: float
) -> float | Array:
    """Return SLS modulus ``G(t)=G∞+(G0-G∞)exp(-t/τ)`` in Pa (A12).

    Time is non-negative, ``tau`` is positive and physical stress relaxation
    requires ``0 <= Ginf <= G0``. This dimensional modulus must be normalized by
    ``G0`` before use as the reduced relaxation callback in :func:`qlv_stress`.
    """
    t = _finite_array(time_s, "time_s")
    initial = _finite_scalar(G0_pa, "G0_pa")
    equilibrium = _finite_scalar(Ginf_pa, "Ginf_pa")
    tau = _finite_scalar(tau_s, "tau_s")
    if np.any(t < 0):
        raise ValueError("time_s must be non-negative")
    if tau <= 0:
        raise ValueError("tau_s must be positive")
    if equilibrium < 0 or initial < equilibrium:
        raise ValueError("moduli must satisfy 0 <= Ginf_pa <= G0_pa")
    out = equilibrium + (initial - equilibrium) * np.exp(-t / tau)
    return _scalar_or_array(out, "standard-linear-solid calculation")


def conical_indentation_force(
    E_pa: float, nu: float, half_angle_rad: float, indentation_m: float
) -> float:
    """Return Sneddon conical-indentation force in N from A13.

    The relation assumes a rigid cone, a homogeneous isotropic linear-elastic
    half-space, small strain and frictionless non-adhesive contact. Indentation is
    non-negative and the cone half-angle lies strictly between zero and ``pi/2``.
    """
    modulus = _finite_scalar(E_pa, "E_pa")
    poisson = _finite_scalar(nu, "nu")
    angle = _finite_scalar(half_angle_rad, "half_angle_rad")
    indentation = _finite_scalar(indentation_m, "indentation_m")
    if modulus <= 0:
        raise ValueError("E_pa must be positive")
    if not -1 < poisson < 0.5:
        raise ValueError("Poisson ratio must lie in (-1, 0.5)")
    if not 0 < angle < math.pi / 2:
        raise ValueError("half_angle_rad must lie in (0, pi/2)")
    if indentation < 0:
        raise ValueError("indentation_m must be non-negative")
    force = (2.0 / math.pi) * (modulus / (1.0 - poisson**2)) * math.tan(angle) * indentation**2
    if not math.isfinite(force):
        raise ValueError("conical-indentation calculation produced a non-finite result")
    return float(force)


def spherical_indentation_force(
    E_pa: float, nu: float, radius_m: float, indentation_m: float
) -> float:
    """Return Hertz spherical-indentation force in N from A13.

    The rigid sphere contacts a homogeneous isotropic linear-elastic half-space
    without friction or adhesion. Indentation is non-negative and should remain
    small relative to the sphere radius; zero indentation gives zero force.
    A nominal ``indentation/radius > 0.1`` warning is a conservative software
    diagnostic, not a universal sharp validity boundary.
    """
    modulus = _finite_scalar(E_pa, "E_pa")
    poisson = _finite_scalar(nu, "nu")
    radius = _finite_scalar(radius_m, "radius_m")
    indentation = _finite_scalar(indentation_m, "indentation_m")
    if modulus <= 0 or radius <= 0:
        raise ValueError("E_pa and radius_m must be positive")
    if indentation < 0:
        raise ValueError("indentation_m must be non-negative")
    if not -1 < poisson < 0.5:
        raise ValueError("Poisson ratio must lie in (-1, 0.5)")
    force = (4.0 / 3.0) * (modulus / (1.0 - poisson**2)) * math.sqrt(radius) * indentation**1.5
    if not math.isfinite(force):
        raise ValueError("spherical-indentation calculation produced a non-finite result")
    if indentation / radius > 0.1:
        warnings.warn(
            "Spherical indentation exceeds 10% of indenter radius; the small-indentation "
            "Hertz approximation may be outside its intended domain.",
            ScientificDomainWarning,
            stacklevel=2,
        )
    return float(force)


def finite_growth_decomposition(F_elastic: Array, F_growth: Array) -> Array:
    """Return the multiplicative finite-growth decomposition ``F = Fe Fg`` (A14).

    Inputs are finite, orientation-preserving square deformation gradients with
    the same spatial dimension. Leading batch dimensions may broadcast.
    """
    elastic = _finite_array(F_elastic, "F_elastic")
    growth = _finite_array(F_growth, "F_growth")
    if elastic.ndim < 2 or elastic.shape[-2] != elastic.shape[-1]:
        raise ValueError("F_elastic must have shape (..., n, n)")
    n = elastic.shape[-1]
    if growth.ndim < 2 or growth.shape[-2:] != (n, n):
        raise ValueError("F_growth must have shape (..., n, n) matching F_elastic")
    try:
        np.broadcast_shapes(elastic.shape[:-2], growth.shape[:-2])
    except ValueError as exc:
        raise ValueError("deformation-gradient batch dimensions must be broadcastable") from exc
    if np.any(np.linalg.det(elastic) <= 0) or np.any(np.linalg.det(growth) <= 0):
        raise ValueError("deformation gradients must have positive determinants")
    result = np.asarray(np.matmul(elastic, growth), dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("finite-growth multiplication produced non-finite values")
    return result


def channel_open_probability(
    membrane_tension_n_m: float | Array, gamma50_n_m: float, slope_n_m: float
) -> float | Array:
    """Return generic two-state mechanosensitive-channel recruitment (Eq. 3).

    Tension and half-activation tension are non-negative N/m magnitudes; the
    positive slope has the same units. This stable logistic is phenomenological,
    not a tissue-strain-to-channel calibration.
    """
    gamma = _finite_array(membrane_tension_n_m, "membrane_tension_n_m")
    midpoint = _finite_scalar(gamma50_n_m, "gamma50_n_m")
    slope = _finite_scalar(slope_n_m, "slope_n_m")
    if np.any(gamma < 0) or midpoint < 0:
        raise ValueError("membrane tension and gamma50_n_m must be non-negative")
    if slope <= 0:
        raise ValueError("slope_n_m must be positive")
    return _scalar_or_array(expit((gamma - midpoint) / slope), "channel recruitment")
