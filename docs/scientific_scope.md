# Scientific scope, assumptions, and validity domains

## 1. What this repository is

The associated [published article](https://doi.org/10.3390/ijms27167462) is a critical narrative review, not a report of one fully specified executable multiscale model. Its Appendix A presents schematic mathematical formulations whose full use requires boundary conditions, parameter definitions, numerical choices, and primary-source context.

KneeMechBridge therefore operationalizes selected equations and the review's transmission-and-validation framework. It does not invent missing finite-element geometry, patient calibration, or human molecular transfer functions. An equation being implemented correctly does not establish that it is the right model for a particular specimen, patient, or clinical decision.

## 2. Typed transmission chain

`MultiscaleKneeModel` represents the computed chain with typed states rather than one unstructured result dictionary:

`SimulationConfig -> WholeJointLoadState -> TissueMechanicalState -> CellMechanicalStimulus -> MechanosensorResponse -> BiologicalTurnoverSignal`

Each state carries `StageMetadata`: input and output descriptions, units, assumptions, uncertainty, validation source, model type, and run-specific maturity. `SimulationResult` retains flat read-only properties and `as_dict()` for compatibility, but those conveniences do not erase the scale boundaries.

| Stage | Current computation | Scientific status |
|---|---|---|
| Whole joint | Body mass times gravity, an activity-specific mean peak body-weight multiplier, and a loading scale | Empirical scenario anchored to a small instrumented-TKR cohort; not a native-knee norm or individual prediction |
| Tissue | Effective mean pressure, reduced biphasic load sharing, apparent solid strain, and Darcy flux | Reduced-order and model-dependent; not a local finite-element field |
| Chondron/cell mechanics | Optional `gamma = c * sigma * r` membrane-tension transfer | Withheld by default; uncalibrated and heuristic when enabled |
| Mechanosensors | Optional logistic PIEZO/TRPV4 recruitment from the heuristic membrane tension | Not evaluated when transfer is off; illustrative when on; no universal threshold claim |
| Matrix turnover | Typed state whose values are explicitly unavailable | Withheld because no calibrated mechanosensor-to-turnover relation is supplied |

The phenomenological OA feedback model is separate from this pipeline. No undocumented conversion connects channel probability to turnover or a patient OA trajectory.

## 3. Runtime validation ladder

Validation is output- and scale-specific. `ValidationStage` covers `whole_joint`, `tissue`, `chondron`, `cell`, `turnover`, and `clinical_progression`. `ValidationGate` distinguishes the class of empirical validation evidence from the computational model evidence. `validation_ladder()` builds gates for the actual run:

- Whole-joint force is `ANCHORED` to representative telemetry, with the cohort limitation retained.
- Tissue output is `MODEL_DEPENDENT`; a force anchor does not validate pressure, strain, or fluid quantities.
- Chondron and cell stages are `NOT_EVALUATED` when heuristic transfer is disabled. When enabled, they become `UNCALIBRATED` and `ILLUSTRATIVE`, respectively.
- Turnover and clinical progression remain `NOT_EVALUATED` in the multiscale pipeline.

`NOT_EVALUATED` means that the run did not produce an output that could be assessed at that scale. It is not evidence of failure or success. Likewise, successful validation at one scale cannot be promoted to any upstream or downstream scale.

## 4. Scale-specific assumptions

### Whole-joint loading

Activity multipliers are representative mean peak resultant tibiofemoral forces
from the five-subject instrumented total-knee-replacement dataset reported by
[Kutzner et al., DOI 10.1016/j.jbiomech.2010.03.046](https://doi.org/10.1016/j.jbiomech.2010.03.046).
They are demonstration inputs and force-level validation anchors. Implant geometry,
speed, co-contraction, support strategy, and individual variability limit transfer
to a native or patient-specific knee.

### Tissue mechanics

Mean contact pressure is `force / user-specified effective area`; it is not a local stress field. The fluid-support fraction is a first-order reduced approximation based on the cartilage fluid fraction and the characteristic consolidation time. Real local cartilage and meniscus fields require geometry, contact and boundary conditions, depth-dependent material properties, and specimen-specific validation.

The apparent solid strain is the dimensionless linear estimate

`apparent_solid_strain = solid_stress / cartilage_aggregate_modulus`.

It is not an observed strain, a finite-strain constitutive solution, or a substitute for a local FE strain field. It treats the aggregate modulus as a scalar proportionality for a mean solid stress. The runtime warning at strain greater than `0.2` flags departure from a nominal small-strain domain; values below that warning are not thereby validated.

The biphasic time scale `h^2 / (H_A k)` is a scaling estimate. It omits the geometry- and boundary-condition-specific factor of an exact consolidation solution.

### Chondron and mechanosensors

The default pipeline stops before membrane tension. The optional mapping `gamma = c * sigma * r` is dimensionally transparent but is only a sensitivity/teaching hypothesis. Its coupling and channel parameters are not calibrated human chondrocyte values. The logistic channel relation describes generic two-state recruitment; it does not turn tissue strain into a physiological PIEZO or TRPV4 threshold.

### Matrix turnover

The typed turnover state contains `None` outputs and an explicit reason. This makes the missing transition inspectable without creating a fictitious anabolic/catabolic equation. Validation at the cell scale would still not validate matrix turnover.

## 5. Phenomenological OA feedback

`simulate_oa_feedback()` is a hypothesis-generating synthesis, not a paper equation or a clinically calibrated progression model. It returns a typed, dictionary-compatible trajectory for:

- normalized mechanical exposure and overload;
- cartilage degradation (`damage` remains a compatibility alias);
- inflammation;
- subchondral-bone adaptation;
- pain/activity adaptation;
- a normalized cartilage-property fraction.

All dynamic states lie in `[0, 1]`. Saturating source terms and proportional sink terms make that interval forward-invariant; output clipping is not used to conceal an unstable trajectory. Rate coefficients have units of inverse years, amplification/reduction coefficients are dimensionless, and `systemic_modifier` is a normalized inflammatory source per year. The property fraction is a relative model state, not a measured modulus. None of the defaults is a biomarker, fitted treatment-response coefficient, or individual disease forecast.

## 6. Uncertainty and ML interpretation

Activity loads and material ranges represent population, site, protocol, and specimen variability. A deterministic scenario is not biological truth. Monte Carlo output quantifies uncertainty under the chosen input distributions and parent equations; it does not account automatically for structural model error, omitted correlations, or validation uncertainty.

The surrogate learns synthetic output from the reduced-order parent model. Held-out R^2, MAE, and RMSE measure surrogate fidelity within the sampled domain. A surrogate can faithfully reproduce its parent simulation while the parent simulation itself remains biologically incorrect or insufficiently validated.

## 7. Digital-model maturity

`DigitalTwinMaturity` defines exactly four levels:

| Level | Minimum interpretation |
|---|---|
| `STATIC_MODEL` (`static_model`) | No observation assimilation has occurred |
| `DIGITAL_SHADOW` (`digital_shadow`) | Patient/model state is updated one-way from observations with represented uncertainty; this does not imply counterfactual capability |
| `RESEARCH_TWIN` (`research_twin`) | Repeated state updating, data assimilation, uncertainty estimation, and research counterfactual prediction are present, but clinical external validation is absent |
| `CLINICALLY_VALIDATED_TWIN` (`clinically_validated_twin`) | Repeated patient-state updating, data assimilation, counterfactual prediction, uncertainty estimation, and prospective external validation are all demonstrated; clinical utility and applicable governance must also be addressed |

`DigitalShadow` implements only independent scalar Gaussian updates with an identity observation model. It assumes finite, unbiased, conditionally independent observations; optional process variance represents absolute state variance per update interval. It is not a general Kalman filter, does not drive the multiscale model automatically, and provides no validated counterfactual policy. Its maturity report is derived from actual assimilation history and can reach at most `DIGITAL_SHADOW`; counterfactual prediction, prospective external validation, clinical utility, and regulatory monitoring remain false.

## 8. Equation units and validity summary

This table describes the implemented relation, not validation of a complete model. Links identify verified provenance for a formulation or its historical basis; they do not imply that the repository output has been experimentally validated. The packaged [model registry](../src/kneemechbridge/model_registry.json) records the fuller reference roles and distinctions.

| Implementation | Output and required units | Validity domain and principal limitation |
|---|---|---|
| `floating_axis` | Unit direction, dimensionless; finite nonparallel 3-vectors | Grood-Suntay floating-axis construction; near-parallel axes are undefined and rejected. Primary source: [Grood and Suntay, DOI 10.1115/1.3138397](https://doi.org/10.1115/1.3138397) |
| `newton_euler_force`, `newton_euler_moment` | Force N; moment N m; mass kg, acceleration m/s^2, inertia kg m^2 | Rigid-segment balance in one consistent frame; moment implementation requires a symmetric positive-definite inertia tensor |
| `generalized_loads` | Generalized force/torque units follow each coordinate | Algebraic `M qddot + C qdot + G`; supplied matrices must already embody the chosen coordinates and model; not a full inverse-dynamics workflow |
| `static_muscle_optimization` | Activation fraction; moment arms m, forces N, target moment N m | Static feasible equilibrium with a chosen activation-power cost; omits EMG, passive moments, and nonlinear muscle dynamics. The code is a simplified adaptation of the criterion family represented by [Crowninshield-Brand, DOI 10.1016/0021-9290(81)90035-X](https://doi.org/10.1016/0021-9290(81)90035-X) |
| `hill_muscle_force` | Tendon-directed force N; normalized force factors, angle rad | Generic normalized Hill-type algebraic snapshot; no activation, fibre-length, tendon, or fatigue dynamics. Historical basis: [Hill, DOI 10.1098/rspb.1938.0050](https://doi.org/10.1098/rspb.1938.0050); it is not Hill's original dynamic experiment reproduced verbatim |
| `hertz_contact_radius`, `hertz_peak_pressure` | Radius m and peak pressure Pa; force N, effective radius m, effective modulus Pa | Compressive, frictionless, non-adhesive, small-strain contact of locally spherical elastic half-spaces; not biphasic cartilage contact. Primary source: [Hertz, DOI 10.1515/crll.1882.92.156](https://doi.org/10.1515/crll.1882.92.156) |
| `darcy_flux` | Flux m/s; pressure gradient Pa/m; `k` in m^4/(N s) | `k` is hydraulic permeability with viscosity already incorporated, not intrinsic permeability in m^2; continuum relation with a user/model-supplied gradient. Historical source: Darcy (1856, no DOI); cartilage convention: [Mow et al., DOI 10.1115/1.3138202](https://doi.org/10.1115/1.3138202) |
| `consolidation_time_s` | Time s; thickness m, aggregate modulus Pa, hydraulic permeability m^4/(N s) | Characteristic `h^2/(H_A k)` scaling only; exact geometry and boundary-condition constants are omitted. Biphasic foundation: [Mow et al., DOI 10.1115/1.3138202](https://doi.org/10.1115/1.3138202) |
| `qlv_stress` | Stress Pa; time s, strain rate 1/s, elastic tangent Pa | One-dimensional hereditary integral evaluated by composite trapezoidal numerical quadrature on increasing, possibly non-uniform samples. Relaxation must be the dimensionless reduced function `g`, with `g(0)=1`, not a modulus in Pa. Canonical source: Fung (1972), *Stress-Strain-History Relations of Soft Tissues in Simple Elongation* (no DOI) |
| `hgo_strain_energy` | Isochoric energy density Pa; `mu`, `k1` Pa; barred invariants, `k2`, `kappa` dimensionless | Two-family isochoric/distortional dispersed-fibre GOH/HGO-type energy with tension-only Macaulay response; no volumetric term. The exact `kappa` formulation is [Gasser-Ogden-Holzapfel, DOI 10.1098/rsif.2005.0073](https://doi.org/10.1098/rsif.2005.0073); [Holzapfel-Gasser-Ogden, DOI 10.1023/A:1010835316564](https://doi.org/10.1023/A:1010835316564) is the historical non-dispersed base |
| `bone_density_rate` | Density-rate units are supplied by `B`; stress Pa and strain dimensionless | Schematic strain-energy-density mechanostat with a lazy zone; tensor/Voigt conventions and calibration remain caller responsibilities. Context: [Carter, DOI 10.1007/BF02406129](https://doi.org/10.1007/BF02406129), [Huiskes et al., DOI 10.1016/0021-9290(87)90030-3](https://doi.org/10.1016/0021-9290(87)90030-3), and [Weinans et al., DOI 10.1016/0021-9290(92)90056-7](https://doi.org/10.1016/0021-9290(92)90056-7); the code is not a verbatim calibrated law from any one paper |
| `micropipette_modulus` | Elastic modulus Pa; pressure Pa and lengths m | Homogeneous, isotropic, incompressible, linear-elastic half-space with a prescribed wall factor; no viscoelastic or finite-geometry correction. Primary source: [Theret et al., DOI 10.1115/1.3108430](https://doi.org/10.1115/1.3108430) |
| `standard_linear_solid_relaxation` | Relaxation modulus Pa; time and `tau` s | Linear SLS with `0 <= G_inf <= G_0`; divide by `G_0` before supplying it as QLV's dimensionless reduced relaxation function. Historical generic reference: Zener (1948), *Elasticity and Anelasticity of Metals* (no DOI) |
| `conical_indentation_force`, `spherical_indentation_force` | Force N; modulus Pa, indentation/radius m, cone angle rad | Rigid indenter on a homogeneous isotropic linear-elastic half-space, frictionless and non-adhesive; small-strain/small-indentation scope, so finite thickness and layered cartilage effects are absent. Conical source: [Sneddon, DOI 10.1016/0020-7225(65)90019-4](https://doi.org/10.1016/0020-7225(65)90019-4); spherical basis: [Hertz, DOI 10.1515/crll.1882.92.156](https://doi.org/10.1515/crll.1882.92.156) |
| `finite_growth_decomposition` | Dimensionless deformation-gradient matrix | Kinematic `F = F_e F_g` for orientation-preserving square tensors; it supplies no growth law, constitutive response, or biological calibration. Primary source: [Rodriguez-Hoger-McCulloch, DOI 10.1016/0021-9290(94)90021-3](https://doi.org/10.1016/0021-9290(94)90021-3) |
| `channel_open_probability` | Probability fraction; membrane tensions and slope N/m | Stable generic logistic recruitment; phenomenological and not a validated tissue-strain-to-channel transfer. Bacterial-channel energetic antecedents ([Markin-Martinac, DOI 10.1016/S0006-3495(91)82147-6](https://doi.org/10.1016/S0006-3495(91)82147-6); [Sukharev et al., DOI 10.1085/jgp.113.4.525](https://doi.org/10.1085/jgp.113.4.525)) are not human PIEZO/TRPV4 calibration sources |

## 9. Conservative nonclaims

KneeMechBridge does not claim to:

- reproduce a full OpenSim/AnyBody musculoskeletal or subject-specific FE model;
- predict local tissue stress or strain from joint force without geometry and calibration;
- infer a universal mechanosensor threshold or calibrated matrix-turnover response;
- predict an individual's OA progression, pain, or treatment response;
- promote preclinical, ex vivo, computational, or surrogate evidence to clinical validation;
- provide diagnosis, treatment recommendations, or clinical decision support;
- constitute a research twin or clinically validated digital twin.

These limitations are part of the model definition, not merely user-interface disclaimers.
