# Paper-to-code mapping

The associated critical review has been published as [*From Joint Loading to
Osteoarthritis: A Multiscale Review of Knee Mechanobiology and Digital
Modelling*](https://doi.org/10.3390/ijms27167462), *International Journal of
Molecular Sciences* **27**(16), 7462 (2026). This mapping follows that version of
record.

The canonical, machine-readable record is the packaged
[`model_registry.json`](../src/kneemechbridge/model_registry.json), exposed in Python
through `kneemechbridge.list_models()`, `get_model()`, and `models_for_output()`.
Its reference roles distinguish an original formulation, a historical basis, a
validation anchor, and a repository synthesis.

This document distinguishes three categories:

1. equations or representative values operationalized from the published article;
2. deliberately reduced numerical implementations whose validity domain remains narrower than the scientific phenomenon;
3. repository-level architecture or hypothesis layers that are not equations published by the review.

"Direct equation" below means that the algebraic relation is represented in code. It does not mean that boundary conditions, parameters, a complete model, or predictions have been validated.

| Published article component | Repository implementation | Mapping status |
|---|---|---|
| Sec. 2.2 inverse dynamics, `M(q) qddot + C(q,qdot) qdot + G(q) = tau` | `equations.generalized_loads` | Direct algebraic relation; caller supplies the coordinate-specific model |
| Table 1 representative TKR activity loads | `activities.ACTIVITY_LOADS`, `data/activity_loads.csv` | Exact cohort-mean peaks from five instrumented TKR subjects in [Kutzner et al., DOI 10.1016/j.jbiomech.2010.03.046](https://doi.org/10.1016/j.jbiomech.2010.03.046); not native-knee norms |
| Sec. 3.1 Darcy relation, `q = -k grad(p)` | `equations.darcy_flux` | Direct historical Darcy relation using cartilage hydraulic permeability in m^4/(N s), not intrinsic permeability in m^2; [Mow et al., DOI 10.1115/1.3138202](https://doi.org/10.1115/1.3138202) supplies the biphasic cartilage context |
| Biphasic consolidation scaling, `t ~ h^2/(H_A k)` | `equations.consolidation_time_s` | Reduced characteristic scale based on [Mow et al., DOI 10.1115/1.3138202](https://doi.org/10.1115/1.3138202); not their full solution and geometry/boundary factor omitted |
| Table 3 representative parameter variability | `parameters.PARAMETER_RANGES`, `data/parameter_ranges.csv` | Repository range table with row-level literature source IDs still pending; not calibrated distributions for an individual |
| Sec. 5.1 mechanosensitive-channel two-state relation | `equations.channel_open_probability` | Generic phenomenological logistic relation; not a tissue-strain threshold |
| Appendix A1 floating axis | `equations.floating_axis` | Direct construction with numerical degeneracy checks; [Grood-Suntay primary source, DOI 10.1115/1.3138397](https://doi.org/10.1115/1.3138397) |
| Appendix A2 Newton-Euler equations | `equations.newton_euler_force`, `equations.newton_euler_moment` | Direct rigid-segment balance relations |
| Appendix A4 static muscle optimization | `equations.static_muscle_optimization` | Simplified adaptation of a normalized muscle-recruitment cost; [Crowninshield-Brand, DOI 10.1016/0021-9290(81)90035-X](https://doi.org/10.1016/0021-9290(81)90035-X) is a seminal criterion, not a verbatim code specification |
| Appendix A5 Hill actuator | `equations.hill_muscle_force` | Generic normalized Hill-type algebraic snapshot; [Hill historical source, DOI 10.1098/rspb.1938.0050](https://doi.org/10.1098/rspb.1938.0050); dynamic musculotendon state evolution omitted |
| Appendix A6 Hertz contact | `equations.hertz_contact_radius`, `equations.hertz_peak_pressure` | Elastic spherical-half-space reference from [Hertz, DOI 10.1515/crll.1882.92.156](https://doi.org/10.1515/crll.1882.92.156); not cartilage contact validation |
| Appendix A8 QLV | `equations.qlv_stress` | Reduced one-dimensional Fung-type hereditary integral using composite trapezoidal quadrature; requires dimensionless reduced relaxation `g(0)=1`; canonical Fung (1972) chapter has no DOI |
| Appendix A9 dispersed GOH/HGO-type energy | `equations.hgo_strain_energy` | Isochoric two-fibre, tension-only implementation; volumetric energy omitted. Exact `kappa` dispersion source: [Gasser-Ogden-Holzapfel, DOI 10.1098/rsif.2005.0073](https://doi.org/10.1098/rsif.2005.0073); [HGO 2000, DOI 10.1023/A:1010835316564](https://doi.org/10.1023/A:1010835316564) is the non-dispersed foundation |
| Appendix A10 bone SED adaptation | `equations.bone_density_rate` | Schematic synthesis related to Carter/Huiskes/Weinans mechanostat work; not a verbatim calibrated law. Exact reference roles and DOIs are in the registry |
| Appendix A11 micropipette aspiration | `equations.micropipette_modulus` | Direct homogeneous half-space relation from [Theret et al., DOI 10.1115/1.3108430](https://doi.org/10.1115/1.3108430) |
| Appendix A12 standard-linear-solid relaxation | `equations.standard_linear_solid_relaxation` | Classical Zener/Poynting-Thomson dimensional modulus relation; normalize by `G0` before use in QLV; no single tissue-specific primary paper is claimed |
| Appendix A13 indentation | `equations.conical_indentation_force`, `equations.spherical_indentation_force` | Conical [Sneddon, DOI 10.1016/0020-7225(65)90019-4](https://doi.org/10.1016/0020-7225(65)90019-4) and spherical Hertz elastic-half-space relations; finite thickness and layered tissue omitted |
| Appendix A14 finite growth | `equations.finite_growth_decomposition` | Direct kinematic matrix product from [Rodriguez-Hoger-McCulloch, DOI 10.1016/0021-9290(94)90021-3](https://doi.org/10.1016/0021-9290(94)90021-3); no growth evolution law |
| Fig. 2 transmission framework | Typed states and `StageMetadata` in `multiscale.MultiscaleKneeModel` | Repository architecture implementing explicit scale boundaries |
| Tissue-scale solid strain in the reduced pipeline | `TissueMechanicalState.apparent_solid_strain` | Repository linear estimate `solid_stress / aggregate_modulus`; not a local FE or finite-strain result |
| Fig. 2 validation framework | `evidence.ValidationStage`, `ValidationGate`, `validation_ladder` | Runtime, output-specific validation architecture including turnover and `NOT_EVALUATED` |
| Mechanosensor-to-matrix turnover link | `multiscale.BiologicalTurnoverSignal` | Explicitly withheld typed state; no equation inferred |
| Sec. 6.4 ML surrogates | `surrogate.train_surrogate` | Demonstration on synthetic parent-model data; fidelity is not biological validity |
| Sec. 6.4 digital-model maturity | `digital_shadow.DigitalTwinMaturity`, `DigitalShadow` | Explicit maturity vocabulary plus a scalar assimilation demonstration capped at digital-shadow maturity |
| Fig. 3 OA positive feedback | `oa_feedback.simulate_oa_feedback`, `OAFeedbackTrajectory` | **Phenomenological repository synthesis, not a paper equation or clinical progression model** |

## Typed pipeline and runtime validation

The executable reduced-order path is:

`SimulationConfig -> WholeJointLoadState -> TissueMechanicalState -> CellMechanicalStimulus -> MechanosensorResponse -> BiologicalTurnoverSignal`

Every state retains its own units, assumptions, uncertainty statement, validation anchor, `ModelType`, and `ValidationStatus`. Flat `SimulationResult` properties exist for compatibility only.

The validation ladder contains six independent stages: whole joint, tissue, chondron, cell, turnover, and clinical progression. For the default run, cell transfer, turnover, and progression are `NOT_EVALUATED`. Enabling the heuristic cell transfer changes only chondron to `UNCALIBRATED` and cell to `ILLUSTRATIVE`; it does not validate either stage and does not activate turnover or clinical progression.

The empirical validation evidence class and the computational model-evidence class are recorded separately. This prevents human telemetry anchoring at the force scale from being presented as validation of tissue pressure, cell mechanics, turnover, or OA progression.

## OA synthesis kept separate

The OA module uses normalized, forward-invariant states for mechanical exposure/overload, cartilage degradation, inflammation, subchondral-bone adaptation, pain/activity adaptation, and cartilage-property fraction. Production terms saturate as a state approaches one and sink terms act proportionally, so bounded output is not created by clipping runaway dynamics. Rates have inverse-year units. The coefficients are hypothesis-generating defaults without longitudinal clinical calibration, and the cartilage-property fraction is not a measured material modulus.

No current paper-to-code mapping justifies connecting the optional channel probabilities to the OA trajectory. The dashboard modules may be explored side by side, but this does not make them one validated causal model.

## Digital maturity terminology

The exact levels are:

- `STATIC_MODEL` / `static_model`;
- `DIGITAL_SHADOW` / `digital_shadow`;
- `RESEARCH_TWIN` / `research_twin`;
- `CLINICALLY_VALIDATED_TWIN` / `clinically_validated_twin`.

A twin requires repeated patient-state updating, data assimilation, counterfactual prediction, uncertainty estimation, and external validation. `DigitalShadow` performs only independent scalar Gaussian updates with optional process variance. It reports actual update history but has no counterfactual predictor, prospective external validation, demonstrated clinical utility, or regulatory monitoring, and therefore cannot classify itself above `DIGITAL_SHADOW`.

## Important article qualifications preserved in code

1. Representative TKR forces are not universal native-knee thresholds.
2. Reproducing total force does not validate local cartilage stress, apparent strain, or cell stimulus.
3. The reduced apparent strain is a linear scalar estimate; a warning threshold is a validity warning, not a biological threshold.
4. Tissue stress or strain cannot be converted directly into a universal PIEZO/TRPV4 threshold.
5. Cell-scale evidence does not validate matrix turnover, and preclinical evidence does not become clinical validation.
6. The OA feedback system is a bounded hypothesis model, not a longitudinal patient predictor.
7. ML surrogate accuracy is bounded by its training distribution and parent model.
8. A static or repeatedly updated model is not automatically a research or clinically validated twin.
9. Uncertainty and parameter identifiability should be propagated, while structural model uncertainty remains explicit.

For equation-specific units and limitations, including QLV, HGO, Darcy, Hertz, and indentation scope, see [scientific_scope.md](scientific_scope.md#8-equation-units-and-validity-summary).
