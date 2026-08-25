# Model provenance registry

The canonical registry is the packaged, machine-readable
[`model_registry.json`](../src/kneemechbridge/model_registry.json). This page is a
human-readable audit summary. Use `kneemechbridge.list_models()` for complete
inputs, outputs, units, references and reference roles.

A citation establishes provenance for an equation or modelling idea. It does not
establish that a KneeMechBridge output is experimentally, clinically, or
patient-specifically validated.

## DOI audit result

The suspected Grood-Suntay correction was investigated and rejected:

- `10.1115/1.3138397` is Grood and Suntay (1983), *A Joint Coordinate System for
  the Clinical Description of Three-Dimensional Motions: Application to the Knee*.
  It remains the floating-axis source.
- `10.1115/1.3138202` is Mow, Kuei, Lai and Armstrong (1980), *Biphasic Creep and
  Stress Relaxation of Articular Cartilage in Compression: Theory and
  Experiments*. It is now attached to biphasic cartilage and consolidation.

The dispersed fibre term implemented in `hgo_strain_energy`, including `kappa`,
maps exactly to Gasser-Ogden-Holzapfel (2006), DOI
`10.1098/rsif.2005.0073`. Holzapfel-Gasser-Ogden (2000), DOI
`10.1023/A:1010835316564`, is retained as the non-dispersed historical base.

## Paper-to-code summary

| Model | Repository implementation | Paper mapping | Original or closest verified source | Status | Principal assumptions and validity domain |
|---|---|---|---|---|---|
| Grood-Suntay floating axis | `equations.floating_axis` | Appendix A1 | Grood-Suntay 1983, `10.1115/1.3138397` | Direct equation | One geometric component of the JCS; finite nonparallel axes |
| Newton-Euler balance | `newton_euler_force`, `newton_euler_moment` | Appendix A2 | Newton/Euler classical mechanics, no modern DOI asserted | Direct equation | Rigid body; one frame; moment about centre of mass |
| Lagrange generalized loads | `generalized_loads` | Sec. 2.2 / Appendix A3 | Classical Lagrangian mechanics; modern matrix notation | Direct equation | Caller supplies coordinate-consistent `M`, `C`, and `G` |
| Static muscle optimisation | `static_muscle_optimization` | Appendix A4 | Crowninshield-Brand 1981, `10.1016/0021-9290(81)90035-X` | Reduced adaptation | Static feasible moment equilibrium and chosen power cost |
| Hill-type actuator | `hill_muscle_force` | Appendix A5 | Hill 1938, `10.1098/rspb.1938.0050`; Zajac 1989 context | Reduced snapshot | Normalized algebraic factors; no activation or tendon dynamics |
| Hertz contact | `hertz_contact_radius`, `hertz_peak_pressure` | Appendix A6 | Hertz 1882, `10.1515/crll.1882.92.156` | Direct reference equation | Spherical elastic half-spaces; small strain; not cartilage validation |
| Darcy flow | `darcy_flux` | Sec. 3.1 / Eq. 2 | Darcy 1856; Mow 1980 tissue convention | Direct equation | Hydraulic permeability includes viscosity; supplied pressure gradient |
| Biphasic time scale | `consolidation_time_s` | Sec. 3.1 | Mow et al. 1980, `10.1115/1.3138202` | Reduced scaling | Omits geometry/boundary factor and the full biphasic solution |
| QLV | `qlv_stress` | Appendix A8 | Fung 1972 chapter, no DOI | Direct numerical integral | 1D, zero prehistory, dimensionless `g(0)=1`, trapezoidal quadrature |
| Dispersed GOH/HGO energy | `hgo_strain_energy` | Appendix A9 | GOH 2006, `10.1098/rsif.2005.0073`; HGO 2000 base | Partial direct equation | Isochoric, two families, tension only; no volumetric term |
| Bone mechanostat | `bone_density_rate` | Appendix A10 | Carter 1984; Huiskes 1987; Weinans 1992 | Schematic synthesis | Caller-defined units/calibration and tensor convention |
| Micropipette aspiration | `micropipette_modulus` | Appendix A11 | Theret et al. 1988, `10.1115/1.3108430` | Direct equation | Homogeneous incompressible elastic half-space |
| Standard linear solid | `standard_linear_solid_relaxation` | Appendix A12 | Zener 1948, no DOI | Direct generic equation | Single exponential; dimensional modulus is not a QLV reduced kernel |
| Indentation | conical and spherical indentation functions | Appendix A13 | Sneddon 1965, `10.1016/0020-7225(65)90019-4`; Hertz 1882 | Direct reference equations | Linear half-space; small indentation; no finite-thickness correction |
| Finite growth | `finite_growth_decomposition` | Appendix A14 | Rodriguez et al. 1994, `10.1016/0021-9290(94)90021-3` | Kinematics only | Orientation-preserving `F = F_e F_g`; no evolution law |
| Channel recruitment | `channel_open_probability` | Sec. 5.1 / Eq. 3 | Generic Boltzmann logistic; bacterial-channel antecedents only | Phenomenological equation | Not a calibrated human PIEZO/TRPV4 threshold |
| Activity loading | `activities.ACTIVITY_LOADS` | Table 1 | Kutzner et al. 2010, `10.1016/j.jbiomech.2010.03.046` | Empirical scenario | Five-subject instrumented-TKR cohort means; not native-knee norms |
| Tissue load sharing | `MultiscaleKneeModel.simulate` | Fig. 2 / Sec. 3.1 | Repository reduction with Mow biphasic context | Reduced order | Effective area, one time scale, linear mean strain; not a local FE field |
| Membrane transfer | `MembraneTransferConfig` and `simulate` | Fig. 2 boundary | No source claimed | Opt-in heuristic | One uncalibrated scalar coupling; sensitivity use only |
| Matrix turnover | `BiologicalTurnoverSignal` | Fig. 2 boundary | No equation claimed | Withheld | Unavailable rather than populated with a speculative mechanism |
| OA feedback | `simulate_oa_feedback` | Fig. 3 concept | Repository synthesis | Hypothesis model | Normalized invariant states; no longitudinal clinical calibration |
| Monte Carlo uncertainty | `uncertainty.monte_carlo` | Sec. 6 | Repository implementation | Demonstration | Independent uncalibrated scenario distributions |
| ExtraTrees surrogate | `surrogate.train_surrogate` | Sec. 6.4 | Repository implementation | Demonstration | Synthetic parent-model fidelity only; range-based OOD warning |
| Validation ladder | `evidence.validation_ladder` | Fig. 2 | Repository architecture | Metadata | Scale-specific evidence status; no cross-scale promotion |
| Digital shadow | `digital_shadow.DigitalShadow` | Sec. 6.4 | Repository demonstration | Digital shadow | Scalar independent-Gaussian assimilation; no counterfactual model |

## Citation-file status

`CITATION.cff` describes the software at its root and now includes the published
review as its verified preferred citation: Stańczak, Kacprzak and
Hagner-Derengowska (2026), *International Journal of Molecular Sciences* 27(16),
7462, [DOI 10.3390/ijms27167462](https://doi.org/10.3390/ijms27167462). The
article's publication date is separate from the software's release date; no
top-level `date-released` is asserted without an actual tagged/archive release.

The published article's bibliography is available through the version of record,
but it has not been imported wholesale into this repository. The registry therefore
uses stable author-year identifiers and published section labels rather than
duplicating numeric reference numbers. Parameter-range rows remain author-curated
scenario bounds; their row-level primary citations still require a separate audit,
and the values must not be presented as source-verified population ranges.
