"""Research dashboard for the typed KneeMechBridge scale chain."""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kneemechbridge.activities import ACTIVITY_LOADS  # noqa: E402
from kneemechbridge.digital_shadow import DigitalShadow, Observation  # noqa: E402
from kneemechbridge.multiscale import (  # noqa: E402
    MembraneTransferConfig,
    MultiscaleKneeModel,
    SimulationConfig,
)
from kneemechbridge.oa_feedback import simulate_oa_feedback  # noqa: E402
from kneemechbridge.parameters import MechanicalParameters  # noqa: E402
from kneemechbridge.registry import models_for_output  # noqa: E402
from kneemechbridge.surrogate import train_surrogate  # noqa: E402
from kneemechbridge.uncertainty import (  # noqa: E402
    monte_carlo,
    sensitivity_summary,
    summarize,
)

st.set_page_config(page_title="KneeMechBridge", layout="wide")
st.title("KneeMechBridge")
st.caption("Transparent transmission and validation across knee mechanobiology scales")
st.error("Research software. Not for clinical diagnosis or treatment decisions.")
st.caption(
    "Reduced-order and hypothesis-generating components are labelled explicitly. "
    "No output is a patient-specific clinical prediction."
)

with st.sidebar:
    st.header("Joint and tissue inputs")
    with st.form("simulation_inputs"):
        activity = st.selectbox(
            "Activity / loading scenario",
            options=list(ACTIVITY_LOADS),
            format_func=lambda key: ACTIVITY_LOADS[key].label,
            index=list(ACTIVITY_LOADS).index("level_walking"),
        )
        mass = st.number_input("Body mass (kg)", 30.0, 200.0, 75.0, 1.0)
        loading_scale = st.slider("Additional loading scale", 0.0, 2.0, 1.0, 0.05)
        area = st.number_input("Effective contact area (mm^2)", 200.0, 4000.0, 1200.0, 50.0)
        thickness = st.number_input("Cartilage thickness (mm)", 0.5, 6.0, 2.2, 0.1)
        elapsed = st.number_input("Elapsed loading time (s)", 0.0, 3600.0, 1.0, 0.5)

        st.subheader("Mechanical parameters")
        modulus = st.slider("Aggregate cartilage modulus (MPa)", 0.1, 2.0, 1.05, 0.05)
        log10_permeability = st.slider(
            "log10 hydraulic permeability [m^4/(N s)]",
            -16.0,
            -14.0,
            math.log10(5.05e-15),
            0.05,
        )
        fluid_fraction = st.slider("Cartilage fluid fraction", 0.65, 0.85, 0.75, 0.01)
        heuristic = st.checkbox("Enable illustrative tissue-to-membrane transfer", value=False)
        coupling = st.slider(
            "Illustrative stress-to-membrane coupling",
            0.0,
            0.01,
            0.001,
            0.0001,
            disabled=not heuristic,
        )
        run_model = st.form_submit_button("Run multiscale model", type="primary")

candidate_config = SimulationConfig(
    body_mass_kg=mass,
    activity=activity,
    loading_scale=loading_scale,
    contact_area_mm2=area,
    cartilage_thickness_mm=thickness,
    elapsed_loading_s=elapsed,
    parameters=MechanicalParameters(
        cartilage_modulus_mpa=modulus,
        cartilage_permeability_m4_ns=10.0**log10_permeability,
        cartilage_fluid_fraction=fluid_fraction,
    ),
    allow_heuristic_cell_transfer=heuristic,
    membrane_transfer=MembraneTransferConfig(coupling_fraction=coupling),
)
if run_model or "simulation_result" not in st.session_state:
    st.session_state.simulation_config = candidate_config
    st.session_state.simulation_result = MultiscaleKneeModel().simulate(
        candidate_config,
        record_reproducibility=True,
    )

config = st.session_state.simulation_config
result = st.session_state.simulation_result

pipeline_tab, uncertainty_tab, surrogate_tab, oa_tab, validation_tab, maturity_tab = st.tabs(
    [
        "Scale chain",
        "Uncertainty",
        "ML surrogate",
        "OA hypothesis",
        "Validation ladder",
        "Digital maturity",
    ]
)

with pipeline_tab:
    st.subheader("Whole-joint load")
    whole_1, whole_2, whole_3 = st.columns(3)
    whole_1.metric("Peak contact force", f"{result.contact_force_n:.0f} N")
    whole_2.metric(
        "Activity multiplier", f"{result.whole_joint.activity_multiplier_bw:.2f} x body weight"
    )
    whole_3.metric("Scenario loading scale", f"{result.whole_joint.loading_scale:.2f}")

    st.subheader("Tissue mechanical state")
    tissue_1, tissue_2, tissue_3 = st.columns(3)
    tissue_1.metric("Mean contact pressure", f"{result.mean_contact_pressure_mpa:.3f} MPa")
    tissue_2.metric("Fluid pressure", f"{result.fluid_pressure_mpa:.3f} MPa")
    tissue_3.metric("Solid stress", f"{result.solid_stress_mpa:.3f} MPa")
    tissue_4, tissue_5, tissue_6 = st.columns(3)
    tissue_4.metric("Apparent solid strain", f"{result.apparent_solid_strain:.3f}")
    tissue_5.metric("Fluid-supported fraction", f"{100 * result.fluid_support_fraction:.1f}%")
    tissue_6.metric("Darcy flux", f"{result.darcy_flux_m_s:.2e} m/s")

    pressure_figure, pressure_axis = plt.subplots(figsize=(6.5, 3.2))
    pressure_axis.barh(
        ["Mean contact pressure"],
        [result.fluid_pressure_mpa],
        label="fluid-supported",
    )
    pressure_axis.barh(
        ["Mean contact pressure"],
        [result.solid_stress_mpa],
        left=[result.fluid_pressure_mpa],
        label="solid-supported",
    )
    pressure_axis.set_xlabel("Pressure contribution (MPa)")
    pressure_axis.legend()
    pressure_figure.tight_layout()
    st.pyplot(pressure_figure)
    plt.close(pressure_figure)

    st.subheader("Cell stimulus and mechanosensor response")
    if result.membrane_tension_mn_m is None:
        st.info(
            "Cell-scale transfer is withheld in this run because no validated "
            "tissue-to-membrane transfer is available."
        )
    else:
        cell_1, cell_2, cell_3 = st.columns(3)
        cell_1.metric("Membrane tension (illustrative)", f"{result.membrane_tension_mn_m:.3f} mN/m")
        cell_2.metric("PIEZO open probability", f"{result.piezo_open_probability:.3f}")
        cell_3.metric("TRPV4 open probability", f"{result.trpv4_open_probability:.3f}")

    st.subheader("Biological turnover transition")
    st.warning(result.turnover.reason)
    st.caption(
        "The architecture represents this scale explicitly, but it does not invent a "
        "matrix-turnover equation where calibration evidence is absent."
    )

    with st.expander("Warnings and validity qualifications", expanded=True):
        for warning in result.warnings:
            st.write(f"- {warning}")

with uncertainty_tab:
    st.write(
        "Monte Carlo samples independent, uncalibrated scenario distributions. "
        "The intervals below are not clinical confidence or credible intervals."
    )
    uncertainty_1, uncertainty_2 = st.columns(2)
    with uncertainty_1:
        sample_count = st.slider("Monte Carlo samples", 200, 3000, 1000, 100)
    with uncertainty_2:
        random_seed = st.number_input("Random seed", 0, 1_000_000, 42, 1)
    if st.button("Run uncertainty analysis", type="primary"):
        st.session_state.uncertainty_samples = monte_carlo(
            config,
            n=sample_count,
            seed=int(random_seed),
        )
    if "uncertainty_samples" in st.session_state:
        samples = st.session_state.uncertainty_samples
        interval_summary = summarize(samples)
        st.dataframe(interval_summary, width="stretch", hide_index=True)
        st.caption(samples.attrs["uncertainty"]["interval_interpretation"])

        uncertainty_figure, uncertainty_axis = plt.subplots(figsize=(7, 3.5))
        uncertainty_axis.hist(samples["fluid_pressure_mpa"], bins=35)
        uncertainty_axis.set_xlabel("Fluid pressure (MPa)")
        uncertainty_axis.set_ylabel("Monte Carlo count")
        uncertainty_axis.set_title("Scenario spread in reduced-order fluid pressure")
        uncertainty_figure.tight_layout()
        st.pyplot(uncertainty_figure)
        plt.close(uncertainty_figure)

        st.subheader("Sensitivity screening")
        sensitivity = sensitivity_summary(samples)
        st.dataframe(sensitivity, width="stretch", hide_index=True)
        st.caption(sensitivity.attrs["interpretation"])

with surrogate_tab:
    st.write(
        "A surrogate can faithfully reproduce its parent simulation while the parent "
        "simulation itself may still be biologically incorrect or insufficiently validated."
    )
    st.caption(
        "Held-out metrics quantify surrogate fidelity only. The training data are synthetic "
        "outputs from this reduced-order parent model."
    )
    if st.button("Train reproducible surrogate"):
        st.session_state.surrogate_benchmark = train_surrogate(
            config,
            n_samples=1200,
            seed=42,
        )
    if "surrogate_benchmark" in st.session_state:
        benchmark = st.session_state.surrogate_benchmark
        metric_1, metric_2, metric_3 = st.columns(3)
        metric_1.metric("Held-out R^2", f"{benchmark.r2:.4f}")
        metric_2.metric("Held-out MAE", f"{benchmark.mae:.4f} MPa")
        metric_3.metric("Held-out RMSE", f"{benchmark.rmse:.4f} MPa")
        st.caption(f"Train n={benchmark.train_n}; test n={benchmark.test_n}; deterministic seed=42")
        bounds = pd.DataFrame(
            [
                {"feature": name, "training_min": low, "training_max": high}
                for name, (low, high) in benchmark.training_bounds.items()
            ]
        )
        st.dataframe(bounds, width="stretch", hide_index=True)
        st.info(
            "Predictions outside any displayed training range trigger a simple "
            "out-of-distribution warning; this is a heuristic, not proof of safety."
        )
        st.warning(
            "Surrogate fidelity metrics describe the synthetic parent model, not "
            "biological or clinical validity."
        )

with oa_tab:
    st.warning(
        "This phenomenological OA model is hypothesis-generating and is not calibrated to "
        "longitudinal clinical data. No validated turnover link connects it automatically "
        "to the tissue or cell outputs above."
    )
    oa_1, oa_2, oa_3 = st.columns(3)
    with oa_1:
        years = st.slider("Simulation horizon (years)", 1, 50, 10)
    with oa_2:
        exposure = st.slider(
            "Normalized mechanical exposure",
            0.0,
            2.0,
            float(min(config.loading_scale, 2.0)),
            0.05,
        )
    with oa_3:
        systemic = st.slider("Inflammatory source (1/year)", 0.0, 0.10, 0.01, 0.005)
    oa = simulate_oa_feedback(years, exposure, systemic)
    oa_figure, oa_axis = plt.subplots(figsize=(8, 4))
    oa_axis.plot(oa["time_years"], oa["cartilage_degradation"], label="cartilage degradation")
    oa_axis.plot(oa["time_years"], oa["inflammation"], label="inflammation")
    oa_axis.plot(
        oa["time_years"],
        oa["subchondral_bone_adaptation"],
        label="subchondral bone adaptation",
    )
    oa_axis.plot(
        oa["time_years"],
        oa["pain_activity_adaptation"],
        label="pain/activity adaptation",
    )
    oa_axis.plot(
        oa["time_years"],
        oa["cartilage_property_fraction"],
        label="cartilage property fraction",
        linestyle="--",
    )
    oa_axis.set_xlabel("Years")
    oa_axis.set_ylabel("Normalized phenomenological state")
    oa_axis.set_ylim(0, 1)
    oa_axis.legend(ncol=2)
    oa_figure.tight_layout()
    st.pyplot(oa_figure)
    plt.close(oa_figure)
    final_1, final_2, final_3 = st.columns(3)
    final_1.metric("Final overload", f"{oa['overload'][-1]:.3f}")
    final_2.metric("Final degradation", f"{oa['cartilage_degradation'][-1]:.3f}")
    final_3.metric("Final property fraction", f"{oa['cartilage_property_fraction'][-1]:.3f}")
    with st.expander("OA model-domain warnings"):
        for warning in oa.domain_warnings:
            st.write(f"- {warning}")

with validation_tab:
    st.write(
        "Validation is output- and scale-specific. Success at one rung is never promoted "
        "automatically to a downstream rung."
    )
    validation_frame = pd.DataFrame(
        [
            {
                "stage": gate.stage.value,
                "output": gate.output,
                "run status": gate.status.value,
                "validation anchor": gate.anchor,
                "anchor evidence": gate.evidence.value,
                "model evidence": gate.model_evidence.value,
                "qualification": gate.qualification,
            }
            for gate in result.validation_gates
        ]
    )
    st.dataframe(validation_frame, width="stretch", hide_index=True)

    st.subheader("Transition metadata")
    metadata_frame = pd.DataFrame(
        [
            {
                "stage": metadata.stage.value,
                "model type": metadata.model_type.value,
                "maturity": metadata.maturity.value,
                "inputs": metadata.input_description,
                "outputs": metadata.output_description,
                "units": "; ".join(f"{name}: {unit}" for name, unit in metadata.units),
                "assumptions": "; ".join(metadata.assumptions),
                "uncertainty": metadata.uncertainty,
                "validation source": metadata.validation_source,
            }
            for metadata in result.stage_metadata()
        ]
    )
    st.dataframe(metadata_frame, width="stretch", hide_index=True)

    st.subheader("Model provenance and validation")
    st.caption(
        "These expandable records come from the packaged model registry. A citation "
        "identifies provenance; it does not validate this output for a new specimen or patient."
    )
    output_stages = {
        "contact_force_n": "whole_joint",
        "mean_contact_pressure_mpa": "tissue",
        "consolidation_time_s": "tissue",
        "fluid_support_fraction": "tissue",
        "fluid_pressure_mpa": "tissue",
        "solid_stress_mpa": "tissue",
        "apparent_solid_strain": "tissue",
        "darcy_flux_m_s": "tissue",
        "membrane_tension_mn_m": "chondron",
        "piezo_open_probability": "cell",
        "trpv4_open_probability": "cell",
        "net_matrix_turnover": "turnover",
    }
    for output_name, output_value in result.as_dict().items():
        if output_name == "activity":
            continue
        records = models_for_output(output_name)
        with st.expander(f"{output_name}: {output_value}"):
            if not records:
                st.write("No registry record declares this output.")
            for record in records:
                st.markdown(f"**{record.name}** (`{record.model_id}`)")
                st.write(f"Implementation: {', '.join(record.code_locations)}")
                st.write(
                    f"Paper mapping: {record.paper_section}; {record.paper_equation or 'none'}"
                )
                st.write("Units: " + "; ".join(f"{key}: {unit}" for key, unit in record.units))
                st.write("Assumptions: " + "; ".join(record.assumptions))
                if record.references:
                    for reference in record.references:
                        source = reference.citation
                        if reference.url is not None:
                            source += f" — {reference.url}"
                        st.write(f"Source ({reference.role}): {source}")
                else:
                    st.write(f"Source: {record.original_reference}")
                st.write(f"Validation anchor: {record.validation_anchor}")
                st.write(
                    f"Maturity: {record.implementation_maturity}; status: "
                    f"{record.implementation_status}"
                )
            stage = output_stages[output_name]
            relevant_warnings = [
                warning.message
                for warning in result.domain_warnings
                if warning.stage.value == stage
            ]
            if relevant_warnings:
                st.warning("Domain warnings: " + " | ".join(relevant_warnings))

    if result.reproducibility is not None:
        with st.expander("Run reproducibility metadata"):
            st.json(result.reproducibility.as_dict())

with maturity_tab:
    st.write(
        "This is a scalar data-assimilation demonstration, not a coupled clinical digital twin."
    )
    shadow = DigitalShadow(process_variance=0.0025)
    shadow.initialise("cartilage_modulus_mpa", 1.0, 0.3)
    shadow.assimilate(Observation("cartilage_modulus_mpa", 0.8, 0.15))
    shadow.assimilate(Observation("cartilage_modulus_mpa", 0.7, 0.10))
    state = shadow.state("cartilage_modulus_mpa")
    maturity_1, maturity_2 = st.columns(2)
    maturity_1.metric("Assimilated modulus", f"{state.value:.3f} MPa")
    maturity_2.metric("Posterior standard uncertainty", f"{state.uncertainty_sd:.3f} MPa")
    st.json(shadow.maturity_report())
    st.caption(
        "Research-twin or clinically validated-twin maturity would additionally require "
        "coupled counterfactual prediction, uncertainty estimation, repeated patient-state "
        "updates, and prospective external validation. Those requirements are unmet here."
    )
