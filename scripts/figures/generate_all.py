"""Generate the six publication figures for KneeMechBridge.

Run from the repository root after installing the project dependencies::

    python scripts/figures/generate_all.py

The command writes stable ``figure_[a-f]_*.png`` and ``.svg`` names to
``outputs/figures``. PNG files are saved at 320 dpi. All stochastic calculations
use fixed, figure-specific seeds. The uncertainty intervals are empirical scenario
spreads under explicitly uncalibrated assumptions; they are not clinical confidence
or credible intervals.
"""

from __future__ import annotations

import argparse
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from kneemechbridge import (
    ACTIVITY_LOADS,
    MultiscaleKneeModel,
    SimulationConfig,
)
from kneemechbridge.evidence import validation_ladder
from kneemechbridge.oa_feedback import (
    OAFeedbackParameters,
    simulate_oa_feedback,
)
from kneemechbridge.surrogate import FEATURES, train_surrogate
from kneemechbridge.uncertainty import monte_carlo

plt.switch_backend("Agg")


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "outputs" / "figures"
PNG_DPI = 320

# Okabe-Ito-inspired, colour-vision-deficiency-friendly palette.
INK = "#17212B"
MUTED = "#5D6975"
GRID = "#DCE2E7"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#7B61A8"
GREY = "#8A949E"
LIGHT_GREY = "#F2F4F6"

FIGURE_STEMS = {
    "a": "figure_a_multiscale_pipeline",
    "b": "figure_b_activity_joint_force",
    "c": "figure_c_monte_carlo_across_scales",
    "d": "figure_d_validation_ladder",
    "e": "figure_e_mechanistic_vs_surrogate",
    "f": "figure_f_oa_feedback_scenario",
}


def _set_style() -> None:
    """Apply a compact house style without requiring an external style package."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2.0,
            "svg.fonttype": "none",
            "svg.hashsalt": "kneemechbridge-publication-figures-v1",
        }
    )


def _label_panel(ax: Axes, letter: str) -> None:
    ax.text(
        -0.08,
        1.04,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )


def _clean_axis(ax: Axes, *, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis=grid_axis)
    ax.set_axisbelow(True)


def _save_figure(fig: Figure, stem: str, output_dir: Path) -> tuple[Path, Path]:
    """Save one figure in deterministic raster and vector forms, then close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    try:
        fig.savefig(
            png_path,
            dpi=PNG_DPI,
            bbox_inches="tight",
            pad_inches=0.08,
            metadata={"Software": "KneeMechBridge publication figure generator"},
        )
        fig.savefig(
            svg_path,
            bbox_inches="tight",
            pad_inches=0.08,
            metadata={
                "Creator": "KneeMechBridge publication figure generator",
                "Date": None,
            },
        )
    finally:
        plt.close(fig)
    return png_path, svg_path


def _add_box(
    ax: Axes,
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    body: str,
    edge_color: str,
    face_color: str,
    linestyle: str = "-",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6,
        edgecolor=edge_color,
        facecolor=face_color,
        linestyle=linestyle,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height * 0.70,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=INK,
        fontsize=10,
        fontweight="bold",
    )
    ax.text(
        x + width / 2,
        y + height * 0.34,
        body,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=8.2,
        linespacing=1.35,
    )


def _add_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    linestyle: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.7,
        color=color,
        linestyle=linestyle,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def figure_a(output_dir: Path) -> tuple[Path, Path]:
    """Figure A: implemented, heuristic, and withheld scale transitions."""
    result = MultiscaleKneeModel().simulate(
        SimulationConfig(activity="level_walking", allow_heuristic_cell_transfer=True)
    )

    fig, ax = plt.subplots(figsize=(13.6, 5.7))
    ax.set_axis_off()
    _label_panel(ax, "A")
    ax.text(
        0.0,
        1.04,
        "Multiscale load-transmission pipeline",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.0,
        0.985,
        "One reproducible level-walking scenario; values are model outputs, not patient estimates",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        color=MUTED,
    )

    y, width, height = 0.36, 0.142, 0.39
    xs = [0.005, 0.174, 0.343, 0.512, 0.681, 0.850]
    _add_box(
        ax,
        x=xs[0],
        y=y,
        width=width,
        height=height,
        title="Activity scenario",
        body="Level walking\n2.61 × body weight\nTKR cohort mean",
        edge_color=BLUE,
        face_color="#E9F4FA",
    )
    _add_box(
        ax,
        x=xs[1],
        y=y,
        width=width,
        height=height,
        title="Whole joint",
        body=(f"Resultant force\n{result.contact_force_n / 1000:.2f} kN\nempirical scenario"),
        edge_color=BLUE,
        face_color="#E9F4FA",
    )
    _add_box(
        ax,
        x=xs[2],
        y=y,
        width=width,
        height=height,
        title="Tissue mechanics",
        body=(f"Mean pressure\n{result.mean_contact_pressure_mpa:.2f} MPa\nreduced order"),
        edge_color=TEAL,
        face_color="#E7F5F0",
    )
    _add_box(
        ax,
        x=xs[3],
        y=y,
        width=width,
        height=height,
        title="Cell stimulus",
        body=(
            f"Membrane tension\n{result.membrane_tension_mn_m:.2f} mN m$^{{-1}}$\n"
            "heuristic / uncalibrated"
        ),
        edge_color=ORANGE,
        face_color="#FFF6DF",
        linestyle="--",
    )
    _add_box(
        ax,
        x=xs[4],
        y=y,
        width=width,
        height=height,
        title="Mechanosensors",
        body=(
            f"PIEZO $P_{{open}}$ {result.piezo_open_probability:.2f}\n"
            f"TRPV4 $P_{{open}}$ {result.trpv4_open_probability:.2f}\n"
            "illustrative"
        ),
        edge_color=ORANGE,
        face_color="#FFF6DF",
        linestyle="--",
    )
    _add_box(
        ax,
        x=xs[5],
        y=y,
        width=width,
        height=height,
        title="Turnover boundary",
        body="Matrix turnover\nnot computed\ntransition withheld",
        edge_color=GREY,
        face_color=LIGHT_GREY,
        linestyle=":",
    )

    centre_y = y + height / 2
    for left, right in zip(xs[:2], xs[1:3], strict=True):
        _add_arrow(
            ax,
            (left + width + 0.004, centre_y),
            (right - 0.004, centre_y),
            color=BLUE if left == xs[0] else TEAL,
        )
    for left, right in zip(xs[2:4], xs[3:5], strict=True):
        _add_arrow(
            ax,
            (left + width + 0.004, centre_y),
            (right - 0.004, centre_y),
            color=ORANGE,
            linestyle="--",
        )
    ax.plot(
        [xs[4] + width + 0.004, xs[5] - 0.018],
        [centre_y, centre_y],
        transform=ax.transAxes,
        color=GREY,
        linewidth=1.6,
        linestyle=":",
    )
    ax.text(
        xs[5] - 0.011,
        centre_y,
        "x",
        transform=ax.transAxes,
        color=VERMILLION,
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax.text(
        0.01,
        0.20,
        "Solid arrow",
        transform=ax.transAxes,
        color=INK,
        fontsize=8.5,
        fontweight="bold",
    )
    ax.plot([0.09, 0.14], [0.215, 0.215], transform=ax.transAxes, color=TEAL, linewidth=2)
    ax.text(
        0.155,
        0.20,
        "implemented numerical transition",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.5,
    )
    ax.text(
        0.405,
        0.20,
        "Dashed arrow",
        transform=ax.transAxes,
        color=INK,
        fontsize=8.5,
        fontweight="bold",
    )
    ax.plot(
        [0.50, 0.55],
        [0.215, 0.215],
        transform=ax.transAxes,
        color=ORANGE,
        linewidth=2,
        linestyle="--",
    )
    ax.text(
        0.565,
        0.20,
        "opt-in heuristic sensitivity only",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.5,
    )
    ax.text(
        0.805,
        0.20,
        "x  no calibrated transfer",
        transform=ax.transAxes,
        color=VERMILLION,
        fontsize=8.5,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.06,
        "Uniform effective contact area and reduced biphasic load sharing are assumed; "
        "no finite-element tissue field is solved.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=8.5,
    )
    return _save_figure(fig, FIGURE_STEMS["a"], output_dir)


def figure_b(output_dir: Path) -> tuple[Path, Path]:
    """Figure B: activity-to-resultant-force comparison for a fixed body mass."""
    activity_order = sorted(
        ACTIVITY_LOADS,
        key=lambda key: ACTIVITY_LOADS[key].mean_peak_force_percent_bw,
    )
    model = MultiscaleKneeModel()
    results = [
        model.simulate(SimulationConfig(activity=activity, body_mass_kg=75.0))
        for activity in activity_order
    ]
    forces_kn = np.array([result.contact_force_n for result in results]) / 1000.0
    labels = [ACTIVITY_LOADS[key].label for key in activity_order]
    bw_multipliers = [ACTIVITY_LOADS[key].body_weight_multiplier for key in activity_order]

    fig, ax = plt.subplots(figsize=(8.1, 5.8))
    _label_panel(ax, "B")
    positions = np.arange(len(labels))
    colors = [SKY if key != "level_walking" else BLUE for key in activity_order]
    bars = ax.barh(positions, forces_kn, color=colors, edgecolor="white", height=0.72)
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Representative peak tibiofemoral resultant force (kN)")
    ax.set_title("Activity scenario to whole-joint force", loc="left", pad=28)
    ax.text(
        0,
        1.01,
        "Conversion shown for a 75 kg body mass; labels report multiples of body weight",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=8.8,
    )
    _clean_axis(ax, grid_axis="x")
    ax.set_xlim(0, max(forces_kn) * 1.23)
    for bar, force, multiplier in zip(bars, forces_kn, bw_multipliers, strict=True):
        ax.text(
            force + 0.035,
            bar.get_y() + bar.get_height() / 2,
            f"{force:.2f} kN  ({multiplier:.2f} × BW)",
            va="center",
            ha="left",
            fontsize=8.2,
            color=INK,
        )
    fig.text(
        0.12,
        0.015,
        "Source: Kutzner et al. (2010), DOI 10.1016/j.jbiomech.2010.03.046; five "
        "instrumented-TKR subjects; not universal native-knee norms.",
        ha="left",
        color=MUTED,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.24, bottom=0.13, top=0.88, right=0.98)
    return _save_figure(fig, FIGURE_STEMS["b"], output_dir)


def _distribution_panel(
    ax: Axes,
    values: np.ndarray,
    *,
    title: str,
    xlabel: str,
    color: str,
) -> None:
    q05, median, q95 = np.quantile(values, [0.05, 0.50, 0.95])
    ax.hist(values, bins=28, density=True, color=color, alpha=0.70, edgecolor="white")
    ax.axvspan(q05, q95, color=color, alpha=0.10, linewidth=0)
    ax.axvline(q05, color=color, linestyle=":", linewidth=1.2)
    ax.axvline(q95, color=color, linestyle=":", linewidth=1.2)
    ax.axvline(median, color=INK, linewidth=1.6)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.tick_params(axis="y", labelleft=False, length=0)
    _clean_axis(ax, grid_axis="x")
    ax.text(
        0.03,
        0.94,
        f"median {median:.3g}\n90% range [{q05:.3g}, {q95:.3g}]",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.5},
    )


def figure_c(output_dir: Path) -> tuple[Path, Path]:
    """Figure C: seeded scenario uncertainty propagated across model scales."""
    seed = 24052025
    sample_count = 750
    samples = monte_carlo(
        SimulationConfig(
            activity="level_walking",
            allow_heuristic_cell_transfer=True,
        ),
        n=sample_count,
        seed=seed,
    )
    panels = (
        (
            samples["contact_force_n"].to_numpy(dtype=float) / 1000,
            "Whole joint",
            "Resultant force (kN)",
            BLUE,
        ),
        (
            samples["mean_contact_pressure_mpa"].to_numpy(dtype=float),
            "Tissue",
            "Mean pressure (MPa)",
            TEAL,
        ),
        (
            samples["membrane_tension_mn_m"].to_numpy(dtype=float),
            "Cell transfer (heuristic)",
            r"Membrane tension (mN m$^{-1}$)",
            ORANGE,
        ),
        (
            samples["piezo_open_probability"].to_numpy(dtype=float),
            "Mechanosensor (illustrative)",
            r"PIEZO $P_{open}$ (fraction)",
            PURPLE,
        ),
    )

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.3))
    _label_panel(axes[0], "C")
    for ax, (values, title, xlabel, color) in zip(axes, panels, strict=True):
        _distribution_panel(ax, values, title=title, xlabel=xlabel, color=color)
    fig.suptitle(
        "Seeded Monte Carlo propagation across scales",
        x=0.07,
        y=0.995,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.925,
        f"n = {sample_count}; seed = {seed}; independent, uncalibrated scenario distributions",
        ha="left",
        color=MUTED,
        fontsize=8.8,
    )
    fig.text(
        0.5,
        0.015,
        "Shaded spans are central 90% empirical scenario intervals, not clinical confidence "
        "or credible intervals. Cell-scale outputs require an opt-in heuristic transfer.",
        ha="center",
        color=MUTED,
        fontsize=8.1,
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.82, bottom=0.19, wspace=0.34)
    return _save_figure(fig, FIGURE_STEMS["c"], output_dir)


def figure_d(output_dir: Path) -> tuple[Path, Path]:
    """Figure D: stage-local validation ladder for the figure-suite scenario."""
    gates = validation_ladder(
        cell_transfer_evaluated=True,
        turnover_evaluated=False,
        progression_evaluated=True,
    )
    status_colors = {
        "anchored": BLUE,
        "model_dependent": TEAL,
        "uncalibrated": ORANGE,
        "illustrative": PURPLE,
        "not_evaluated": GREY,
    }
    stage_labels = {
        "whole_joint": "Whole joint",
        "tissue": "Tissue",
        "chondron": "Chondron transfer",
        "cell": "Cell / sensor",
        "turnover": "Matrix turnover",
        "clinical_progression": "Clinical progression",
    }

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(gates) - 0.15)
    ax.set_axis_off()
    _label_panel(ax, "D")
    ax.set_title("Validation is local to each scale", loc="left", pad=20, fontsize=14)
    ax.text(
        0,
        1.005,
        "Scenario shown: opt-in cell sensitivity and phenomenological OA trajectory",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=8.8,
    )
    ax.text(0.03, len(gates) - 0.62, "STAGE", color=MUTED, fontsize=8, fontweight="bold")
    ax.text(
        0.25,
        len(gates) - 0.62,
        "REPOSITORY STATUS",
        color=MUTED,
        fontsize=8,
        fontweight="bold",
    )
    ax.text(
        0.50,
        len(gates) - 0.62,
        "REQUIRED VALIDATION ANCHOR",
        color=MUTED,
        fontsize=8,
        fontweight="bold",
    )

    y_positions = np.arange(len(gates) - 1, -1, -1)
    for y, gate in zip(y_positions, gates, strict=True):
        status = gate.status.value
        color = status_colors[status]
        ax.hlines(y, 0.205, 0.965, color=GRID, linewidth=2.2, zorder=0)
        ax.scatter([0.205], [y], s=160, color=color, edgecolor="white", linewidth=1.2, zorder=2)
        ax.text(
            0.03,
            y,
            stage_labels[gate.stage.value],
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            0.25,
            y,
            status.replace("_", " ").upper(),
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=color,
        )
        anchor = "\n".join(textwrap.wrap(gate.anchor, width=61))
        ax.text(0.50, y + 0.11, anchor, va="center", ha="left", fontsize=8.2, color=INK)
        qualification = "\n".join(textwrap.wrap(gate.qualification, width=78))
        ax.text(
            0.50,
            y - 0.18,
            qualification,
            va="center",
            ha="left",
            fontsize=7.2,
            color=MUTED,
            linespacing=1.15,
        )

    ax.text(
        0.5,
        -0.55,
        "Evidence at one rung does not validate downstream scales. In particular, "
        "whole-joint telemetry does not validate tissue, cellular, turnover, or clinical outputs.",
        ha="center",
        va="center",
        fontsize=8.5,
        color=VERMILLION,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.89, bottom=0.06)
    return _save_figure(fig, FIGURE_STEMS["d"], output_dir)


def _r2_score(observed: np.ndarray, predicted: np.ndarray) -> float:
    residual_sum = float(np.sum((observed - predicted) ** 2))
    total_sum = float(np.sum((observed - np.mean(observed)) ** 2))
    return 1.0 - residual_sum / total_sum


def figure_e(output_dir: Path) -> tuple[Path, Path]:
    """Figure E: independent in-domain fidelity to the reduced parent model."""
    train_seed = 314159
    evaluation_seed = 314160
    config = SimulationConfig(activity="level_walking")
    benchmark = train_surrogate(
        config,
        target="fluid_pressure_mpa",
        n_samples=900,
        seed=train_seed,
    )
    evaluation = monte_carlo(config, n=360, seed=evaluation_seed)
    features = evaluation.loc[:, list(FEATURES)]
    in_domain = ~benchmark.out_of_distribution_mask(features)
    features = features.loc[in_domain]
    mechanistic = evaluation.loc[in_domain, "fluid_pressure_mpa"].to_numpy(dtype=float)
    predicted = benchmark.predict(features)
    residual = predicted - mechanistic
    r2 = _r2_score(mechanistic, predicted)
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))

    fig, (ax_main, ax_residual) = plt.subplots(
        2,
        1,
        figsize=(7.2, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.15], "hspace": 0.08},
    )
    _label_panel(ax_main, "E")
    scatter = ax_main.scatter(
        mechanistic,
        predicted,
        c=features["loading_scale"],
        cmap="viridis",
        s=25,
        alpha=0.78,
        linewidth=0.25,
        edgecolor="white",
    )
    low = min(float(mechanistic.min()), float(predicted.min()))
    high = max(float(mechanistic.max()), float(predicted.max()))
    padding = 0.04 * (high - low)
    limits = (low - padding, high + padding)
    ax_main.plot(limits, limits, color=INK, linestyle="--", linewidth=1.4, label="identity")
    ax_main.set_xlim(limits)
    ax_main.set_ylim(limits)
    ax_main.set_ylabel("Surrogate fluid pressure (MPa)")
    ax_main.set_title("Mechanistic parent model versus ML surrogate", loc="left")
    ax_main.legend(loc="lower right")
    _clean_axis(ax_main, grid_axis="both")
    metrics = (
        f"Independent in-domain evaluation (n = {len(mechanistic)})\n"
        f"$R^2$ = {r2:.3f}   RMSE = {rmse:.3f} MPa   MAE = {mae:.3f} MPa\n"
        f"Training seed {train_seed}; evaluation seed {evaluation_seed}"
    )
    ax_main.text(
        0.03,
        0.96,
        metrics,
        transform=ax_main.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": GRID, "alpha": 0.92, "pad": 5},
    )
    colorbar = fig.colorbar(scatter, ax=ax_main, pad=0.02, fraction=0.045)
    colorbar.set_label("Loading scale (dimensionless)")

    ax_residual.scatter(
        mechanistic,
        residual,
        c=features["loading_scale"],
        cmap="viridis",
        s=20,
        alpha=0.72,
        linewidth=0,
    )
    ax_residual.axhline(0, color=INK, linestyle="--", linewidth=1.2)
    ax_residual.set_xlabel("Mechanistic reduced-order fluid pressure (MPa)")
    ax_residual.set_ylabel("Residual\n(MPa)")
    _clean_axis(ax_residual, grid_axis="both")
    fig.text(
        0.5,
        0.01,
        "Surrogate agreement measures fidelity to this parent simulation only; it does not "
        "establish biological correctness or clinical validity.",
        ha="center",
        color=VERMILLION,
        fontsize=8.3,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.14, right=0.90, top=0.93, bottom=0.12)
    return _save_figure(fig, FIGURE_STEMS["e"], output_dir)


def _oa_scenario_ensemble(
    *,
    seed: int,
    sample_count: int,
    years: float,
    points: int,
) -> tuple[object, dict[str, np.ndarray]]:
    """Sample independent rate multipliers for an uncalibrated OA scenario band."""
    default = OAFeedbackParameters()
    rate_names = [item.name for item in fields(default) if item.name.endswith("_rate")]
    rng = np.random.default_rng(seed)
    keys = (
        "cartilage_degradation",
        "inflammation",
        "cartilage_property_fraction",
        "mechanical_exposure",
    )
    ensemble = {key: np.empty((sample_count, points), dtype=float) for key in keys}
    for index in range(sample_count):
        rates = {name: getattr(default, name) * float(rng.uniform(0.8, 1.2)) for name in rate_names}
        trajectory = simulate_oa_feedback(
            years,
            baseline_mechanical_exposure=1.25,
            systemic_modifier=0.01,
            params=replace(default, **rates),
            points=points,
        )
        for key in keys:
            ensemble[key][index] = trajectory[key]
    reference = simulate_oa_feedback(
        years,
        baseline_mechanical_exposure=1.25,
        systemic_modifier=0.01,
        params=default,
        points=points,
    )
    return reference, ensemble


def figure_f(output_dir: Path) -> tuple[Path, Path]:
    """Figure F: explicitly uncalibrated OA hypothesis trajectory and rate band."""
    seed = 8675309
    sample_count = 160
    reference, ensemble = _oa_scenario_ensemble(
        seed=seed,
        sample_count=sample_count,
        years=20.0,
        points=241,
    )
    specifications = (
        ("cartilage_degradation", "Cartilage degradation", TEAL, "Normalized state"),
        ("inflammation", "Inflammation", ORANGE, "Normalized state"),
        (
            "cartilage_property_fraction",
            "Cartilage property fraction",
            BLUE,
            "Fraction of reference",
        ),
        (
            "mechanical_exposure",
            "Mechanical exposure",
            PURPLE,
            "Normalized exposure",
        ),
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.1), sharex=True)
    _label_panel(axes[0, 0], "F")
    time_years = reference.time_years
    for ax, (key, title, color, ylabel) in zip(axes.flat, specifications, strict=True):
        q05, median, q95 = np.quantile(ensemble[key], [0.05, 0.50, 0.95], axis=0)
        ax.fill_between(
            time_years,
            q05,
            q95,
            color=color,
            alpha=0.20,
            linewidth=0,
            label="central 90% scenario band",
        )
        ax.plot(time_years, median, color=color, label="ensemble median")
        ax.plot(
            time_years,
            reference[key],
            color=INK,
            linewidth=1.3,
            linestyle="--",
            label="default coefficients",
        )
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel(ylabel)
        _clean_axis(ax, grid_axis="both")
    axes[1, 0].set_xlabel("Model time (years)")
    axes[1, 1].set_xlabel("Model time (years)")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[1, 0].set_ylim(0, 1)
    axes[0, 0].legend(loc="upper left", fontsize=7.7)
    fig.suptitle(
        "Phenomenological osteoarthritis feedback hypothesis",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.918,
        "NOT CLINICALLY CALIBRATED",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": VERMILLION, "edgecolor": "none"},
    )
    fig.text(
        0.5,
        0.875,
        f"Independent Uniform(0.8, 1.2) multipliers on rate coefficients only; "
        f"n = {sample_count}, seed = {seed}",
        ha="center",
        color=MUTED,
        fontsize=8.4,
    )
    fig.text(
        0.5,
        0.012,
        "Bands quantify an uncalibrated parameter-variation scenario, not patient variability, "
        "prognostic uncertainty, or treatment response. Normalized states are not biomarkers.",
        ha="center",
        color=VERMILLION,
        fontsize=8.1,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.12, hspace=0.31, wspace=0.25)
    return _save_figure(fig, FIGURE_STEMS["f"], output_dir)


FIGURE_GENERATORS: dict[str, Callable[[Path], tuple[Path, Path]]] = {
    "a": figure_a,
    "b": figure_b,
    "c": figure_c,
    "d": figure_d,
    "e": figure_e,
    "f": figure_f,
}


def generate_all(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    only: Sequence[str] | None = None,
) -> list[Path]:
    """Generate selected figures and return every written path."""
    _set_style()
    selected = list(FIGURE_GENERATORS if only is None else only)
    unknown = sorted(set(selected) - set(FIGURE_GENERATORS))
    if unknown:
        raise ValueError(f"Unknown figure labels: {', '.join(unknown)}")
    written: list[Path] = []
    for label in selected:
        written.extend(FIGURE_GENERATORS[label](output_dir))
    return written


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=tuple(FIGURE_GENERATORS),
        metavar="FIGURE",
        help="optional subset of figure labels: a b c d e f",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    written = generate_all(args.output_dir.resolve(), args.only)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
