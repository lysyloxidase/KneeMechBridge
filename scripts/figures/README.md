# Publication figure generator

From the repository root, after installing KneeMechBridge and its dependencies,
generate the complete figure suite with:

```powershell
uv run --frozen python scripts/figures/generate_all.py
```

To regenerate selected panels or use a separate output directory:

```powershell
uv run --frozen python scripts/figures/generate_all.py --only c e f
uv run --frozen python scripts/figures/generate_all.py --output-dir build/figures
```

The script forces Matplotlib's non-interactive `Agg` backend, closes every figure,
saves PNG files at 320 dpi, and writes matching editable SVG files. Stable outputs
under `outputs/figures/` are:

- `figure_a_multiscale_pipeline.{png,svg}`
- `figure_b_activity_joint_force.{png,svg}`
- `figure_c_monte_carlo_across_scales.{png,svg}`
- `figure_d_validation_ladder.{png,svg}`
- `figure_e_mechanistic_vs_surrogate.{png,svg}`
- `figure_f_oa_feedback_scenario.{png,svg}`

Fixed seeds are printed in Figures C, E, and F. Figure C uses the package's
independent, uncalibrated Monte Carlo assumptions. Figure E measures fidelity to
the reduced-order parent simulation, not biological validity. Figure F varies only
phenomenological rate coefficients by independent Uniform(0.8, 1.2) multipliers;
its band is an uncalibrated sensitivity scenario, not a patient distribution,
clinical interval, prognosis, or treatment prediction.
