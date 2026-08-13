"""Minimal reproducible example."""

from kneemechbridge.multiscale import MultiscaleKneeModel, SimulationConfig
from kneemechbridge.surrogate import train_surrogate
from kneemechbridge.uncertainty import monte_carlo, summarize


def main() -> None:
    cfg = SimulationConfig(
        body_mass_kg=75,
        activity="level_walking",
        contact_area_mm2=1200,
        cartilage_thickness_mm=2.2,
        elapsed_loading_s=1.0,
    )
    model = MultiscaleKneeModel()
    result = model.simulate(cfg)

    print("=== Cross-scale reduced-order result ===")
    for key, value in result.as_dict().items():
        print(f"{key}: {value}")

    print("\n=== Validation status ===")
    for stage, status in result.validation_summary().items():
        print(f"{stage}: {status}")

    print("\n=== Monte-Carlo uncertainty ===")
    samples = monte_carlo(cfg, n=500, seed=7)
    print(summarize(samples).to_string(index=False))

    print("\n=== ML surrogate fidelity benchmark ===")
    bench = train_surrogate(cfg, n_samples=1200, seed=7)
    print(f"R^2={bench.r2:.4f}; MAE={bench.mae:.4f} MPa; RMSE={bench.rmse:.4f} MPa")
    print("Reminder: surrogate fidelity to the parent model is not clinical validation.")


if __name__ == "__main__":
    main()
