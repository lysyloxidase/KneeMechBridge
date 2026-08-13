import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "reproduce_multiscale_case.py"


def _strict_load(path: Path) -> dict[str, object]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _run_example(output_dir: Path, *, samples: int = 32, seed: int = 17):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output-dir",
            str(output_dir),
            "--samples",
            str(samples),
            "--seed",
            str(seed),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_flagship_example_runs_with_one_command_and_writes_scientific_artifacts(tmp_path):
    output_dir = tmp_path / "case"
    completed = _run_example(output_dir)
    assert completed.returncode == 0, completed.stderr
    assert "KneeMechBridge flagship reproducible experiment" in completed.stdout
    assert "Cell (explicit heuristic)" in completed.stdout
    assert "not clinical confidence intervals" in completed.stdout

    expected_names = {
        "simulation_result.json",
        "nominal_outputs.csv",
        "uncertainty_samples.csv",
        "uncertainty_summary.csv",
        "experiment_report.json",
        "scientific_report.txt",
    }
    assert {path.name for path in output_dir.iterdir()} == expected_names

    report = _strict_load(output_dir / "experiment_report.json")
    simulation = report["simulation"]
    assert report["benchmark_case"]["case_id"] == "deep_knee_bend"
    assert report["numerical_protocol"]["random_seed"] == 17
    assert report["numerical_protocol"]["monte_carlo_sample_count"] == 32
    assert simulation["outputs"]["membrane_tension_mn_m"] is not None
    assert simulation["outputs"]["piezo_open_probability"] is not None
    assert report["validation_summary"]["whole_joint"] == "anchored"
    assert report["validation_summary"]["chondron"] == "uncalibrated"
    assert report["validation_summary"]["cell"] == "illustrative"
    assert report["validation_summary"]["turnover"] == "not_evaluated"
    assert report["uncertainty"]["metadata"]["calibrated"] is False
    assert (
        "not a calibrated clinical confidence" in report["uncertainty"]["interval_interpretation"]
    )
    warning_codes = {warning["code"] for warning in simulation["domain_warnings"]}
    assert "heuristic_cell_transfer_enabled" in warning_codes

    simulation_record = _strict_load(output_dir / "simulation_result.json")
    metadata = simulation_record["reproducibility"]
    assert metadata["random_seed"] == 17
    assert metadata["kneemechbridge_version"]
    assert metadata["python_version"]
    assert metadata["dependency_versions"]["numpy"]
    assert metadata["timestamp_utc"].endswith("+00:00")

    nominal = pd.read_csv(output_dir / "nominal_outputs.csv")
    samples = pd.read_csv(output_dir / "uncertainty_samples.csv")
    summary = pd.read_csv(output_dir / "uncertainty_summary.csv")
    assert len(nominal) == 1
    assert len(samples) == 32
    assert set(summary.columns) == {"metric", "q05", "median", "q95"}
    assert {
        "contact_force_n",
        "mean_contact_pressure_mpa",
        "darcy_flux_m_s",
        "membrane_tension_mn_m",
        "piezo_open_probability",
        "trpv4_open_probability",
    }.issubset(set(summary["metric"]))


def test_seeded_numerical_artifacts_are_byte_reproducible(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_run = _run_example(first, samples=24, seed=90210)
    second_run = _run_example(second, samples=24, seed=90210)
    assert first_run.returncode == 0, first_run.stderr
    assert second_run.returncode == 0, second_run.stderr

    for filename in (
        "nominal_outputs.csv",
        "uncertainty_samples.csv",
        "uncertainty_summary.csv",
    ):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
