import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from kneemechbridge.activities import ACTIVITY_LOADS
from kneemechbridge.benchmarks import (
    BENCHMARK_SCHEMA_VERSION,
    REQUIRED_SCENARIOS,
    BenchmarkSuite,
    load_benchmark_cases,
    metric_names,
    run_benchmark_suite,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmarks" / "cases.json"
REFERENCE = ROOT / "benchmarks" / "reference_results.json"
PACKAGED_CASES = ROOT / "src" / "kneemechbridge" / "benchmark_cases.json"


@pytest.fixture(scope="module")
def suite() -> BenchmarkSuite:
    return run_benchmark_suite(CASES)


@pytest.fixture(scope="module")
def reference() -> dict[str, object]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_cases_are_exactly_required_scenarios_with_current_tkr_loads():
    cases = load_benchmark_cases(CASES)
    assert tuple(case.case_id for case in cases) == REQUIRED_SCENARIOS
    multipliers = {
        case.case_id: ACTIVITY_LOADS[case.case_id].body_weight_multiplier for case in cases
    }
    assert multipliers == {
        "two_leg_stance": 1.07,
        "level_walking": 2.61,
        "stair_ascent": 3.16,
        "stair_descent": 3.46,
        "deep_knee_bend": 2.53,
    }


def test_repository_and_packaged_case_definitions_are_identical():
    assert CASES.read_bytes() == PACKAGED_CASES.read_bytes()


def test_only_one_case_enables_explicitly_qualified_heuristic(suite):
    enabled = [
        result for result in suite.results if result.case.config.allow_heuristic_cell_transfer
    ]
    assert [result.case.case_id for result in enabled] == ["deep_knee_bend"]
    heuristic = enabled[0]
    assert "heuristic" in heuristic.case.cell_transfer_note
    assert heuristic.validation_summary["chondron"] == "uncalibrated"
    assert heuristic.validation_summary["cell"] == "illustrative"
    assert "not imply validation" in heuristic.case.cell_transfer_note

    for result in suite.results[:-1]:
        assert result.nominal.membrane_tension_mn_m is None
        assert "membrane_tension_mn_m" not in result.uncertainty_interval.metrics


def test_suite_is_strict_json_safe_and_documents_interval_meaning(suite):
    document = suite.as_dict()
    encoded = json.dumps(document, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert decoded["common_random_numbers"] is True
    assert all(
        result["uncertainty_interval"]["interpretation"].startswith(
            "Central 90% empirical scenario interval"
        )
        for result in decoded["results"]
    )
    assert all(result["domain_warnings"] for result in decoded["results"])


def test_nominal_force_uses_activity_multiplier_and_pressure_identity(suite):
    for result in suite.results:
        config = result.case.config
        expected_force = (
            config.body_mass_kg
            * 9.80665
            * ACTIVITY_LOADS[result.case.case_id].body_weight_multiplier
            * config.loading_scale
        )
        nominal = result.nominal
        assert nominal.joint_force_n == pytest.approx(expected_force)
        assert nominal.nominal_contact_pressure_mpa == pytest.approx(
            nominal.fluid_pressure_mpa + nominal.nominal_solid_stress_mpa
        )
        assert set(metric_names(nominal)) == set(result.uncertainty_interval.metrics)


def _assert_close(actual: float, expected: float, tolerance: dict[str, float]) -> None:
    assert math.isclose(
        actual,
        expected,
        rel_tol=tolerance["relative"],
        abs_tol=tolerance["absolute"],
    )


def test_generated_results_match_versioned_reference_with_scientific_tolerances(suite, reference):
    assert reference["reference_schema_version"] == BENCHMARK_SCHEMA_VERSION
    policy = reference["tolerance_policy"]
    assert "far below model/input uncertainty" in policy["rationale"]
    tolerances = policy["metrics"]
    expected_results = {result["case_id"]: result for result in reference["suite"]["results"]}

    for actual_result in suite.results:
        expected_result = expected_results[actual_result.case.case_id]
        actual_nominal = actual_result.nominal.as_dict()
        for metric, actual_value in actual_nominal.items():
            expected_value = expected_result["nominal"][metric]
            if actual_value is None:
                assert expected_value is None
            else:
                _assert_close(actual_value, expected_value, tolerances[metric])

        expected_metrics = expected_result["uncertainty_interval"]["metrics"]
        assert set(actual_result.uncertainty_interval.metrics) == set(expected_metrics)
        for metric, actual_interval in actual_result.uncertainty_interval.metrics.items():
            tolerance = tolerances[metric]
            for quantile, actual_value in actual_interval.as_dict().items():
                _assert_close(actual_value, expected_metrics[metric][quantile], tolerance)

        assert dict(actual_result.validation_summary) == expected_result["validation_summary"]
        assert list(actual_result.domain_warnings) == expected_result["domain_warnings"]


def test_generation_script_reproduces_reference(tmp_path):
    generated = tmp_path / "reference.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "generate_reference_results.py"),
            "--output",
            str(generated),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    generated_document = json.loads(generated.read_text(encoding="utf-8"))
    assert generated_document["reference_schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert (
        tuple(result["case_id"] for result in generated_document["suite"]["results"])
        == REQUIRED_SCENARIOS
    )


def test_case_loader_rejects_non_five_case_schema(tmp_path):
    malformed = json.loads(CASES.read_text(encoding="utf-8"))
    malformed["cases"] = malformed["cases"][:-1]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        load_benchmark_cases(path)
