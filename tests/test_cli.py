import json

import pytest

from kneemechbridge.cli import main


def _first_json_document(output: str) -> dict[str, object]:
    payload, _ = json.JSONDecoder().raw_decode(output)
    return payload


def test_cli_accepts_legacy_option_first_arguments_and_emits_strict_json(capsys):
    main(
        [
            "--activity",
            "two_leg_stance",
            "--mass",
            "70",
            "--area",
            "1000",
            "--thickness",
            "2.0",
            "--time",
            "0",
        ]
    )
    output = capsys.readouterr().out
    result = _first_json_document(output)

    assert result["activity"] == "two_leg_stance"
    assert result["contact_force_n"] > 0
    assert "NaN" not in output
    assert "Validation status:" in output
    assert "Warnings:" in output


def test_explicit_simulate_can_enable_illustrative_cell_transfer(capsys):
    main(["simulate", "--heuristic-cell"])
    result = _first_json_document(capsys.readouterr().out)
    assert result["membrane_tension_mn_m"] is not None
    assert 0 <= result["piezo_open_probability"] <= 1


def test_simulate_json_and_explicit_output_include_reproducibility_metadata(tmp_path, capsys):
    destination = tmp_path / "nested" / "simulation.json"
    main(
        [
            "simulate",
            "--activity",
            "stair_ascent",
            "--loading-scale",
            "1.2",
            "--cartilage-modulus",
            "1.4",
            "--permeability",
            "4e-15",
            "--fluid-fraction",
            "0.8",
            "--chondrocyte-modulus",
            "0.7",
            "--pcm-modulus",
            "50",
            "--seed",
            "17",
            "--json",
            "--output",
            str(destination),
        ]
    )
    stdout_record = json.loads(capsys.readouterr().out)
    saved_record = json.loads(destination.read_text(encoding="utf-8"))

    assert saved_record == stdout_record
    assert saved_record["outputs"]["activity"] == "stair_ascent"
    assert len(saved_record["validation"]) == 6
    assert saved_record["domain_warnings"]
    metadata = saved_record["reproducibility"]
    assert metadata["random_seed"] == 17
    assert metadata["input_parameters"]["loading_scale"] == 1.2
    assert metadata["input_parameters"]["parameters"]["cartilage_modulus_mpa"] == 1.4
    assert metadata["kneemechbridge_version"]
    assert metadata["python_version"]
    assert "numpy" in metadata["dependency_versions"]


def test_simulate_seed_prints_metadata_without_writing_files(capsys):
    main(["simulate", "--seed", "0"])
    output = capsys.readouterr().out
    assert "Reproducibility metadata:" in output
    assert '"random_seed": 0' in output


def test_empty_argument_list_retains_default_simulation(capsys):
    main([])
    result = _first_json_document(capsys.readouterr().out)
    assert result["activity"] == "level_walking"


def test_uncertainty_emits_a_deterministic_concise_json_summary(capsys):
    arguments = [
        "uncertainty",
        "--activity",
        "stair_descent",
        "--samples",
        "12",
        "--seed",
        "91",
    ]
    main(arguments)
    first = json.loads(capsys.readouterr().out)
    main(arguments)
    second = json.loads(capsys.readouterr().out)

    assert first == second
    assert first["command"] == "uncertainty"
    assert first["sample_count"] == 12
    assert first["seed"] == 91
    assert first["calibrated"] is False
    assert first["independent_inputs"] is True
    assert "not a calibrated clinical" in first["interval_interpretation"]
    assert set(first["metrics"]["contact_force_n"]) == {"q05", "median", "q95"}
    assert first["metrics"]["contact_force_n"]["q05"] <= first["metrics"]["contact_force_n"]["q95"]
    assert "NaN" not in json.dumps(first, allow_nan=False)


def test_uncertainty_includes_cell_metrics_only_when_explicitly_enabled(tmp_path, capsys):
    destination = tmp_path / "uncertainty.json"
    main(
        [
            "uncertainty",
            "--samples",
            "5",
            "--seed",
            "2",
            "--heuristic-cell",
            "--output",
            str(destination),
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert destination.exists()
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    assert "membrane_tension_mn_m" in payload["metrics"]
    assert "piezo_open_probability" in payload["metrics"]
    assert any(
        item["code"] == "heuristic_cell_transfer_enabled" for item in payload["domain_warnings"]
    )


def test_validate_json_exposes_exactly_six_scale_local_stages(tmp_path, capsys):
    destination = tmp_path / "validation.json"
    main(["validate", "--heuristic-cell", "--json", "--output", str(destination)])
    payload = json.loads(capsys.readouterr().out)

    assert payload["stage_count"] == 6
    assert [stage["stage"] for stage in payload["stages"]] == [
        "whole_joint",
        "tissue",
        "chondron",
        "cell",
        "turnover",
        "clinical_progression",
    ]
    assert payload["stages"][2]["status"] == "uncalibrated"
    assert payload["stages"][3]["status"] == "illustrative"
    assert json.loads(destination.read_text(encoding="utf-8")) == payload


def test_validate_human_output_names_each_stage(capsys):
    main(["validate"])
    output = capsys.readouterr().out
    assert "Validation ladder (6 scale-local stages)" in output
    assert "whole_joint: anchored" in output
    assert "clinical_progression: not_evaluated" in output


def test_models_support_human_and_json_views(tmp_path, capsys):
    destination = tmp_path / "models.json"
    main(["models", "--json", "--output", str(destination)])
    payload = json.loads(capsys.readouterr().out)

    assert payload["schema_version"] == "1.0.0"
    assert len(payload["models"]) >= 20
    grood = next(
        item for item in payload["models"] if item["model_id"] == "grood_suntay_floating_axis"
    )
    assert grood["name"] == "Grood-Suntay floating axis"
    assert grood["implementation_maturity"] == "direct_equation"
    assert json.loads(destination.read_text(encoding="utf-8")) == payload

    main(["models"])
    human_output = capsys.readouterr().out
    assert "Registered models" in human_output
    assert "MODEL ID" in human_output
    assert "grood_suntay_floating_axis" in human_output


def test_benchmark_runs_all_five_cases_and_supports_json_output(tmp_path, capsys):
    destination = tmp_path / "benchmark.json"
    main(["benchmark", "--json", "--output", str(destination)])
    payload = json.loads(capsys.readouterr().out)

    assert [result["case_id"] for result in payload["results"]] == [
        "two_leg_stance",
        "level_walking",
        "stair_ascent",
        "stair_descent",
        "deep_knee_bend",
    ]
    assert "not universal native-knee norms" in payload["scientific_context"]
    assert json.loads(destination.read_text(encoding="utf-8")) == payload


def test_benchmark_human_summary_is_scientifically_qualified(capsys):
    main(["benchmark"])
    output = capsys.readouterr().out
    assert "Benchmark suite (5 cohort-level instrumented-TKR scenarios)" in output
    assert "not universal native-knee norms or clinical targets" in output
    assert "two_leg_stance" in output
    assert "deep_knee_bend" in output
    assert "validation(tissue)=model_dependent" in output


def test_root_help_lists_all_subcommands(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    for command in ("simulate", "uncertainty", "validate", "models", "benchmark"):
        assert command in output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--mass", "nan"], "must be finite"),
        (["--mass", "inf"], "must be finite"),
        (["--mass", "0"], "must be positive"),
        (["--area", "-1"], "must be positive"),
        (["--thickness", "0"], "must be positive"),
        (["--time", "-0.1"], "must be non-negative"),
        (["--time", "not-a-number"], "must be a number"),
        (["--loading-scale", "-1"], "must be non-negative"),
        (["--fluid-fraction", "1.1"], "must lie in [0, 1]"),
        (["uncertainty", "--samples", "0"], "must be a positive integer"),
        (["uncertainty", "--samples", "2.5"], "must be an integer"),
        (["uncertainty", "--seed", "-1"], "must be a non-negative integer"),
        (["simulate", "--seed", "x"], "must be an integer"),
    ],
)
def test_cli_rejects_invalid_numeric_domains(arguments, message, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(arguments)
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


def test_runtime_errors_are_reported_as_friendly_parser_errors(monkeypatch, capsys):
    def fail(_path):
        raise ValueError("benchmark definition is scientifically inconsistent")

    monkeypatch.setattr("kneemechbridge.cli.run_benchmark_suite", fail)
    with pytest.raises(SystemExit) as exc_info:
        main(["benchmark"])
    assert exc_info.value.code == 2
    assert "benchmark definition is scientifically inconsistent" in capsys.readouterr().err
