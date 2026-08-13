import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.validate_repository import (
    ValidationCommand,
    _validate_archives,
    source_validation_commands,
    validate_repository,
)


def _write_valid_artifacts(distribution_dir: Path) -> None:
    distribution_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(distribution_dir / "kneemechbridge-0.1.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("kneemechbridge/__init__.py", "")
        wheel.writestr("kneemechbridge/model_registry.json", "{}")
        wheel.writestr("kneemechbridge/benchmark_cases.json", "{}")
        wheel.writestr("kneemechbridge-0.1.0.dist-info/licenses/LICENSE", "MIT")
    with tarfile.open(distribution_dir / "kneemechbridge-0.1.0.tar.gz", "w:gz") as source:
        members = {
            "kneemechbridge-0.1.0/pyproject.toml": b"[build-system]\n",
            "kneemechbridge-0.1.0/README.md": b"# KneeMechBridge\n",
            "kneemechbridge-0.1.0/LICENSE": b"MIT\n",
            "kneemechbridge-0.1.0/src/kneemechbridge/__init__.py": b"",
            "kneemechbridge-0.1.0/src/kneemechbridge/model_registry.json": b"{}",
            "kneemechbridge-0.1.0/src/kneemechbridge/benchmark_cases.json": b"{}",
        }
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            source.addfile(info, io.BytesIO(content))


def test_master_command_contains_every_required_source_gate():
    commands = source_validation_commands("python")
    names = [command.name for command in commands]
    assert names[:4] == [
        "Ruff format check",
        "Ruff lint",
        "mypy",
        "pytest with coverage",
    ]
    flattened = [argument for command in commands for argument in command.arguments]
    assert "--cov=kneemechbridge" in flattened
    for cli_command in ("simulate", "uncertainty", "validate", "models", "benchmark"):
        assert cli_command in flattened


def test_master_validation_builds_both_artifacts_and_smokes_installed_wheel(tmp_path):
    observed: list[ValidationCommand] = []

    def runner(command: ValidationCommand, _root: Path) -> int:
        observed.append(command)
        if command.name == "wheel and source-distribution build":
            output = Path(command.arguments[command.arguments.index("--out-dir") + 1])
            _write_valid_artifacts(output)
        if command.name == "installed-wheel CLI benchmark smoke":
            output = Path(command.arguments[command.arguments.index("--output") + 1])
            output.write_text(
                json.dumps({"results": [{"case_id": str(index)} for index in range(5)]}),
                encoding="utf-8",
            )
        return 0

    assert validate_repository(root=tmp_path, python="python", uv="uv", runner=runner) == 0
    names = [command.name for command in observed]
    assert "wheel and source-distribution build" in names
    assert "install built wheel" in names
    assert "installed-wheel import smoke" in names
    assert "installed-wheel CLI version smoke" in names
    assert "installed-wheel CLI models smoke" in names
    assert "installed-wheel CLI benchmark smoke" in names


def test_archive_validation_rejects_missing_packaged_scientific_data(tmp_path):
    distribution = tmp_path / "dist"
    _write_valid_artifacts(distribution)
    wheel = distribution / "kneemechbridge-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("kneemechbridge/__init__.py", "")
        archive.writestr("kneemechbridge-0.1.0.dist-info/licenses/LICENSE", "MIT")

    with pytest.raises(RuntimeError, match="model registry, benchmark cases"):
        _validate_archives(distribution)


def test_archive_validation_rejects_sdist_without_packaged_scientific_data(tmp_path):
    distribution = tmp_path / "dist"
    _write_valid_artifacts(distribution)
    source_path = distribution / "kneemechbridge-0.1.0.tar.gz"
    with tarfile.open(source_path, "w:gz") as source:
        for name in (
            "kneemechbridge-0.1.0/pyproject.toml",
            "kneemechbridge-0.1.0/README.md",
            "kneemechbridge-0.1.0/LICENSE",
            "kneemechbridge-0.1.0/src/kneemechbridge/__init__.py",
        ):
            content = b"placeholder\n"
            info = tarfile.TarInfo(name)
            info.size = len(content)
            source.addfile(info, io.BytesIO(content))

    with pytest.raises(RuntimeError, match="model registry, benchmark cases"):
        _validate_archives(distribution)


def test_master_validation_is_fail_fast_and_propagates_nonzero_status(tmp_path):
    observed: list[str] = []

    def runner(command: ValidationCommand, _root: Path) -> int:
        observed.append(command.name)
        return 9 if command.name == "mypy" else 0

    assert validate_repository(root=tmp_path, python="python", uv="uv", runner=runner) == 9
    assert observed == ["Ruff format check", "Ruff lint", "mypy"]


def test_master_validation_requires_uv(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.validate_repository.shutil.which", lambda _name: None)
    assert validate_repository(root=tmp_path, python="python", uv=None, runner=lambda *_: 0) == 127
