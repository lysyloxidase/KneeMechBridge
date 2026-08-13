"""Run the complete release-facing repository validation pipeline.

The command is intentionally fail-fast and shell-independent.  It validates the
source checkout, exercises every CLI workflow, builds both distribution formats,
and smoke-tests the wheel from an isolated environment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ValidationCommand:
    """One named, argument-safe validation subprocess."""

    name: str
    arguments: tuple[str, ...]


CommandRunner = Callable[[ValidationCommand, Path], int]


def source_validation_commands(python: str = sys.executable) -> tuple[ValidationCommand, ...]:
    """Return source checks in the exact order used by CI and ``make validate``."""
    return (
        ValidationCommand(
            "Ruff format check",
            (python, "-m", "ruff", "format", "--check", "."),
        ),
        ValidationCommand("Ruff lint", (python, "-m", "ruff", "check", ".")),
        ValidationCommand("mypy", (python, "-m", "mypy")),
        ValidationCommand(
            "pytest with coverage",
            (
                python,
                "-m",
                "pytest",
                "--cov=kneemechbridge",
                "--cov-report=term-missing",
                "-q",
            ),
        ),
        ValidationCommand(
            "package import smoke",
            (
                python,
                "-c",
                "import kneemechbridge; print(kneemechbridge.__version__)",
            ),
        ),
        ValidationCommand(
            "CLI simulate smoke",
            (
                python,
                "-m",
                "kneemechbridge.cli",
                "simulate",
                "--activity",
                "level_walking",
                "--mass",
                "75",
                "--json",
            ),
        ),
        ValidationCommand(
            "CLI uncertainty smoke",
            (
                python,
                "-m",
                "kneemechbridge.cli",
                "uncertainty",
                "--samples",
                "8",
                "--seed",
                "7",
            ),
        ),
        ValidationCommand(
            "CLI validation-ladder smoke",
            (python, "-m", "kneemechbridge.cli", "validate", "--json"),
        ),
        ValidationCommand(
            "CLI model-registry smoke",
            (python, "-m", "kneemechbridge.cli", "models", "--json"),
        ),
        ValidationCommand(
            "CLI benchmark smoke",
            (python, "-m", "kneemechbridge.cli", "benchmark"),
        ),
    )


def _display_command(command: ValidationCommand) -> str:
    return " ".join(command.arguments)


def run_command(command: ValidationCommand, cwd: Path) -> int:
    """Run one command without a shell and return its process status."""
    print(f"\n==> {command.name}\n$ {_display_command(command)}", flush=True)
    try:
        completed = subprocess.run(command.arguments, cwd=cwd, check=False)
    except OSError as exc:
        print(f"Unable to start {command.name}: {exc}", file=sys.stderr, flush=True)
        return 127
    return completed.returncode


def _run_sequence(
    commands: Sequence[ValidationCommand],
    *,
    root: Path,
    runner: CommandRunner,
) -> int:
    for command in commands:
        status = runner(command, root)
        if status != 0:
            print(f"FAILED: {command.name} (exit status {status})", file=sys.stderr)
            return status
    return 0


def _validate_archives(distribution_dir: Path) -> tuple[Path, Path]:
    wheels = sorted(distribution_dir.glob("*.whl"))
    source_archives = sorted(distribution_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(source_archives) != 1:
        raise RuntimeError(
            "package build must produce exactly one wheel and one .tar.gz source distribution"
        )
    wheel = wheels[0]
    source_archive = source_archives[0]
    if wheel.stat().st_size == 0 or source_archive.stat().st_size == 0:
        raise RuntimeError("package build produced an empty artifact")

    wheel_requirements = {
        "core package": "kneemechbridge/__init__.py",
        "model registry": "kneemechbridge/model_registry.json",
        "benchmark cases": "kneemechbridge/benchmark_cases.json",
    }
    with zipfile.ZipFile(wheel) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("wheel archive failed its CRC check")
        wheel_members = set(archive.namelist())
        missing_wheel = [
            label for label, member in wheel_requirements.items() if member not in wheel_members
        ]
        if not any(name.endswith(".dist-info/licenses/LICENSE") for name in wheel_members):
            missing_wheel.append("LICENSE")
        if missing_wheel:
            raise RuntimeError(
                "wheel is missing required release content: " + ", ".join(missing_wheel)
            )

    sdist_requirements = {
        "pyproject.toml": "/pyproject.toml",
        "README.md": "/README.md",
        "LICENSE": "/LICENSE",
        "core package": "/src/kneemechbridge/__init__.py",
        "model registry": "/src/kneemechbridge/model_registry.json",
        "benchmark cases": "/src/kneemechbridge/benchmark_cases.json",
    }
    with tarfile.open(source_archive, mode="r:gz") as archive:
        source_members = archive.getnames()
        missing_source = [
            label
            for label, suffix in sdist_requirements.items()
            if not any(member.endswith(suffix) for member in source_members)
        ]
        if missing_source:
            raise RuntimeError(
                "source distribution is missing required release content: "
                + ", ".join(missing_source)
            )
    return wheel, source_archive


def _venv_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _venv_cli(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "kneemechbridge.exe"
    return environment / "bin" / "kneemechbridge"


def _stage_source_tree(source: Path, destination: Path) -> None:
    """Copy release-relevant files so a build cannot dirty the checkout."""
    ignored = shutil.ignore_patterns(
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "*.egg-info",
        "__pycache__",
        "build",
        "dist",
        "outputs",
        ".coverage",
        "*.pyc",
    )
    shutil.copytree(source, destination, ignore=ignored)


def _package_commands(
    *,
    uv: str,
    python: str,
    temporary_root: Path,
    wheel: Path | None = None,
) -> tuple[ValidationCommand, ...]:
    distribution_dir = temporary_root / "dist"
    if wheel is None:
        return (
            ValidationCommand(
                "wheel and source-distribution build",
                (
                    uv,
                    "build",
                    "--sdist",
                    "--wheel",
                    "--out-dir",
                    str(distribution_dir),
                ),
            ),
        )

    environment = temporary_root / "wheel-smoke-environment"
    environment_python = _venv_python(environment)
    environment_cli = _venv_cli(environment)
    benchmark_output = temporary_root / "installed-wheel-benchmark.json"
    return (
        ValidationCommand(
            "isolated wheel environment",
            (uv, "venv", "--python", python, str(environment)),
        ),
        ValidationCommand(
            "install built wheel",
            (
                uv,
                "pip",
                "install",
                "--python",
                str(environment_python),
                "--link-mode",
                "copy",
                str(wheel),
            ),
        ),
        ValidationCommand(
            "installed-wheel import smoke",
            (
                str(environment_python),
                "-I",
                "-c",
                "import kneemechbridge; print(kneemechbridge.__version__)",
            ),
        ),
        ValidationCommand(
            "installed-wheel CLI version smoke",
            (str(environment_cli), "--version"),
        ),
        ValidationCommand(
            "installed-wheel CLI models smoke",
            (str(environment_cli), "models", "--json"),
        ),
        ValidationCommand(
            "installed-wheel CLI validation smoke",
            (str(environment_cli), "validate", "--json"),
        ),
        ValidationCommand(
            "installed-wheel CLI benchmark smoke",
            (str(environment_cli), "benchmark", "--output", str(benchmark_output)),
        ),
    )


def _validate_installed_benchmark(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError("installed-wheel benchmark did not produce valid JSON") from exc
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 5:
        raise RuntimeError("installed-wheel benchmark must contain exactly five results")


def validate_repository(
    *,
    root: Path = ROOT,
    python: str = sys.executable,
    uv: str | None = None,
    runner: CommandRunner = run_command,
) -> int:
    """Run every validation stage and return zero only after artifact smoke tests."""
    resolved_root = root.resolve()
    uv_executable = uv or shutil.which("uv")
    if uv_executable is None:
        print(
            "FAILED: uv is required for deterministic package construction; install uv first.",
            file=sys.stderr,
        )
        return 127

    status = _run_sequence(
        source_validation_commands(python),
        root=resolved_root,
        runner=runner,
    )
    if status != 0:
        return status

    with tempfile.TemporaryDirectory(prefix="kneemechbridge-release-") as temporary:
        temporary_root = Path(temporary)
        staged_source = temporary_root / "source"
        try:
            _stage_source_tree(resolved_root, staged_source)
        except OSError as exc:
            print(f"FAILED: unable to stage source tree: {exc}", file=sys.stderr)
            return 1
        status = _run_sequence(
            _package_commands(
                uv=uv_executable,
                python=python,
                temporary_root=temporary_root,
            ),
            root=staged_source,
            runner=runner,
        )
        if status != 0:
            return status

        try:
            wheel, source_archive = _validate_archives(temporary_root / "dist")
        except (OSError, RuntimeError, tarfile.TarError, zipfile.BadZipFile) as exc:
            print(f"FAILED: package artifact validation: {exc}", file=sys.stderr)
            return 1
        print(f"Validated wheel: {wheel.name}")
        print(f"Validated source distribution: {source_archive.name}")

        status = _run_sequence(
            _package_commands(
                uv=uv_executable,
                python=python,
                temporary_root=temporary_root,
                wheel=wheel,
            ),
            root=resolved_root,
            runner=runner,
        )
        if status != 0:
            return status
        try:
            _validate_installed_benchmark(temporary_root / "installed-wheel-benchmark.json")
        except RuntimeError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1

    print("\nRepository validation completed successfully.")
    return 0


def main() -> int:
    return validate_repository()


if __name__ == "__main__":
    raise SystemExit(main())
