import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

import kneemechbridge
from kneemechbridge.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_version_has_one_authoritative_release_value(capsys):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project_version = project["project"]["version"]
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff_version = re.search(r"^version:\s*([^\s]+)\s*$", cff, re.MULTILINE)

    assert cff_version is not None
    assert project_version == cff_version.group(1)
    assert project_version == version("kneemechbridge")
    assert project_version == kneemechbridge.__version__

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"kneemechbridge {project_version}"


def test_release_metadata_is_software_focused_and_has_verified_publication():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert "type: software" in cff
    assert "preferred-citation:" in cff
    assert 'doi: "10.3390/ijms27167462"' in cff
    assert 'date-published: "2026-08-20"' in cff
    assert 'repository-code: "https://github.com/lysyloxidase/KneeMechBridge"' in cff
    assert re.search(r"^doi:", cff, re.MULTILINE) is None
    assert "date-released:" not in cff
    assert "under review" not in cff
    assert "no verified DOI" not in cff


def test_release_metadata_separates_runtime_extras_from_development_tools():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert set(project["project"]["optional-dependencies"]) == {"app"}
    assert "dev" in project["dependency-groups"]
    assert "mypy>=1.15,<2" in project["dependency-groups"]["dev"]
    assert project["tool"]["coverage"]["report"]["fail_under"] >= 85
