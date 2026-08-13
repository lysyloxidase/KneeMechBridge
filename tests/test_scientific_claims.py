from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_contains_required_reduced_order_nonclaim():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "This repository implements reduced-order computational representations of concepts\n"
        "reviewed in the publication. It does not reproduce every cited experimental study\n"
        "and does not constitute a validated patient-specific clinical model."
    ) in readme
    assert "Research software. Not for clinical diagnosis or treatment decisions." in readme


def test_unverified_manuscript_is_not_a_preferred_published_citation():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "preferred-citation:" not in citation
    assert "date-released:" not in citation
    assert "under review" in citation
    assert "no verified DOI" in citation


def test_package_keywords_do_not_claim_fe_or_digital_twin_capabilities():
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    keywords = project.split("keywords = [", 1)[1].split("]", 1)[0]
    assert '"digital-twin"' not in keywords
    assert '"finite-element"' not in keywords
