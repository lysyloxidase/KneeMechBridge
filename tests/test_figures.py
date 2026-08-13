import pytest

from scripts.figures.generate_all import FIGURE_STEMS, generate_all


@pytest.mark.parametrize("label", ["unknown", "A"])
def test_figure_generator_rejects_unknown_labels(tmp_path, label):
    with pytest.raises(ValueError, match="Unknown figure labels"):
        generate_all(tmp_path, only=[label])


def test_all_publication_figures_are_generated_in_png_and_svg(tmp_path):
    paths = generate_all(tmp_path)
    expected = {
        f"{stem}.{extension}" for stem in FIGURE_STEMS.values() for extension in ("png", "svg")
    }

    assert {path.name for path in paths} == expected
    assert all(path.parent == tmp_path for path in paths)
    for path in paths:
        content = path.read_bytes()
        assert len(content) > 5_000
        if path.suffix == ".png":
            assert content.startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert b"<svg" in content[:1_000]

    # A selected rerender must be byte-stable in the same environment.
    before = {
        suffix: (tmp_path / f"{FIGURE_STEMS['b']}.{suffix}").read_bytes()
        for suffix in ("png", "svg")
    }
    generate_all(tmp_path, only=["b"])
    after = {
        suffix: (tmp_path / f"{FIGURE_STEMS['b']}.{suffix}").read_bytes()
        for suffix in ("png", "svg")
    }
    assert after == before
