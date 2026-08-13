from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_streamlit_dashboard_default_render():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 6
    assert any(
        "Research software. Not for clinical diagnosis or treatment decisions." in item.value
        for item in app.error
    )
    assert any("Biological turnover transition" in item.value for item in app.subheader)
    assert any("Model provenance and validation" in item.value for item in app.subheader)
    assert len(app.expander) >= 12


def test_streamlit_dashboard_runs_cell_uncertainty_and_surrogate_workflows():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.checkbox[0].check()
    next(button for button in app.button if button.label == "Run multiscale model").click()
    app.run()
    assert not app.exception
    assert any(metric.label == "Membrane tension (illustrative)" for metric in app.metric)

    next(slider for slider in app.slider if slider.label == "Monte Carlo samples").set_value(200)
    next(button for button in app.button if button.label == "Run uncertainty analysis").click()
    app.run(timeout=30)
    assert not app.exception
    assert len(app.dataframe) >= 4

    next(button for button in app.button if button.label == "Train reproducible surrogate").click()
    app.run(timeout=30)
    assert not app.exception
    assert any(metric.label == "Held-out RMSE" for metric in app.metric)
