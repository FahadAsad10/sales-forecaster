from streamlit.testing.v1 import AppTest


def test_dashboard_renders_without_errors():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception
    assert at.title[0].value.startswith("📈 Sales Forecaster")
    labels = [m.label for m in at.metric]
    assert "Weekly forecast error (WAPE)" in labels
    assert "Order value (at cost)" in labels


def test_promotion_what_if_runs():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert "Extra units" in [m.label for m in at.metric]
