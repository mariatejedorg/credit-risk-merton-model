"""Prueba de humo: gráficos y dashboard se generan en una carpeta temporal con datos sintéticos."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WORKSPACE = Path(__file__).resolve().parents[2]
if not (WORKSPACE / "proyecto-6-opciones-volatilidad-implicita" / "src" / "black_scholes.py").is_file():
    pytest.skip("requiere la carpeta hermana del proyecto 6", allow_module_level=True)

import dashboard  # noqa: E402
import visualize  # noqa: E402


@pytest.fixture
def series():
    index = pd.date_range("2024-01-01", periods=120, freq="B")
    assets = pd.Series(np.linspace(1000.0, 1100.0, 120), index=index)
    return assets, assets - 750.0


def test_the_two_charts_are_written(series, tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    assets, equity = series

    visualize.plot_assets_vs_equity(assets, equity, 800.0, "TEST")
    visualize.plot_default_probability_gauge(0.02, 0.04, 2.1, "TEST")

    assert len(list(tmp_path.glob("*.png"))) == 2


def test_the_dashboard_is_a_single_html_file(series, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)
    assets, equity = series

    path = dashboard.build_dashboard("TEST", assets, equity, 800.0, 0.22, 2.1, 0.02, 0.04)

    assert path == tmp_path / "dashboard.html"
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html>")
