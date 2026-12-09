"""Tests de `merton.py`: inversión equity -> activos, procedimiento iterativo KMV,
distancia al impago y probabilidades de impago.

El módulo reutiliza Black-Scholes del proyecto 6 y la estimación del proyecto 3 cargándolos
por ruta. Si esas carpetas hermanas no existen (CI de este repositorio por separado), se omiten.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

WORKSPACE = Path(__file__).resolve().parents[2]
SIBLINGS = [
    WORKSPACE / "proyecto-6-opciones-volatilidad-implicita" / "src" / "black_scholes.py",
    WORKSPACE / "proyecto-3-monte-carlo" / "src" / "estimation.py",
]
if not all(path.is_file() for path in SIBLINGS):
    pytest.skip("requiere las carpetas hermanas de los proyectos 3 y 6", allow_module_level=True)

from merton import (  # noqa: E402
    TRADING_DAYS_PER_YEAR,
    asset_drift,
    bs_price,
    distance_to_default,
    estimate_assets,
    log_returns,
    probability_of_default,
    probability_of_default_risk_neutral,
    solve_asset_value,
)

D, T, R = 800.0, 1.0, 0.045


def _asset_path(sigma: float = 0.25, mu: float = 0.06, n_days: int = 252, seed: int = 42) -> pd.Series:
    """Valor de activos sintético: un GBM de parámetros conocidos que arranca en 1000."""
    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS_PER_YEAR
    steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_days)
    return pd.Series(1000.0 * np.exp(np.cumsum(steps)), index=pd.date_range("2024-01-01", periods=n_days, freq="B"))


def _equity_from_assets(assets: pd.Series, sigma: float) -> pd.Series:
    return pd.Series([bs_price(v, D, T, R, sigma, "call") for v in assets], index=assets.index)


def _realized_vol(series: pd.Series) -> float:
    return float(log_returns(series).std() * np.sqrt(TRADING_DAYS_PER_YEAR))


# ------------------------------------------------- inversión de un solo día
@pytest.mark.parametrize("assets", [820.0, 1000.0, 1500.0, 4000.0])
@pytest.mark.parametrize("sigma", [0.10, 0.25, 0.60])
def test_asset_value_is_recovered_from_the_equity_it_implies(assets, sigma):
    equity = bs_price(assets, D, T, R, sigma, "call")

    recovered = solve_asset_value(equity, D, T, R, sigma, V_guess=equity + D)

    assert recovered == pytest.approx(assets, rel=1e-6)


def test_assets_are_worth_more_than_equity_and_at_most_equity_plus_riskless_debt():
    # Balance: V = E + valor de la deuda, y la deuda con riesgo vale como mucho D e^(-rT).
    for equity in (50.0, 300.0, 2000.0):
        assets = solve_asset_value(equity, D, T, R, 0.30, V_guess=equity + D)

        assert equity < assets <= equity + D * np.exp(-R * T) + 1e-6


# ------------------------------------------------- procedimiento iterativo
def test_the_iteration_reproduces_the_modules_own_round_trip_check():
    # Mismo experimento que el bloque __main__ de merton.py, ahora con tolerancias explícitas.
    assets = _asset_path()
    recovered_assets, recovered_sigma = estimate_assets(_equity_from_assets(assets, 0.25), D, T, R)

    # El objetivo es la volatilidad REALIZADA de esta trayectoria, no el parámetro del GBM.
    assert recovered_sigma == pytest.approx(_realized_vol(assets), rel=0.05)
    assert recovered_assets.to_numpy() == pytest.approx(assets.to_numpy(), rel=0.02)
    assert recovered_assets.index.equals(assets.index)


def test_the_result_is_a_fixed_point_volatility_and_assets_agree_with_each_other():
    equity = _equity_from_assets(_asset_path(), 0.25)
    assets, sigma = estimate_assets(equity, D, T, R)

    # (1) sigma_V es exactamente la volatilidad de la serie V_t devuelta.
    assert sigma == pytest.approx(_realized_vol(assets))
    # (2) esa serie V_t, valorada con esa sigma_V, reproduce el equity observado.
    implied_equity = np.array([bs_price(v, D, T, R, sigma, "call") for v in assets])
    assert implied_equity == pytest.approx(equity.to_numpy(), rel=1e-3)


def test_asset_volatility_is_lower_than_equity_volatility_because_of_leverage():
    equity = _equity_from_assets(_asset_path(), 0.25)
    _, sigma_assets = estimate_assets(equity, D, T, R)

    assert sigma_assets < _realized_vol(equity)


def test_with_almost_no_debt_assets_are_the_equity():
    equity = _equity_from_assets(_asset_path(), 0.25)
    assets, sigma = estimate_assets(equity, 1e-6, T, R)

    assert assets.to_numpy() == pytest.approx(equity.to_numpy(), rel=1e-6)
    assert sigma == pytest.approx(_realized_vol(equity), rel=1e-6)


# --------------------------------------------------- distancia al impago
def test_distance_to_default_matches_the_hand_computed_case():
    # V = D y deriva = sigma^2/2: el numerador se anula, DD = 0 y la PD es del 50%.
    dd = distance_to_default(V=100.0, D=100.0, T=1.0, mu_V=0.5 * 0.2**2, sigma_V=0.2)

    assert dd == pytest.approx(0.0)
    assert probability_of_default(dd) == pytest.approx(0.5)


def test_distance_to_default_is_the_number_of_sigmas_to_the_default_point():
    # ln(V/D) = 0.4, sin deriva neta, sigma = 0.2 y T = 1: dos desviaciones típicas.
    dd = distance_to_default(V=np.exp(0.4), D=1.0, T=1.0, mu_V=0.5 * 0.2**2, sigma_V=0.2)

    assert dd == pytest.approx(2.0)
    assert probability_of_default(dd) == pytest.approx(norm.cdf(-2.0))


def test_more_debt_or_more_volatility_means_less_distance_to_default():
    base = distance_to_default(1000.0, 600.0, 1.0, 0.05, 0.25)

    assert distance_to_default(1000.0, 800.0, 1.0, 0.05, 0.25) < base
    assert distance_to_default(1000.0, 600.0, 1.0, 0.05, 0.40) < base
    assert distance_to_default(1000.0, 600.0, 1.0, 0.10, 0.25) > base


def test_probability_of_default_is_a_probability_and_falls_with_distance():
    pds = [probability_of_default(dd) for dd in (-3.0, -1.0, 0.0, 1.0, 3.0)]

    assert all(0 < p < 1 for p in pds)
    assert all(a > b for a, b in zip(pds, pds[1:]))


# ----------------------------------------- real-world frente a neutral al riesgo
def test_risk_neutral_pd_is_the_real_world_formula_with_the_drift_replaced_by_r():
    V, sigma = 1000.0, 0.25
    real_world_with_r = probability_of_default(distance_to_default(V, D, T, R, sigma))

    assert probability_of_default_risk_neutral(V, D, T, R, sigma) == pytest.approx(real_world_with_r)


def test_risk_neutral_pd_is_higher_only_when_assets_drift_faster_than_the_risk_free_rate():
    V, sigma = 1000.0, 0.25
    risk_neutral = probability_of_default_risk_neutral(V, D, T, R, sigma)

    assert risk_neutral > probability_of_default(distance_to_default(V, D, T, R + 0.05, sigma))
    assert risk_neutral < probability_of_default(distance_to_default(V, D, T, R - 0.05, sigma))


def test_risk_neutral_pd_matches_a_simulation_of_assets_ending_below_the_debt():
    V, sigma = 1000.0, 0.25
    z = np.random.default_rng(3).standard_normal(400_000)
    terminal = V * np.exp((R - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)

    assert probability_of_default_risk_neutral(V, D, T, R, sigma) == pytest.approx((terminal < D).mean(), abs=0.003)


def test_the_drift_used_by_main_gives_an_unbiased_distance_to_default():
    """H4: asset_drift devuelve mu_V (no mu_V - sigma^2/2), así que distance_to_default solo
    aplica la corrección de Itô una vez."""
    sigma, mu = 0.25, 0.06
    assets = _asset_path(sigma=sigma, mu=mu, n_days=200_000, seed=11)  # historia larga: poco ruido

    estimated = distance_to_default(1000.0, D, T, asset_drift(assets), sigma)
    true_value = distance_to_default(1000.0, D, T, mu, sigma)

    # El ruido de estimar la deriva con 200.000 días desplaza DD ~0.04; el sesgo es 0.125.
    assert estimated == pytest.approx(true_value, abs=0.08)


def test_asset_drift_is_the_mean_log_return_plus_half_the_variance():
    assets = _asset_path(sigma=0.25, mu=0.06, n_days=2_000, seed=4)
    returns = log_returns(assets)
    mean_log = returns.mean() * TRADING_DAYS_PER_YEAR
    variance = returns.var() * TRADING_DAYS_PER_YEAR

    assert asset_drift(assets) == pytest.approx(mean_log + 0.5 * variance)


def test_asset_drift_recovers_the_true_drift_of_a_long_history():
    assets = _asset_path(sigma=0.25, mu=0.06, n_days=400_000, seed=12)

    # Error típico de la media con 400.000 días: 0.25 / raíz(1587 años) = 0.006.
    assert asset_drift(assets) == pytest.approx(0.06, abs=0.02)
