"""Generate golden parity fixtures from the Python ressmith oracle.

Run inside the Python ressmith environment (it imports both `ressmith`
and `decline_curve`):

    cd ~/ressmith && uv run python ~/ressmith-rs/parity/generate_fixtures.py

Each output file holds one fixture family:

    {"family": str, "cases": [
        {"name": str, "inputs": {...}, "expected": {...},
         "rtol": float, "atol": float, "comparison": "allclose" | "sse_dominance"}
    ]}

Floats serialize via repr (shortest round-trip), so the Rust side parses
the exact f64 the oracle produced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ressmith.primitives import advanced_decline as adv
from ressmith.primitives import decline as dc

DEFAULT_OUT = Path(__file__).parent / "fixtures"


def _tolist(x: np.ndarray) -> list:
    """Floats, with non-finite values encoded as strings (JSON-safe).

    Overflow to inf is real oracle behavior (e.g. Duong at the m clamp) and
    stays part of the parity contract; the Rust harness decodes the strings.
    """
    out = []
    for v in np.asarray(x, dtype=float):
        v = float(v)
        if np.isfinite(v):
            out.append(v)
        elif np.isnan(v):
            out.append("nan")
        else:
            out.append("inf" if v > 0 else "-inf")
    return out


def synthetic_series(seed: int, n: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Noisy hyperbolic decline on an uneven calendar-day grid.

    The uneven monthly grid is deliberate: it is the input class that
    triggers L-BFGS-B ABNORMAL termination (the recovery contract's
    reason to exist).
    """
    rng = np.random.default_rng(seed)
    start = np.datetime64("2020-01-31")
    dates = np.arange(start, start + np.timedelta64(31 * n, "D"), np.timedelta64(1, "D"))
    month_ends = [d for d in dates if (d + np.timedelta64(1, "D")).astype("datetime64[M]") != d.astype("datetime64[M]")]
    t = np.array([(d - month_ends[0]) / np.timedelta64(1, "D") for d in month_ends[:n]], dtype=float)
    qi = float(rng.uniform(200.0, 2000.0))
    di = float(rng.uniform(0.002, 0.02))
    b = float(rng.uniform(0.2, 0.95))
    q = dc.arps_hyperbolic(t, qi, di, b)
    q = q * (1.0 + rng.normal(0.0, 0.03, size=len(t)))
    q = np.maximum(q, 0.1)
    return t, q


def family_arps_rates() -> dict:
    t = np.linspace(0.0, 3650.0, 200)
    cases = []
    qi, di = 1000.0, 0.005
    for b in [0.3, 0.5, 0.7, 0.9, 1.0]:
        cases.append({
            "name": f"hyperbolic_rate_b_{b}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b, "t": _tolist(t)},
            "expected": {"q": _tolist(dc.arps_hyperbolic(t, qi, di, b))},
            "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
        })
    cases.append({
        "name": "exponential_rate",
        "inputs": {"model": "arps_exponential", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"q": _tolist(dc.arps_exponential(t, qi, di))},
        "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
    })
    cases.append({
        "name": "harmonic_rate",
        "inputs": {"model": "arps_harmonic", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"q": _tolist(dc.arps_harmonic(t, qi, di))},
        "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
    })
    # b-routing edges: near 0 routes to exponential, near 1 to harmonic.
    for b_edge, label in [(1e-7, "b_near_zero"), (1.0 - 1e-7, "b_near_one")]:
        cases.append({
            "name": f"hyperbolic_routing_{label}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b_edge, "t": _tolist(t)},
            "expected": {"q": _tolist(dc.arps_hyperbolic(t, qi, di, b_edge))},
            "rtol": 0.0, "atol": 1e-12, "comparison": "allclose",
        })
    return {"family": "arps_rates", "cases": cases}


def family_arps_cums() -> dict:
    t = np.linspace(0.0, 3650.0, 120)
    qi, di = 800.0, 0.004
    cases = []
    for b in [0.3, 0.5, 0.9]:
        cases.append({
            "name": f"hyperbolic_cum_b_{b}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b, "t": _tolist(t)},
            "expected": {"cum": _tolist(dc.cumulative_hyperbolic(t, qi, di, b))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    cases.append({
        "name": "exponential_cum",
        "inputs": {"model": "arps_exponential", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"cum": _tolist(dc.cumulative_exponential(t, qi, di))},
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    cases.append({
        "name": "harmonic_cum",
        "inputs": {"model": "arps_harmonic", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"cum": _tolist(dc.cumulative_harmonic(t, qi, di))},
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    return {"family": "arps_cums", "cases": cases}


def family_advanced_rates() -> dict:
    t = np.linspace(0.0, 1800.0, 100)
    cases = []
    for qi, di, n in [(500.0, 0.01, 0.5), (500.0, 0.01, 1e-7), (1200.0, 2.0, 1.9)]:
        cases.append({
            "name": f"power_law_qi{qi}_di{di}_n{n}",
            "inputs": {"model": "power_law", "qi": qi, "di": di, "n": n, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.power_law_rate(t, qi, di, n))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    # Duong: include t=0 (dt floor) and m clamp boundaries.
    for qi, a, m in [(800.0, 0.5, 0.5), (800.0, 0.5, 0.0005), (800.0, 0.5, 1.5)]:
        cases.append({
            "name": f"duong_qi{qi}_a{a}_m{m}",
            "inputs": {"model": "duong", "qi": qi, "a": a, "m": m, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.duong_rate(t, qi, a, m))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    for qi, tau, beta in [(600.0, 300.0, 0.5), (600.0, 1.0, 1.0), (600.0, 1000.0, 0.1)]:
        cases.append({
            "name": f"sedm_qi{qi}_tau{tau}_beta{beta}",
            "inputs": {"model": "stretched_exponential", "qi": qi, "tau": tau, "beta": beta, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.stretched_exponential_rate(t, qi, tau, beta))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    return {"family": "advanced_rates", "cases": cases}


def family_variant_rates() -> dict:
    from ressmith.primitives.switch import hyperbolic_to_exponential_rate
    from ressmith.primitives.variants import fixed_terminal_decline_rate

    t = np.linspace(0.0, 1200.0, 80)
    cases = []
    for b in [0.0, 0.5]:
        q = hyperbolic_to_exponential_rate(t, 900.0, 0.008, b, 400.0, 0.002)
        cases.append({
            "name": f"switch_b_{b}",
            "inputs": {"model": "hyperbolic_to_exponential", "qi": 900.0, "di": 0.008,
                        "b": b, "t_switch": 400.0, "di_exp": 0.002, "t": _tolist(t)},
            "expected": {"q": _tolist(q)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    for b, t_switch in [(0.5, 300.0), (0.0, 0.0)]:
        q = fixed_terminal_decline_rate(t, 900.0, 0.008, b, t_switch, 0.004)
        cases.append({
            "name": f"fixed_terminal_b_{b}_switch_{t_switch}",
            "inputs": {"model": "fixed_terminal_decline", "qi": 900.0, "di": 0.008,
                        "b": b, "t_switch": t_switch, "di_terminal": 0.004, "t": _tolist(t)},
            "expected": {"q": _tolist(q)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    return {"family": "variant_rates", "cases": cases}


def family_fits() -> dict:
    """Fit parity via SSE dominance: Rust must match the Python SSE within
    (1 + 1e-6), and bit-match parameters when Python used the grid."""
    cases = []
    for seed in range(8):
        t, q = synthetic_series(seed)
        for model, fitter, param_names in [
            ("arps_exponential", dc.fit_arps_exponential, ["qi", "di"]),
            ("arps_hyperbolic", dc.fit_arps_hyperbolic, ["qi", "di", "b"]),
            ("arps_harmonic", dc.fit_arps_harmonic, ["qi", "di"]),
            ("power_law", adv.fit_power_law, ["qi", "di", "n"]),
            ("duong", adv.fit_duong, ["qi", "a", "m"]),
            ("stretched_exponential", adv.fit_stretched_exponential, ["qi", "tau", "beta"]),
        ]:
            params = fitter(t, q)
            if model == "arps_exponential":
                pred = dc.arps_exponential(t, params["qi"], params["di"])
            elif model == "arps_hyperbolic":
                pred = dc.arps_hyperbolic(t, params["qi"], params["di"], params["b"])
            elif model == "arps_harmonic":
                pred = dc.arps_harmonic(t, params["qi"], params["di"])
            elif model == "power_law":
                pred = adv.power_law_rate(t, params["qi"], params["di"], params["n"])
            elif model == "duong":
                pred = adv.duong_rate(t, params["qi"], params["a"], params["m"])
            else:
                pred = adv.stretched_exponential_rate(t, params["qi"], params["tau"], params["beta"])
            sse = float(np.sum((q - pred) ** 2))
            cases.append({
                "name": f"fit_{model}_seed{seed}",
                "inputs": {"model": model, "t": _tolist(t), "q": _tolist(q)},
                "expected": {"params": {k: float(params[k]) for k in param_names}, "sse": sse},
                "rtol": 1e-6, "atol": 0.0, "comparison": "sse_dominance",
            })
    # Grid-only fits (use_scipy=False): parameters must match bit-for-bit.
    for seed in [0, 3]:
        t, q = synthetic_series(seed)
        for model, fitter, param_names in [
            ("arps_exponential", dc.fit_arps_exponential, ["qi", "di"]),
            ("arps_hyperbolic", dc.fit_arps_hyperbolic, ["qi", "di", "b"]),
            ("arps_harmonic", dc.fit_arps_harmonic, ["qi", "di"]),
        ]:
            params = fitter(t, q, use_scipy=False)
            cases.append({
                "name": f"gridfit_{model}_seed{seed}",
                "inputs": {"model": model, "t": _tolist(t), "q": _tolist(q), "grid_only": True},
                "expected": {"params": {k: float(params[k]) for k in param_names}},
                "rtol": 0.0, "atol": 0.0, "comparison": "allclose",
            })
    return {"family": "fits", "cases": cases}


def family_eur() -> dict:
    from ressmith.primitives import reserves as rv

    cases = []
    grid = [
        (1000.0, 0.005, 360.0, 10.0),
        (1000.0, 0.005, 360.0, 0.0),
        (500.0, 0.05, 120.0, 50.0),
        (8.0, 0.01, 360.0, 10.0),   # econ_limit >= qi -> 0
        (1e6, 1e-6, 1e6, 10.0),
    ]
    for qi, di, t_max, econ in grid:
        cases.append({
            "name": f"eur_exp_qi{qi}_di{di}_tmax{t_max}_econ{econ}",
            "inputs": {"kind": "exponential", "qi": qi, "di": di, "t_max": t_max, "econ_limit": econ},
            "expected": {"eur": float(rv.calculate_eur_exponential(qi, di, t_max, econ))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
        cases.append({
            "name": f"eur_harm_qi{qi}_di{di}_tmax{t_max}_econ{econ}",
            "inputs": {"kind": "harmonic", "qi": qi, "di": di, "t_max": t_max, "econ_limit": econ},
            "expected": {"eur": float(rv.calculate_eur_harmonic(qi, di, t_max, econ))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
        for b in [0.3, 0.7, 0.9999995]:
            cases.append({
                "name": f"eur_hyp_qi{qi}_di{di}_b{b}_tmax{t_max}_econ{econ}",
                "inputs": {"kind": "hyperbolic", "qi": qi, "di": di, "b": b, "t_max": t_max, "econ_limit": econ},
                "expected": {"eur": float(rv.calculate_eur_hyperbolic(qi, di, b, t_max, econ))},
                "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
            })
    return {"family": "eur", "cases": cases}


def _cashflow_cases() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    cases = []
    for n, name in [(24, "short"), (120, "mid"), (360, "long")]:
        rates = 500.0 * np.exp(-0.01 * np.arange(n)) * (1 + rng.normal(0, 0.02, n))
        cf = rates * 70.0 - 5000.0
        cf[0] -= 2_000_000.0
        cases.append((name, cf))
    cases.append(("all_negative", -np.abs(rng.normal(1000, 100, 36))))
    return cases


def family_npv() -> dict:
    """NPV parity against the canonical decline_curve kernel at 1e-12."""
    from decline_curve.economics import npv_from_cashflow

    cases = []
    for name, cf in _cashflow_cases():
        for rate in [0.0, 0.05, 0.10, 0.25]:
            cases.append({
                "name": f"npv_{name}_r{rate}",
                "inputs": {"net_cashflow": _tolist(cf), "annual_rate": rate, "periods_per_year": 12},
                "expected": {"npv": float(npv_from_cashflow(cf, rate))},
                "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
            })
    return {"family": "npv", "cases": cases}


def family_irr() -> dict:
    """IRR against ressmith's brentq+grid implementation. Roots agree to
    1e-6 (different root-finder trajectories); None must match None."""
    from ressmith.primitives.economics import irr as py_irr

    cases = []
    for name, cf in _cashflow_cases():
        value = py_irr(cf)
        cases.append({
            "name": f"irr_{name}",
            "inputs": {"net_cashflow": _tolist(cf), "periods_per_year": 12},
            "expected": {"irr": None if value is None else float(value)},
            "rtol": 1e-6, "atol": 1e-9, "comparison": "allclose",
        })
    return {"family": "irr", "cases": cases}


def _scalar(v: float):
    v = float(v)
    if np.isfinite(v):
        return v
    if np.isnan(v):
        return "nan"
    return "inf" if v > 0 else "-inf"


def family_diagnostics() -> dict:
    from ressmith.primitives.diagnostics import compute_diagnostics

    rng = np.random.default_rng(7)
    cases = []
    for n, label in [(6, "tiny"), (48, "normal")]:
        q_obs = 800.0 * np.exp(-0.02 * np.arange(n)) * (1 + rng.normal(0, 0.05, n))
        q_pred = 780.0 * np.exp(-0.019 * np.arange(n))
        d = compute_diagnostics(q_obs, q_pred)
        cases.append({
            "name": f"diag_{label}",
            "inputs": {"q_obs": _tolist(q_obs), "q_pred": _tolist(q_pred)},
            "expected": {
                "rmse": d.rmse, "mae": d.mae, "mape": _scalar(d.mape), "r_squared": d.r_squared,
                "flags": {k: bool(v) for k, v in d.quality_flags.items()},
            },
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    # All-zero observations: MAPE must be inf.
    q_obs = np.zeros(10)
    q_pred = np.ones(10)
    d = compute_diagnostics(q_obs, q_pred)
    cases.append({
        "name": "diag_zero_obs",
        "inputs": {"q_obs": _tolist(q_obs), "q_pred": _tolist(q_pred)},
        "expected": {
            "rmse": d.rmse, "mae": d.mae, "mape": _scalar(d.mape), "r_squared": d.r_squared,
            "flags": {k: bool(v) for k, v in d.quality_flags.items()},
        },
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    return {"family": "diagnostics", "cases": cases}


def family_preprocess() -> dict:
    import pandas as pd
    from ressmith.primitives.preprocessing import (
        compute_cum_from_rate,
        compute_rate_from_cum,
        smooth_rate,
    )

    rng = np.random.default_rng(11)
    idx = pd.date_range("2021-01-31", periods=30, freq="ME")
    t_days = (idx - idx[0]).days.values.astype(float)
    rate = 900.0 * np.exp(-0.004 * t_days) * (1 + rng.normal(0, 0.04, 30))
    cum = compute_cum_from_rate(idx, rate)
    back = compute_rate_from_cum(idx, cum)

    cases = [
        {
            "name": "cum_from_rate_monthly",
            "inputs": {"op": "cum_from_rate", "t": _tolist(t_days), "values": _tolist(rate)},
            "expected": {"out": _tolist(cum)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        },
        {
            "name": "rate_from_cum_monthly",
            "inputs": {"op": "rate_from_cum", "t": _tolist(t_days), "values": _tolist(cum)},
            "expected": {"out": _tolist(back)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        },
    ]
    for window in [3, 4]:
        for method in ["median", "mean"]:
            for center in [False, True]:
                out = smooth_rate(rate, window=window, method=method, center=center)
                cases.append({
                    "name": f"smooth_{method}_w{window}_center{center}",
                    "inputs": {"op": "smooth", "t": _tolist(t_days), "values": _tolist(rate),
                                "window": window, "method": method, "center": center},
                    "expected": {"out": _tolist(np.asarray(out, dtype=float))},
                    "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
                })
    return {"family": "preprocess", "cases": cases}


def family_workflow() -> dict:
    """End-to-end fit_forecast differential: the Rust flow crate must
    (a) SSE-dominate the Python fit, and (b) reproduce the Python forecast
    values and DATES exactly when given the Python parameters — locking
    TimeGrid::forecast_grid to pandas date_range semantics."""
    import pandas as pd
    from ressmith.workflows.core import fit_forecast

    epoch = np.datetime64("1970-01-01")
    cases = []
    for seed in [0, 5]:
        t, q = synthetic_series(seed, n=30)
        start = pd.Timestamp("2020-01-31")
        dates = start + pd.to_timedelta(t, unit="D")
        data = pd.DataFrame({"oil": q}, index=pd.DatetimeIndex(dates))
        for model in ["arps_hyperbolic", "arps_exponential"]:
            for freq in ["D", "ME"]:
                forecast, params = fit_forecast(
                    data, model_name=model, horizon=12, frequency=freq
                )
                pred = dc.arps_hyperbolic(t, params["qi"], params["di"], params["b"]) \
                    if model == "arps_hyperbolic" \
                    else dc.arps_exponential(t, params["qi"], params["di"])
                sse = float(np.sum((q - pred) ** 2))
                forecast_days = [
                    int((np.datetime64(d.date()) - epoch) / np.timedelta64(1, "D"))
                    for d in forecast.yhat.index
                ]
                cases.append({
                    "name": f"workflow_{model}_{freq}_seed{seed}",
                    "inputs": {
                        "model": model,
                        "frequency": freq,
                        "horizon": 12,
                        "start_date": "2020-01-31",
                        "t": _tolist(t),
                        "q": _tolist(q),
                    },
                    "expected": {
                        "params": {k: float(v) for k, v in params.items()},
                        "sse": sse,
                        "forecast_epoch_days": forecast_days,
                        "yhat": _tolist(forecast.yhat.values),
                    },
                    "rtol": 1e-9, "atol": 0.0, "comparison": "workflow",
                })
    return {"family": "workflow", "cases": cases}


def family_econ_workflow() -> dict:
    """Cashflow/NPV/IRR/payout differential through the Python EconTask."""
    import pandas as pd
    from ressmith.objects.domain import EconSpec, ForecastResult
    from ressmith.tasks.core import EconTask

    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-31", periods=36, freq="ME")
    rates = 400.0 * np.exp(-0.03 * np.arange(36)) * (1 + rng.normal(0, 0.02, 36))
    cases = []
    for name, taxes in [("no_tax", None), ("with_tax", {"severance": 0.07})]:
        spec = EconSpec(
            price_assumptions={"oil": 72.5},
            opex=4000.0,
            capex=1_500_000.0,
            discount_rate=0.10,
            taxes=taxes,
            units={},
        )
        forecast = ForecastResult(yhat=pd.Series(rates, index=idx), metadata={})
        result, _summary = EconTask().run(forecast, spec)
        cases.append({
            "name": f"econ_workflow_{name}",
            "inputs": {
                "rates": _tolist(rates),
                "oil_price": 72.5,
                "opex": 4000.0,
                "capex": 1500000.0,
                "discount_rate": 0.10,
                "tax_rate": None if taxes is None else 0.07,
            },
            "expected": {
                "net_cashflow": _tolist(result.cashflows["net_cashflow"].values),
                "npv": _scalar(result.npv),
                "irr": None if result.irr is None else float(result.irr),
                "payout_period": None if result.payout_time is None else int(result.payout_time),
            },
            "rtol": 1e-9, "atol": 1e-9, "comparison": "econ_workflow",
        })
    return {"family": "econ_workflow", "cases": cases}


def _scalar_case(name: str, op: str, inputs: dict, value, rtol: float = 1e-12, atol: float = 0.0) -> dict:
    return {
        "name": name,
        "inputs": {"op": op, **inputs},
        "expected": {"value": _scalar(float(value)) if isinstance(value, (int, float, np.floating)) else value},
        "rtol": rtol,
        "atol": atol,
        "comparison": "allclose",
    }


def family_physics() -> dict:
    """Golden fixtures for the reservoir-physics port.

    Locks closed-form / scalar kernels that the Rust `physics::*` modules
    transliterate. Functions with intentional API divergences (e.g. Python
    spherical variogram at h=0 returning sill+nugget, Hubert–Willis empirical
    vs gradient form, full mud-weight-window structs) are omitted.
    """
    from ressmith.primitives import (
        coning,
        drilling,
        eor,
        formation_pressure as fp,
        geostats,
        interference,
        ipr,
        pvt,
        relative_permeability as rp,
        rock_mechanics,
        volumetrics,
        well_control,
    )

    cases: list[dict] = []

    # --- IPR ---
    cases.append(_scalar_case(
        "linear_ipr_basic", "linear_ipr",
        {"reservoir_pressure": 5000.0, "flowing_pressure": 3000.0, "productivity_index": 1.0},
        ipr.linear_ipr(5000.0, 3000.0, 1.0),
    ))
    cases.append(_scalar_case(
        "linear_ipr_shut_in", "linear_ipr",
        {"reservoir_pressure": 5000.0, "flowing_pressure": 5000.0, "productivity_index": 1.0},
        ipr.linear_ipr(5000.0, 5000.0, 1.0),
    ))
    cases.append(_scalar_case(
        "vogel_ipr_qmax", "vogel_ipr",
        {"reservoir_pressure": 5000.0, "flowing_pressure": 3000.0, "max_rate": 1000.0},
        ipr.vogel_ipr(5000.0, 3000.0, max_rate=1000.0),
    ))
    cases.append(_scalar_case(
        "vogel_ipr_with_pb", "vogel_ipr",
        {
            "reservoir_pressure": 5000.0, "flowing_pressure": 2000.0,
            "productivity_index": 1.0, "bubble_point_pressure": 3000.0,
        },
        ipr.vogel_ipr(5000.0, 2000.0, productivity_index=1.0, bubble_point_pressure=3000.0),
    ))
    cases.append(_scalar_case(
        "fetkovich_ipr", "fetkovich_ipr",
        {"reservoir_pressure": 5000.0, "flowing_pressure": 3000.0, "max_rate": 1000.0, "n": 0.5},
        ipr.fetkovich_ipr(5000.0, 3000.0, 1000.0, 0.5),
    ))
    # Rust composite is sum of linear layer IPRs (Python's linear-only path).
    layer_p, layer_j, pwf = [5000.0, 4500.0], [0.5, 0.8], 2000.0
    cases.append(_scalar_case(
        "composite_ipr_linear", "composite_ipr",
        {"flowing_pressure": pwf, "layer_pressures": layer_p, "layer_productivity_indices": layer_j},
        sum(max(0.0, j * (p - pwf)) for p, j in zip(layer_p, layer_j)),
    ))

    # --- Volumetrics ---
    cases.append(_scalar_case(
        "ooip", "original_oil_in_place",
        {"area": 640.0, "net_pay": 50.0, "porosity": 0.2, "oil_saturation": 0.7, "fvf": 1.2},
        volumetrics.original_oil_in_place(640.0, 50.0, 0.2, 0.7, 1.2),
    ))
    cases.append(_scalar_case(
        "ogip", "original_gas_in_place",
        {"area": 640.0, "net_pay": 50.0, "porosity": 0.2, "gas_saturation": 0.7, "fvf": 0.005},
        volumetrics.original_gas_in_place(640.0, 50.0, 0.2, 0.7, 0.005),
    ))
    cases.append(_scalar_case(
        "recovery_factor_water_drive", "recovery_factor",
        {"initial_pressure": 5000.0, "abandonment_pressure": 500.0, "drive_mechanism": "water_drive"},
        volumetrics.recovery_factor(5000.0, 500.0, "water_drive"),
    ))
    cases.append(_scalar_case(
        "darcy_flow_rate", "darcy_flow_rate",
        {
            "permeability": 50.0, "thickness": 30.0, "pressure_drawdown": 1000.0,
            "viscosity": 1.0, "fvf": 1.2, "drainage_radius": 1000.0,
            "wellbore_radius": 0.25, "skin": 0.0,
        },
        volumetrics.darcy_flow_rate(50.0, 30.0, 1000.0, 1.0, 1.2, 1000.0, 0.25, 0.0),
    ))

    # --- Drilling ---
    cases.append(_scalar_case(
        "hydrostatic_pressure", "hydrostatic_pressure",
        {"tvd": 10000.0, "mud_weight": 12.0},
        drilling.hydrostatic_pressure(10000.0, 12.0),
    ))
    cases.append(_scalar_case(
        "ecd", "equivalent_circulating_density",
        {"mud_weight": 12.0, "annular_pressure_loss": 200.0, "tvd": 10000.0},
        drilling.equivalent_circulating_density(12.0, 200.0, 10000.0),
    ))
    cases.append(_scalar_case(
        "annular_velocity", "annular_velocity",
        {"flow_rate_gpm": 500.0, "hole_diameter": 8.5, "pipe_od": 5.0},
        drilling.annular_velocity(500.0, 8.5, 5.0),
    ))
    burst = drilling.casing_burst(5000.0, 0.0, 80000.0, 0.5, 9.625)
    cases.append({
        "name": "casing_burst",
        "inputs": {
            "op": "casing_burst",
            "internal_pressure": 5000.0, "external_pressure": 0.0,
            "yield_strength": 80000.0, "wall_thickness": 0.5, "od": 9.625,
        },
        "expected": {
            "burst_pressure_psi": float(burst["burst_pressure_psi"]),
            "safety_factor": float(burst["safety_factor"]),
            "status": burst["status"],
        },
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    bit = drilling.bit_hydraulics(3000.0, 500.0, 500.0)
    cases.append({
        "name": "bit_hydraulics",
        "inputs": {"op": "bit_hydraulics", "pump_pressure": 3000.0, "flow_rate": 500.0, "parasitic_loss": 500.0},
        "expected": {
            "bit_pressure_psi": float(bit["bit_pressure_psi"]),
            "hydraulic_horsepower": float(bit["hydraulic_horsepower"]),
            "impact_force_lbs": float(bit["impact_force_lbs"]),
        },
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })

    # --- Well control ---
    fp_sidpp = well_control.formation_pressure_from_sidpp(200.0, 10.0, 10000.0)
    cases.append(_scalar_case(
        "formation_pressure_from_sidpp", "formation_pressure_from_sidpp",
        {"sidpp": 200.0, "mud_weight": 10.0, "tvd": 10000.0},
        fp_sidpp,
    ))
    cases.append(_scalar_case(
        "kick_intensity", "kick_intensity",
        {"formation_pressure": fp_sidpp, "tvd": 10000.0},
        well_control.kick_intensity(fp_sidpp, 10000.0),
    ))
    cases.append(_scalar_case(
        "kill_mud_weight", "calculate_kill_mud_weight",
        {"formation_pressure": fp_sidpp, "tvd": 10000.0, "safety_margin": 0.5},
        well_control.calculate_kill_mud_weight(fp_sidpp, 10000.0, safety_margin=0.5),
    ))
    cases.append(_scalar_case(
        "initial_circulating_pressure", "calculate_initial_circulating_pressure",
        {"spr": 500.0, "sidpp": 200.0},
        well_control.calculate_initial_circulating_pressure(500.0, 200.0),
    ))
    cases.append(_scalar_case(
        "final_circulating_pressure", "calculate_final_circulating_pressure",
        {"spr": 500.0, "kill_mud_weight": 11.5, "original_mud_weight": 10.0},
        well_control.calculate_final_circulating_pressure(500.0, 11.5, 10.0),
    ))

    # --- Geostats (h > 0 — Python spherical/linear initialize h=0 to sill+nugget) ---
    for model, h in [("spherical", 50.0), ("spherical", 100.0),
                     ("exponential", 50.0), ("gaussian", 50.0),
                     ("linear", 50.0), ("power", 50.0)]:
        val = float(geostats.variogram_model(np.array([h]), model, 100.0, 1.0, 0.1)[0])
        cases.append(_scalar_case(
            f"variogram_{model}_h{h:g}", "variogram_model",
            {"model": model, "h": h, "range": 100.0, "sill": 1.0, "nugget": 0.1},
            val,
        ))

    # --- Rock mechanics ---
    cases.append(_scalar_case(
        "youngs_modulus", "calculate_youngs_modulus",
        {"vp": 10000.0, "vs": 5000.0, "density": 2.3},
        rock_mechanics.calculate_youngs_modulus(10000.0, 5000.0, 2.3),
    ))
    cases.append(_scalar_case(
        "poissons_ratio", "calculate_poissons_ratio",
        {"vp": 10000.0, "vs": 5000.0},
        rock_mechanics.calculate_poissons_ratio(10000.0, 5000.0),
    ))
    cases.append(_scalar_case(
        "bulk_modulus", "calculate_bulk_modulus",
        {"vp": 10000.0, "vs": 5000.0, "density": 2.3},
        rock_mechanics.calculate_bulk_modulus(10000.0, 5000.0, 2.3),
    ))
    cases.append(_scalar_case(
        "shear_modulus", "calculate_shear_modulus",
        {"vs": 5000.0, "density": 2.3},
        rock_mechanics.calculate_shear_modulus(5000.0, 2.3),
    ))
    cases.append(_scalar_case(
        "sonic_to_velocity", "sonic_to_velocity",
        {"dt": 80.0},
        rock_mechanics.sonic_to_velocity(80.0),
    ))
    cases.append(_scalar_case(
        "ucs_from_sonic", "ucs_from_sonic",
        {"dt_compressional": 80.0},
        rock_mechanics.ucs_from_sonic(80.0),
    ))
    cases.append(_scalar_case(
        "tensile_from_ucs", "tensile_strength_from_ucs",
        {"ucs": 5000.0, "ratio": 0.1},
        rock_mechanics.tensile_strength_from_ucs(5000.0, 0.1),
    ))

    # --- Relative permeability ---
    cases.append(_scalar_case(
        "corey_kr", "corey_relative_permeability",
        {
            "saturation": 0.4, "saturation_irreducible": 0.2,
            "saturation_residual": 0.2, "exponent": 2.0, "endpoint": 1.0,
        },
        float(rp.corey_relative_permeability(np.array([0.4]), 0.2, 0.2, 2.0, 1.0)[0]),
    ))
    cases.append(_scalar_case(
        "let_kr", "let_relative_permeability",
        {
            "saturation": 0.4, "saturation_irreducible": 0.2,
            "saturation_residual": 0.2, "l": 2.0, "e": 1.0, "t": 2.0, "endpoint": 1.0,
        },
        float(rp.let_relative_permeability(np.array([0.4]), 0.2, 0.2, 2.0, 1.0, 2.0, 1.0)[0]),
    ))
    ow = rp.calculate_oil_water_relative_permeability(np.array([0.35]), 0.2, 0.2)
    cases.append({
        "name": "oil_water_corey_pair",
        "inputs": {
            "op": "oil_water_corey_pair",
            "water_saturation": 0.35,
            "oil_saturation_irreducible": 0.2,
            "water_saturation_residual": 0.2,
            "n_w": 2.0, "n_o": 2.0,
        },
        "expected": {"krw": float(ow["krw"][0]), "kro": float(ow["kro"][0])},
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })

    # --- Coning / EOR / interference ---
    cases.append(_scalar_case(
        "meyer_gardner", "meyer_gardner_critical_rate",
        {
            "oil_density": 50.0, "water_density": 62.4, "permeability": 100.0,
            "reservoir_thickness": 50.0, "well_completion_interval": 20.0,
            "oil_viscosity": 1.0, "fvf": 1.2,
        },
        coning.meyer_gardner_critical_rate(50.0, 62.4, 100.0, 50.0, 20.0, 1.0, 1.2),
    ))
    cases.append(_scalar_case(
        "coning_index", "coning_index",
        {"production_rate": 500.0, "critical_rate": 200.0},
        coning.calculate_coning_index(500.0, 200.0),
    ))
    for pattern in ["five_spot", "line_drive", "peripheral"]:
        cases.append(_scalar_case(
            f"areal_sweep_{pattern}", "areal_sweep_efficiency",
            {"pattern_type": pattern, "mobility_ratio": 2.0, "pore_volumes_injected": 0.5},
            eor.calculate_areal_sweep_efficiency(pattern, 2.0, 0.5),
        ))
    cases.append(_scalar_case(
        "displacement_efficiency", "displacement_efficiency",
        {"oil_saturation_initial": 0.7, "oil_saturation_residual": 0.25},
        eor.calculate_displacement_efficiency(0.7, 0.25),
    ))
    cases.append(_scalar_case(
        "vertical_sweep", "vertical_sweep_efficiency",
        {"mobility_ratio": 2.0, "permeability_variation": 0.5, "pore_volumes_injected": 0.5},
        eor.calculate_vertical_sweep_efficiency(2.0, 0.5, 0.5),
    ))
    cases.append(_scalar_case(
        "injection_efficiency", "injection_efficiency",
        {"injection_rate": 1000.0, "production_rate": 800.0, "vrr": 1.0},
        eor.calculate_injection_efficiency(1000.0, 800.0, 1.0),
    ))
    cases.append(_scalar_case(
        "well_distance", "well_distance_ft",
        {"lat1": 29.0, "lon1": -95.0, "lat2": 29.01, "lon2": -95.01},
        interference.calculate_well_distance(29.0, -95.0, 29.01, -95.01),
    ))
    # FVF is unused in the Python formula; Rust omits it. Same numbers.
    cases.append(_scalar_case(
        "drainage_radius", "drainage_radius",
        {
            "permeability": 50.0, "porosity": 0.15, "total_compressibility": 1e-5,
            "production_time": 365.0, "viscosity": 1.0,
        },
        interference.estimate_drainage_radius(50.0, 0.15, 1e-5, 365.0, 1.0),
    ))
    cases.append(_scalar_case(
        "interference_factor_overlap", "interference_factor",
        {"distance": 500.0, "drainage_radius_1": 400.0, "drainage_radius_2": 400.0},
        float(interference.calculate_interference_factor(500.0, 400.0, 400.0)),
    ))
    cases.append(_scalar_case(
        "interference_factor_none", "interference_factor",
        {"distance": 2000.0, "drainage_radius_1": 500.0, "drainage_radius_2": 500.0},
        float(interference.calculate_interference_factor(2000.0, 500.0, 500.0)),
    ))
    cases.append(_scalar_case(
        "production_interference_pct", "production_interference_percent",
        {"distance": 500.0, "drainage_radius_1": 400.0, "drainage_radius_2": 400.0},
        float(interference.estimate_production_interference(500.0, 400.0, 400.0)),
    ))

    # --- Formation pressure ---
    ob = fp.estimate_overburden_from_depth(10000.0, 0.0, 2.31)
    cases.append({
        "name": "overburden_from_depth",
        "inputs": {"op": "estimate_overburden_from_depth", "depth": 10000.0, "water_depth": 0.0, "average_density": 2.31},
        "expected": {
            "overburden_pressure_psi": float(ob["overburden_pressure_psi"]),
            "gradient_psi_ft": float(ob["gradient_psi_ft"]),
            "equivalent_mud_weight_ppg": float(ob["equivalent_mud_weight_ppg"]),
        },
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    cases.append(_scalar_case(
        "normal_compaction_trend", "normal_compaction_trend",
        {"depth": 5000.0, "surface_porosity": 0.4, "compaction_constant": 0.0003},
        fp.normal_compaction_trend(5000.0, 0.4, 0.0003),
    ))
    # Python rounds the dict fields; lock the underlying unrounded values so
    # Rust (which does not re-round) matches bit-for-bit.
    observed, normal, ob_grad, p_normal, exp = 1.0, 1.0, 1.0, 0.465, 3.0
    ratio = abs(observed / normal)
    ppg_raw = ob_grad - (ob_grad - p_normal) * (ratio**exp)
    depth = 10000.0
    cases.append({
        "name": "eatons_method",
        "inputs": {
            "op": "eatons_method",
            "observed_parameter": observed, "normal_parameter": normal,
            "overburden_gradient": ob_grad, "depth": depth,
            "normal_pressure_gradient": p_normal, "exponent": exp,
        },
        "expected": {
            "pore_pressure_gradient_psi_ft": ppg_raw,
            "equivalent_mud_weight_ppg": ppg_raw / 0.052,
            "pore_pressure_psi": ppg_raw * depth,
        },
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    # Sanity: generator still exercises the Python path.
    assert abs(fp.eatons_method(observed, normal, ob_grad, p_normal, exp)[
        "pore_pressure_gradient_psi_ft"
    ] - ppg_raw) < 1e-9

    # --- PVT closed forms (not the full calculate_pvt_properties bundle —
    # Rust hard-codes mug/muw differently from Python's Lee-Gonzalez path). ---
    cases.append(_scalar_case(
        "standing_rs", "standing_rs",
        {"pressure": 5000.0, "temperature": 200.0, "api_gravity": 30.0, "gas_gravity": 0.65},
        pvt.standing_rs(5000.0, 200.0, 30.0, 0.65),
    ))
    cases.append(_scalar_case(
        "standing_bo", "standing_bo",
        {"rs": 800.0, "temperature": 200.0, "api_gravity": 30.0, "gas_gravity": 0.65},
        pvt.standing_bo(800.0, 200.0, 30.0, 0.65),
    ))
    cases.append(_scalar_case(
        "gas_z_factor", "gas_z_factor",
        {"pressure": 5000.0, "temperature": 200.0, "gas_gravity": 0.65},
        pvt.gas_z_factor(5000.0, 200.0, 0.65),
    ))
    cases.append(_scalar_case(
        "vasquez_beggs_rs", "vasquez_beggs_rs",
        {
            "pressure": 5000.0, "temperature": 200.0, "api_gravity": 30.0,
            "gas_gravity": 0.65, "pressure_sep": 100.0, "temperature_sep": 60.0,
        },
        pvt.vasquez_beggs_rs(5000.0, 200.0, 30.0, 0.65, pressure_sep=100.0, temperature_sep=60.0),
    ))

    return {"family": "physics", "cases": cases}


FAMILIES = {
    "arps_rates": family_arps_rates,
    "arps_cums": family_arps_cums,
    "advanced_rates": family_advanced_rates,
    "variant_rates": family_variant_rates,
    "fits": family_fits,
    "eur": family_eur,
    "npv": family_npv,
    "irr": family_irr,
    "diagnostics": family_diagnostics,
    "preprocess": family_preprocess,
    "workflow": family_workflow,
    "econ_workflow": family_econ_workflow,
    "physics": family_physics,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--families", nargs="*", default=sorted(FAMILIES))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    # Flow-level (workflow) families live in a subdirectory so the core
    # harness (which fails on unknown families) never sees them.
    flow_families = {"workflow", "econ_workflow"}
    (args.out / "flow").mkdir(exist_ok=True)
    for name in args.families:
        payload = FAMILIES[name]()
        base = args.out / "flow" if name in flow_families else args.out
        path = base / f"{name}.json"
        path.write_text(json.dumps(payload, indent=1))
        print(f"wrote {path} ({len(payload['cases'])} cases)")


if __name__ == "__main__":
    main()
