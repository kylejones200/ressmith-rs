"""Pandas-friendly accessors for the native Rust engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

try:
    from . import _engine
except ImportError as exc:  # pragma: no cover - exercised before wheel build
    _engine = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


EPOCH = pd.Timestamp("1970-01-01")


@dataclass(frozen=True)
class NativeForecast:
    """Result returned by the native fit/forecast adapter."""

    forecast: pd.Series
    params: dict[str, Any]
    diagnostics: dict[str, Any]
    model_json: str


def available() -> bool:
    """Return whether the compiled Rust extension is importable."""

    return _engine is not None


def _require_engine() -> Any:
    if _engine is None:
        raise RuntimeError("ressmith native engine is not installed") from _IMPORT_ERROR
    return _engine


def _epoch_days(index: pd.DatetimeIndex) -> np.ndarray:
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("data index must be a DatetimeIndex")
    return ((index.normalize() - EPOCH) // pd.Timedelta(days=1)).to_numpy(
        dtype=np.int64
    )


def _dates_from_epoch_days(days: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime(days.astype("int64"), unit="D", origin="unix")


def fit_forecast(
    data: pd.DataFrame | pd.Series,
    model_name: str = "arps_hyperbolic",
    horizon: int = 24,
    *,
    phase: str = "oil",
    frequency: str = "D",
) -> NativeForecast:
    """Fit and forecast through the Rust engine."""

    engine = _require_engine()
    if isinstance(data, pd.Series):
        values = data.to_numpy(dtype=float)
        index = data.index
    else:
        if phase not in data.columns:
            raise ValueError(f"data must include a {phase!r} column")
        values = data[phase].to_numpy(dtype=float)
        index = data.index

    result = engine.fit_forecast(
        _epoch_days(index),
        values,
        model_name,
        horizon,
        frequency,
        phase,
    )
    forecast = pd.Series(
        np.asarray(result["yhat"], dtype=float),
        index=_dates_from_epoch_days(np.asarray(result["forecast_epoch_days"])),
        name=phase,
    )
    diagnostics = {
        "sse": result["sse"],
        "fit_method": result["fit_method"],
        "rmse": result["rmse"],
        "mae": result["mae"],
        "mape": result["mape"],
        "r_squared": result["r_squared"],
        "warnings": result["warnings"],
    }
    return NativeForecast(
        forecast=forecast,
        params=dict(result["params"]),
        diagnostics=diagnostics,
        model_json=result["model_json"],
    )


def predict_rates(model_json: str, t_days: np.ndarray) -> np.ndarray:
    """Predict rates for a serialized native model."""

    return np.asarray(_require_engine().predict_rates(model_json, t_days), dtype=float)


def estimate_eur(model_json: str, t_max: float = 360.0, econ_limit: float = 10.0):
    """Estimate EUR for a serialized native model."""

    return _require_engine().estimate_eur(model_json, t_max, econ_limit)


def npv(cashflow: np.ndarray, annual_rate: float, periods_per_year: int = 12) -> float:
    """Compute NPV through the native economics kernel."""

    return float(_require_engine().npv(cashflow, annual_rate, periods_per_year))


def irr(cashflow: np.ndarray, periods_per_year: int = 12) -> float | None:
    """Compute annualized IRR through the native economics kernel."""

    value = _require_engine().irr(cashflow, periods_per_year)
    return None if value is None else float(value)


def linear_ipr(
    reservoir_pressure: float,
    flowing_pressure: float,
    productivity_index: float,
) -> float:
    """Compute a linear inflow-performance rate through the native kernel."""

    return float(
        _require_engine().linear_ipr(
            reservoir_pressure, flowing_pressure, productivity_index
        )
    )


def vogel_ipr(
    reservoir_pressure: float,
    flowing_pressure: float,
    *,
    max_rate: float | None = None,
    productivity_index: float | None = None,
    bubble_point_pressure: float | None = None,
) -> float:
    """Compute a Vogel inflow-performance rate through the native kernel."""

    return float(
        _require_engine().vogel_ipr(
            reservoir_pressure,
            flowing_pressure,
            max_rate,
            productivity_index,
            bubble_point_pressure,
        )
    )


def pvt_properties(
    pressure: float,
    temperature: float,
    api_gravity: float,
    gas_gravity: float = 0.65,
) -> dict[str, float]:
    """Calculate native PVT properties at reservoir conditions."""

    return dict(
        _require_engine().pvt_properties(
            pressure, temperature, api_gravity, gas_gravity
        )
    )


def oil_water_relative_permeability(
    water_saturation: np.ndarray,
    *,
    oil_saturation_irreducible: float = 0.2,
    water_saturation_residual: float = 0.2,
    n_w: float = 2.0,
    n_o: float = 2.0,
) -> pd.DataFrame:
    """Calculate native Corey oil/water relative permeability curves."""

    result = _require_engine().oil_water_relative_permeability(
        np.asarray(water_saturation, dtype=float),
        oil_saturation_irreducible,
        water_saturation_residual,
        n_w,
        n_o,
    )
    return pd.DataFrame(
        {
            "water_saturation": np.asarray(water_saturation, dtype=float),
            "krw": np.asarray(result["krw"], dtype=float),
            "kro": np.asarray(result["kro"], dtype=float),
        }
    )


def waterflood_analysis(
    pattern_type: str,
    injection_rate: float,
    production_rate: float,
    mobility_ratio: float,
    oil_saturation_initial: float,
    oil_saturation_residual: float,
    pore_volumes_injected: float,
    permeability_variation: float = 0.5,
    voidage_replacement_ratio: float = 1.0,
) -> dict[str, float]:
    """Analyze waterflood efficiency through the native flow layer."""

    return dict(
        _require_engine().waterflood_analysis(
            pattern_type,
            injection_rate,
            production_rate,
            mobility_ratio,
            oil_saturation_initial,
            oil_saturation_residual,
            pore_volumes_injected,
            permeability_variation,
            voidage_replacement_ratio,
        )
    )


def interference_analysis(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    permeability: float,
    porosity: float,
    total_compressibility: float,
    production_time: float,
    viscosity: float = 1.0,
) -> dict[str, float]:
    """Analyze well interference through the native flow layer."""

    return dict(
        _require_engine().interference_analysis(
            lat1,
            lon1,
            lat2,
            lon2,
            permeability,
            porosity,
            total_compressibility,
            production_time,
            viscosity,
        )
    )


def hydrostatic_pressure(true_vertical_depth: float, mud_weight: float) -> float:
    """Mud hydrostatic pressure through the native drilling kernel."""

    return float(_require_engine().hydrostatic_pressure(true_vertical_depth, mud_weight))


def original_oil_in_place(
    area: float,
    net_pay: float,
    porosity: float,
    oil_saturation: float,
    formation_volume_factor: float,
) -> float:
    """Volumetric OOIP through the native kernel."""

    return float(
        _require_engine().original_oil_in_place(
            area, net_pay, porosity, oil_saturation, formation_volume_factor
        )
    )


def original_gas_in_place(
    area: float,
    net_pay: float,
    porosity: float,
    gas_saturation: float,
    formation_volume_factor: float,
) -> float:
    """Volumetric OGIP through the native kernel."""

    return float(
        _require_engine().original_gas_in_place(
            area, net_pay, porosity, gas_saturation, formation_volume_factor
        )
    )


def kick_analysis_study(
    pit_gain: float,
    sidpp: float,
    mud_weight: float,
    tvd: float,
) -> dict[str, float]:
    """Kick detection and kill-weight study through the native flow layer."""

    return dict(_require_engine().kick_analysis_study(pit_gain, sidpp, mud_weight, tvd))


def formation_pressure_study(
    depth: float,
    mud_weight: float,
    overburden_gradient: float,
    water_depth: float = 0.0,
) -> dict[str, float]:
    """Formation-pressure / drilling-window study through the native flow layer."""

    return dict(
        _require_engine().formation_pressure_study(
            depth, mud_weight, overburden_gradient, water_depth
        )
    )


def youngs_modulus(vp: float, vs: float, density: float) -> float:
    """Dynamic Young's modulus through the native rock-mechanics kernel."""

    return float(_require_engine().youngs_modulus(vp, vs, density))


def poissons_ratio(vp: float, vs: float) -> float:
    """Poisson's ratio through the native rock-mechanics kernel."""

    return float(_require_engine().poissons_ratio(vp, vs))


def variogram(
    model: str,
    h: float,
    range_: float,
    sill: float,
    nugget: float = 0.0,
) -> float:
    """Variogram model evaluation through the native geostats kernel."""

    return float(_require_engine().variogram(model, h, range_, sill, nugget))
