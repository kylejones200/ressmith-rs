//! PyO3 bindings for the ressmith engine.
//!
//! Flat functions over numpy arrays: dates cross the boundary as i64 epoch
//! days, values as f64. No pandas here — the pure-Python `ressmith`
//! shim does DataFrame conversion.

use chrono::NaiveDate;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use ressmith_core::econ::{evaluate_economics, EconSpec};
use ressmith_core::physics as core_physics;
use ressmith_core::reserves::eur_of_model;
use ressmith_core::types::{Frequency, Phase, PhaseMap, TimeGrid};
use ressmith_core::uncertainty::{monte_carlo_forecast, params_of};
use ressmith_core::{fit_decline, DeclineModel, FitOptions, ModelKind, RateModel};
use ressmith_flow::frame::WellFrame;
use ressmith_flow::runner::{collect_run_output, run_field, RunnerConfig};
use ressmith_flow::workflow::{fit_forecast as flow_fit_forecast, FitForecastOptions};

fn value_error<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

const EPOCH_ERR: &str = "epoch day out of range";

fn date_from_epoch_days(days: i64) -> PyResult<NaiveDate> {
    NaiveDate::from_ymd_opt(1970, 1, 1)
        .unwrap()
        .checked_add_signed(chrono::Duration::days(days))
        .ok_or_else(|| PyValueError::new_err(EPOCH_ERR))
}

fn epoch_days(date: NaiveDate) -> i64 {
    (date - NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()).num_days()
}

fn frame_from_arrays(dates: &[i64], values: &[f64], phase: Phase) -> PyResult<WellFrame> {
    let dates: Vec<NaiveDate> = dates
        .iter()
        .map(|d| date_from_epoch_days(*d))
        .collect::<PyResult<_>>()?;
    let (oil, gas, water) = match phase {
        Phase::Oil => (Some(values.to_vec()), None, None),
        Phase::Gas => (None, Some(values.to_vec()), None),
        Phase::Water => (None, None, Some(values.to_vec())),
    };
    WellFrame::new(&dates, oil, gas, water).map_err(value_error)
}

fn parse_phase(phase: &str) -> PyResult<Phase> {
    match phase {
        "oil" => Ok(Phase::Oil),
        "gas" => Ok(Phase::Gas),
        "water" => Ok(Phase::Water),
        other => Err(PyValueError::new_err(format!("unknown phase: {other}"))),
    }
}

fn model_to_dict<'py>(py: Python<'py>, model: &DeclineModel) -> PyResult<Bound<'py, PyDict>> {
    let params = PyDict::new(py);
    for (name, value) in params_of(model) {
        params.set_item(name, value)?;
    }
    Ok(params)
}

fn fit_result_dict<'py>(
    py: Python<'py>,
    fitted: &ressmith_flow::workflow::FitForecast,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("model", fitted.outcome.model.kind().name())?;
    out.set_item("params", model_to_dict(py, &fitted.outcome.model)?)?;
    out.set_item(
        "model_json",
        serde_json::to_string(&fitted.outcome.model).map_err(value_error)?,
    )?;
    out.set_item("sse", fitted.outcome.sse)?;
    out.set_item(
        "fit_method",
        serde_json::to_value(fitted.outcome.method)
            .map_err(value_error)?
            .as_str()
            .unwrap_or("unknown"),
    )?;
    out.set_item("rmse", fitted.diagnostics.metrics.rmse)?;
    out.set_item("mae", fitted.diagnostics.metrics.mae)?;
    out.set_item("mape", fitted.diagnostics.metrics.mape)?;
    out.set_item("r_squared", fitted.diagnostics.metrics.r_squared)?;
    out.set_item("warnings", fitted.outcome.warnings.clone())?;
    let forecast_days: Vec<i64> = fitted
        .forecast
        .grid
        .dates()
        .iter()
        .map(|d| epoch_days(*d))
        .collect();
    out.set_item("forecast_epoch_days", forecast_days.into_pyarray(py))?;
    out.set_item("yhat", fitted.forecast.rate.clone().into_pyarray(py))?;
    Ok(out)
}

/// Fit a decline model on (t_days, q). Returns params/sse/fit_method.
#[pyfunction]
#[pyo3(signature = (t_days, q, model, grid_only=false))]
fn fit_decline_py<'py>(
    py: Python<'py>,
    t_days: PyReadonlyArray1<'py, f64>,
    q: PyReadonlyArray1<'py, f64>,
    model: &str,
    grid_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let kind = ModelKind::parse(model).map_err(value_error)?;
    let opts = FitOptions {
        use_optimizer: !grid_only,
        ..FitOptions::default()
    };
    let outcome =
        fit_decline(kind, t_days.as_slice()?, q.as_slice()?, &opts).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("model", outcome.model.kind().name())?;
    out.set_item("params", model_to_dict(py, &outcome.model)?)?;
    out.set_item(
        "model_json",
        serde_json::to_string(&outcome.model).map_err(value_error)?,
    )?;
    out.set_item("sse", outcome.sse)?;
    out.set_item(
        "fit_method",
        serde_json::to_value(outcome.method)
            .map_err(value_error)?
            .as_str()
            .unwrap_or("unknown"),
    )?;
    out.set_item("warnings", outcome.warnings)?;
    Ok(out)
}

/// Rates of a serialized model (the `model_json` from a fit) at day offsets.
#[pyfunction]
fn predict_rates<'py>(
    py: Python<'py>,
    model_json: &str,
    t_days: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let model: DeclineModel = serde_json::from_str(model_json).map_err(value_error)?;
    let rates = model.rate_at(t_days.as_slice()?).map_err(value_error)?;
    Ok(rates.into_pyarray(py))
}

/// Fit + forecast on (epoch-day dates, values). Mirrors
/// `ressmith.workflows.core.fit_forecast`.
#[pyfunction]
#[pyo3(signature = (dates_epoch_days, values, model="arps_hyperbolic", horizon=24, frequency="D", phase="oil"))]
fn fit_forecast<'py>(
    py: Python<'py>,
    dates_epoch_days: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    model: &str,
    horizon: usize,
    frequency: &str,
    phase: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let phase = parse_phase(phase)?;
    let frame = frame_from_arrays(dates_epoch_days.as_slice()?, values.as_slice()?, phase)?;
    let kind = ModelKind::parse(model).map_err(value_error)?;
    let opts = FitForecastOptions {
        horizon,
        frequency: Frequency::parse(frequency).map_err(value_error)?,
        phase,
        ..FitForecastOptions::default()
    };
    let fitted = flow_fit_forecast(&frame, kind, &opts).map_err(value_error)?;
    fit_result_dict(py, &fitted)
}

/// Analytic EUR from fitted parameters.
#[pyfunction]
#[pyo3(signature = (model_json, t_max=360.0, econ_limit=10.0))]
fn estimate_eur(model_json: &str, t_max: f64, econ_limit: f64) -> PyResult<Option<f64>> {
    let model: DeclineModel = serde_json::from_str(model_json).map_err(value_error)?;
    Ok(eur_of_model(&model, t_max, econ_limit))
}

/// NPV of a net cashflow at an annual rate (canonical pydca convention).
#[pyfunction]
#[pyo3(signature = (net_cashflow, annual_rate, periods_per_year=12))]
fn npv(
    net_cashflow: PyReadonlyArray1<'_, f64>,
    annual_rate: f64,
    periods_per_year: u32,
) -> PyResult<f64> {
    Ok(ressmith_core::econ::npv_of_cashflow(
        net_cashflow.as_slice()?,
        annual_rate,
        periods_per_year,
    ))
}

/// Annual IRR (None when no root exists).
#[pyfunction]
#[pyo3(signature = (net_cashflow, periods_per_year=12))]
fn irr(net_cashflow: PyReadonlyArray1<'_, f64>, periods_per_year: u32) -> PyResult<Option<f64>> {
    Ok(ressmith_core::econ::irr_of_cashflow(
        net_cashflow.as_slice()?,
        periods_per_year,
    ))
}

/// Cashflow + NPV + IRR + payout from forecast rates.
#[pyfunction]
#[pyo3(signature = (rates, opex, capex, discount_rate, oil_price=None, gas_price=None, water_price=None, tax_rate=None, phase="oil"))]
#[allow(clippy::too_many_arguments)]
fn economics<'py>(
    py: Python<'py>,
    rates: PyReadonlyArray1<'py, f64>,
    opex: f64,
    capex: f64,
    discount_rate: f64,
    oil_price: Option<f64>,
    gas_price: Option<f64>,
    water_price: Option<f64>,
    tax_rate: Option<f64>,
    phase: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = EconSpec {
        prices: PhaseMap {
            oil: oil_price,
            gas: gas_price,
            water: water_price,
        },
        opex,
        capex,
        discount_rate,
        tax_rate,
    };
    let outcome = evaluate_economics(rates.as_slice()?, None, parse_phase(phase)?, &spec)
        .map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("npv", outcome.npv)?;
    out.set_item("irr", outcome.irr)?;
    out.set_item("payout_period", outcome.payout_period)?;
    out.set_item(
        "net_cashflow",
        outcome.cashflow.net_cashflow.into_pyarray(py),
    )?;
    out.set_item("revenue", outcome.cashflow.revenue.into_pyarray(py))?;
    Ok(out)
}

/// Monte Carlo P10/P50/P90 bands for a fitted model on day offsets.
#[pyfunction]
#[pyo3(signature = (model_json, t_days, n_samples=1000, seed=0))]
fn monte_carlo<'py>(
    py: Python<'py>,
    model_json: &str,
    t_days: PyReadonlyArray1<'py, f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let model: DeclineModel = serde_json::from_str(model_json).map_err(value_error)?;
    let mc = monte_carlo_forecast(&model, t_days.as_slice()?, n_samples, None, seed)
        .map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("p10", mc.p10.into_pyarray(py))?;
    out.set_item("p50", mc.p50.into_pyarray(py))?;
    out.set_item("p90", mc.p90.into_pyarray(py))?;
    Ok(out)
}

/// Multi-well batch: wells = list of (well_id, epoch_days, values). Rayon
/// inside, GIL released. Returns the 3-table output as one JSON string
/// (the shim reconstructs DataFrames).
#[pyfunction]
#[pyo3(signature = (wells, model="arps_hyperbolic", horizon=24, frequency="D", phase="oil", max_retries=1))]
fn run_batch(
    py: Python<'_>,
    wells: Vec<(String, Vec<i64>, Vec<f64>)>,
    model: &str,
    horizon: usize,
    frequency: &str,
    phase: &str,
    max_retries: u32,
) -> PyResult<String> {
    let phase = parse_phase(phase)?;
    let kind = ModelKind::parse(model).map_err(value_error)?;
    let opts = FitForecastOptions {
        horizon,
        frequency: Frequency::parse(frequency).map_err(value_error)?,
        phase,
        ..FitForecastOptions::default()
    };
    let frames: Vec<(String, WellFrame)> = wells
        .into_iter()
        .map(|(well_id, dates, values)| {
            frame_from_arrays(&dates, &values, phase).map(|frame| (well_id, frame))
        })
        .collect::<PyResult<_>>()?;

    let cfg = RunnerConfig {
        max_retries,
        ..RunnerConfig::default()
    };
    let output = py.allow_threads(|| {
        run_field(&frames, kind, &opts, &cfg).map(|outcomes| collect_run_output(&outcomes))
    });
    serde_json::to_string(&output.map_err(value_error)?).map_err(value_error)
}

/// Grid of forecast dates: mirrors pandas date_range(origin, periods, freq).
#[pyfunction]
fn forecast_dates<'py>(
    py: Python<'py>,
    origin_epoch_day: i64,
    horizon: usize,
    frequency: &str,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let origin = date_from_epoch_days(origin_epoch_day)?;
    let history = TimeGrid::daily(origin, 1);
    let grid = history
        .forecast_grid(horizon, Frequency::parse(frequency).map_err(value_error)?)
        .map_err(value_error)?;
    let days: Vec<i64> = grid.dates().iter().map(|d| epoch_days(*d)).collect();
    Ok(days.into_pyarray(py))
}

#[pyfunction]
fn linear_ipr(reservoir_pressure: f64, flowing_pressure: f64, productivity_index: f64) -> f64 {
    core_physics::ipr::linear_ipr(reservoir_pressure, flowing_pressure, productivity_index)
}

#[pyfunction]
#[pyo3(signature = (reservoir_pressure, flowing_pressure, max_rate=None, productivity_index=None, bubble_point_pressure=None))]
fn vogel_ipr(
    reservoir_pressure: f64,
    flowing_pressure: f64,
    max_rate: Option<f64>,
    productivity_index: Option<f64>,
    bubble_point_pressure: Option<f64>,
) -> PyResult<f64> {
    core_physics::ipr::vogel_ipr(
        reservoir_pressure,
        flowing_pressure,
        max_rate,
        productivity_index,
        bubble_point_pressure,
    )
    .map_err(value_error)
}

#[pyfunction]
#[pyo3(signature = (pressure, temperature, api_gravity, gas_gravity=0.65))]
fn pvt_properties<'py>(
    py: Python<'py>,
    pressure: f64,
    temperature: f64,
    api_gravity: f64,
    gas_gravity: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let pvt = core_physics::pvt::calculate_pvt_properties(
        pressure,
        temperature,
        api_gravity,
        gas_gravity,
    );
    let out = PyDict::new(py);
    out.set_item("Bo", pvt.bo)?;
    out.set_item("Rs", pvt.rs)?;
    out.set_item("Bg", pvt.bg)?;
    out.set_item("muo", pvt.muo)?;
    out.set_item("mug", pvt.mug)?;
    out.set_item("Bw", pvt.bw)?;
    out.set_item("muw", pvt.muw)?;
    out.set_item("Z", pvt.z)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (water_saturation, oil_saturation_irreducible=0.2, water_saturation_residual=0.2, n_w=2.0, n_o=2.0))]
fn oil_water_relative_permeability<'py>(
    py: Python<'py>,
    water_saturation: PyReadonlyArray1<'py, f64>,
    oil_saturation_irreducible: f64,
    water_saturation_residual: f64,
    n_w: f64,
    n_o: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let pairs: Vec<(f64, f64)> = water_saturation
        .as_slice()?
        .iter()
        .map(|sw| {
            core_physics::relative_permeability::oil_water_corey_pair(
                *sw,
                oil_saturation_irreducible,
                water_saturation_residual,
                n_w,
                n_o,
            )
        })
        .collect();
    let krw: Vec<f64> = pairs.iter().map(|(w, _)| *w).collect();
    let kro: Vec<f64> = pairs.iter().map(|(_, o)| *o).collect();
    let out = PyDict::new(py);
    out.set_item("krw", krw.into_pyarray(py))?;
    out.set_item("kro", kro.into_pyarray(py))?;
    Ok(out)
}

#[pyfunction]
fn meyer_gardner_critical_rate(
    oil_density: f64,
    water_density: f64,
    permeability: f64,
    reservoir_thickness: f64,
    well_completion_interval: f64,
    oil_viscosity: f64,
    formation_volume_factor: f64,
) -> f64 {
    core_physics::coning::meyer_gardner_critical_rate(
        oil_density,
        water_density,
        permeability,
        reservoir_thickness,
        well_completion_interval,
        oil_viscosity,
        formation_volume_factor,
    )
}

#[pyfunction]
#[pyo3(signature = (pattern_type, injection_rate, production_rate, mobility_ratio, oil_saturation_initial, oil_saturation_residual, pore_volumes_injected, permeability_variation=0.5, voidage_replacement_ratio=1.0))]
#[allow(clippy::too_many_arguments)]
fn waterflood_analysis<'py>(
    py: Python<'py>,
    pattern_type: &str,
    injection_rate: f64,
    production_rate: f64,
    mobility_ratio: f64,
    oil_saturation_initial: f64,
    oil_saturation_residual: f64,
    pore_volumes_injected: f64,
    permeability_variation: f64,
    voidage_replacement_ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out_flow = ressmith_flow::physics::analyze_waterflood(
        pattern_type,
        injection_rate,
        production_rate,
        mobility_ratio,
        oil_saturation_initial,
        oil_saturation_residual,
        pore_volumes_injected,
        permeability_variation,
        voidage_replacement_ratio,
    );
    let out = PyDict::new(py);
    out.set_item("sweep_efficiency", out_flow.areal_sweep_efficiency)?;
    out.set_item("displacement_efficiency", out_flow.displacement_efficiency)?;
    out.set_item(
        "vertical_sweep_efficiency",
        out_flow.vertical_sweep_efficiency,
    )?;
    out.set_item("recovery_efficiency", out_flow.recovery_efficiency)?;
    out.set_item("injection_efficiency", out_flow.injection_efficiency)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, permeability, porosity, total_compressibility, production_time, viscosity=1.0))]
#[allow(clippy::too_many_arguments)]
fn interference_analysis<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    permeability: f64,
    porosity: f64,
    total_compressibility: f64,
    production_time: f64,
    viscosity: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out_flow = ressmith_flow::physics::analyze_interference(
        lat1,
        lon1,
        lat2,
        lon2,
        permeability,
        porosity,
        total_compressibility,
        production_time,
        viscosity,
    );
    let out = PyDict::new(py);
    out.set_item("distance", out_flow.distance_ft)?;
    out.set_item("drainage_radius", out_flow.drainage_radius_ft)?;
    out.set_item("interference_factor", out_flow.interference_factor)?;
    out.set_item(
        "estimated_interference_percent",
        out_flow.estimated_interference_percent,
    )?;
    Ok(out)
}

#[pyfunction]
fn hydrostatic_pressure(true_vertical_depth: f64, mud_weight: f64) -> PyResult<f64> {
    core_physics::drilling::hydrostatic_pressure(true_vertical_depth, mud_weight)
        .map_err(value_error)
}

#[pyfunction]
fn original_oil_in_place(
    area: f64,
    net_pay: f64,
    porosity: f64,
    oil_saturation: f64,
    formation_volume_factor: f64,
) -> PyResult<f64> {
    core_physics::volumetrics::original_oil_in_place(
        area,
        net_pay,
        porosity,
        oil_saturation,
        formation_volume_factor,
    )
    .map_err(value_error)
}

#[pyfunction]
fn original_gas_in_place(
    area: f64,
    net_pay: f64,
    porosity: f64,
    gas_saturation: f64,
    formation_volume_factor: f64,
) -> PyResult<f64> {
    core_physics::volumetrics::original_gas_in_place(
        area,
        net_pay,
        porosity,
        gas_saturation,
        formation_volume_factor,
    )
    .map_err(value_error)
}

#[pyfunction]
#[pyo3(signature = (pit_gain, sidpp, mud_weight, tvd))]
fn kick_analysis_study<'py>(
    py: Python<'py>,
    pit_gain: f64,
    sidpp: f64,
    mud_weight: f64,
    tvd: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = ressmith_flow::physics::kick_analysis_study(pit_gain, sidpp, mud_weight, tvd);
    let d = PyDict::new(py);
    d.set_item("formation_pressure_psi", out.formation_pressure_psi)?;
    d.set_item("kick_intensity_ppg", out.kick_intensity_ppg)?;
    d.set_item("kill_mud_weight_ppg", out.kill_mud_weight_ppg)?;
    d.set_item("severity", out.severity)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (depth, mud_weight, overburden_gradient, water_depth=0.0))]
fn formation_pressure_study<'py>(
    py: Python<'py>,
    depth: f64,
    mud_weight: f64,
    overburden_gradient: f64,
    water_depth: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = ressmith_flow::physics::formation_pressure_study(
        depth,
        mud_weight,
        overburden_gradient,
        water_depth,
    );
    let d = PyDict::new(py);
    d.set_item("overburden_pressure_psi", out.overburden_pressure_psi)?;
    d.set_item("pore_pressure_psi", out.pore_pressure_psi)?;
    d.set_item("fracture_gradient_psi_ft", out.fracture_gradient_psi_ft)?;
    d.set_item("mud_weight_min_ppg", out.mud_weight_min_ppg)?;
    d.set_item("mud_weight_max_ppg", out.mud_weight_max_ppg)?;
    Ok(d)
}

#[pyfunction]
fn youngs_modulus(vp: f64, vs: f64, density: f64) -> f64 {
    core_physics::rock_mechanics::calculate_youngs_modulus(vp, vs, density)
}

#[pyfunction]
fn poissons_ratio(vp: f64, vs: f64) -> f64 {
    core_physics::rock_mechanics::calculate_poissons_ratio(vp, vs)
}

#[pyfunction]
#[pyo3(signature = (model, h, range_, sill, nugget=0.0))]
fn variogram(model: &str, h: f64, range_: f64, sill: f64, nugget: f64) -> f64 {
    core_physics::geostats::variogram_model(model, h, range_, sill, nugget)
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_decline_py, m)?)?;
    m.add_function(wrap_pyfunction!(predict_rates, m)?)?;
    m.add_function(wrap_pyfunction!(fit_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_eur, m)?)?;
    m.add_function(wrap_pyfunction!(npv, m)?)?;
    m.add_function(wrap_pyfunction!(irr, m)?)?;
    m.add_function(wrap_pyfunction!(economics, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch, m)?)?;
    m.add_function(wrap_pyfunction!(forecast_dates, m)?)?;
    m.add_function(wrap_pyfunction!(linear_ipr, m)?)?;
    m.add_function(wrap_pyfunction!(vogel_ipr, m)?)?;
    m.add_function(wrap_pyfunction!(pvt_properties, m)?)?;
    m.add_function(wrap_pyfunction!(oil_water_relative_permeability, m)?)?;
    m.add_function(wrap_pyfunction!(meyer_gardner_critical_rate, m)?)?;
    m.add_function(wrap_pyfunction!(waterflood_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(interference_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(hydrostatic_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(original_oil_in_place, m)?)?;
    m.add_function(wrap_pyfunction!(original_gas_in_place, m)?)?;
    m.add_function(wrap_pyfunction!(kick_analysis_study, m)?)?;
    m.add_function(wrap_pyfunction!(formation_pressure_study, m)?)?;
    m.add_function(wrap_pyfunction!(youngs_modulus, m)?)?;
    m.add_function(wrap_pyfunction!(poissons_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(variogram, m)?)?;
    Ok(())
}
