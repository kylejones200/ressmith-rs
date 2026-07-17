//! Core workflows: fit → forecast → economics, model comparison, EUR
//! estimation, segmented fits. Mirrors `ressmith/workflows/core.py` and
//! `analysis.py` with typed signatures instead of `**kwargs`.
//!
//! ## Documented divergence from Python
//!
//! Python forecasts index from the fit origin (`_start_date`) and its
//! `compare_models`/`walk_forward_backtest` score the model's *early
//! in-sample curve* against later observations — a time-basis bug. Here
//! in-sample diagnostics evaluate the model at the history's actual day
//! offsets, and the backtest (see `backtest.rs`) evaluates predictions at
//! the held-out rows' timestamps.

use ressmith_core::diagnostics::{compute_diagnostics, FitDiagnostics};
use ressmith_core::econ::{evaluate_economics as econ_evaluate, EconOutcome, EconSpec};
use ressmith_core::fit::{fit_decline, ArpsKind, FitOptions};
use ressmith_core::reserves::{eur_of_model, DEFAULT_ECON_LIMIT, DEFAULT_T_MAX};
use ressmith_core::segmented::{check_continuity, fit_segment, Segment, SegmentedDecline};
use ressmith_core::types::{Forecast, Frequency, Phase};
use ressmith_core::uncertainty::params_of;
use ressmith_core::{FitOutcome, ModelKind, RateModel};
use serde::Serialize;

use crate::error::FlowError;
use crate::frame::WellFrame;

#[derive(Clone, Debug)]
pub struct FitForecastOptions {
    pub horizon: usize,
    pub frequency: Frequency,
    pub phase: Phase,
    pub fit: FitOptions,
}

impl Default for FitForecastOptions {
    fn default() -> Self {
        Self {
            horizon: 24,
            frequency: Frequency::Daily,
            phase: Phase::Oil,
            fit: FitOptions::default(),
        }
    }
}

/// Fit result bundle: the fitted model + forecast + in-sample diagnostics.
#[derive(Clone, Debug, Serialize)]
pub struct FitForecast {
    pub outcome: FitOutcome,
    pub forecast: Forecast,
    pub diagnostics: FitDiagnostics,
}

/// Fit a decline model and forecast `horizon` periods at `frequency`,
/// indexed from the history origin (Python parity).
pub fn fit_forecast(
    frame: &WellFrame,
    kind: ModelKind,
    opts: &FitForecastOptions,
) -> Result<FitForecast, FlowError> {
    if opts.horizon == 0 {
        return Err(FlowError::InvalidInput(
            "horizon must be a positive integer".into(),
        ));
    }
    frame.validate()?;
    let rates = frame.rate(opts.phase)?;
    let t = &frame.grid.offsets_days;

    let outcome = fit_decline(kind, t, rates, &opts.fit)?;

    let forecast_grid = frame.grid.forecast_grid(opts.horizon, opts.frequency)?;
    let yhat = outcome.model.rate_at(&forecast_grid.offsets_days)?;

    let in_sample = outcome.model.rate_at(t)?;
    let diagnostics = compute_diagnostics(rates, &in_sample)?;

    Ok(FitForecast {
        forecast: Forecast {
            grid: forecast_grid,
            rate: yhat,
            model: Some(outcome.model),
            phase: opts.phase,
            intervals: None,
        },
        outcome,
        diagnostics,
    })
}

/// Fit + forecast + optional economics (Python `full_run`).
pub fn full_run(
    frame: &WellFrame,
    kind: ModelKind,
    opts: &FitForecastOptions,
    econ_spec: Option<&EconSpec>,
) -> Result<(FitForecast, Option<EconOutcome>), FlowError> {
    let fitted = fit_forecast(frame, kind, opts)?;
    let econ = match econ_spec {
        Some(spec) => Some(econ_evaluate(
            &fitted.forecast.rate,
            None,
            opts.phase,
            spec,
        )?),
        None => None,
    };
    Ok((fitted, econ))
}

/// One row of a model-comparison table.
#[derive(Clone, Debug, Serialize)]
pub struct ModelComparison {
    pub model: ModelKind,
    pub rmse: f64,
    pub mae: f64,
    pub mape: f64,
    pub r_squared: f64,
    pub eur: Option<f64>,
    pub params: Vec<(String, f64)>,
    pub error: Option<String>,
}

/// Compare models on one well: in-sample diagnostics (evaluated at the
/// history's own timestamps) + EUR. Failed fits become error rows instead
/// of aborting the comparison (Python parity).
pub fn compare_models(
    frame: &WellFrame,
    kinds: &[ModelKind],
    opts: &FitForecastOptions,
) -> Vec<ModelComparison> {
    kinds
        .iter()
        .map(|&kind| match fit_forecast(frame, kind, opts) {
            Ok(fitted) => ModelComparison {
                model: kind,
                rmse: fitted.diagnostics.metrics.rmse,
                mae: fitted.diagnostics.metrics.mae,
                mape: fitted.diagnostics.metrics.mape,
                r_squared: fitted.diagnostics.metrics.r_squared,
                eur: eur_of_model(&fitted.outcome.model, DEFAULT_T_MAX, DEFAULT_ECON_LIMIT),
                params: params_of(&fitted.outcome.model)
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
                error: None,
            },
            Err(e) => ModelComparison {
                model: kind,
                rmse: f64::NAN,
                mae: f64::NAN,
                mape: f64::NAN,
                r_squared: f64::NAN,
                eur: None,
                params: Vec::new(),
                error: Some(e.to_string()),
            },
        })
        .collect()
}

#[derive(Clone, Debug, Serialize)]
pub struct EurEstimate {
    pub eur: f64,
    pub model: ModelKind,
    pub phase: Phase,
    pub t_max: f64,
    pub econ_limit: f64,
    pub params: Vec<(String, f64)>,
}

/// Estimate EUR from production data (Python `estimate_eur`: fit, then the
/// analytic EUR; a model with no closed form yields 0.0 with the Python
/// warning semantics).
pub fn estimate_eur(
    frame: &WellFrame,
    kind: ModelKind,
    phase: Phase,
    t_max: f64,
    econ_limit: f64,
    fit_opts: &FitOptions,
) -> Result<EurEstimate, FlowError> {
    let opts = FitForecastOptions {
        phase,
        fit: fit_opts.clone(),
        ..FitForecastOptions::default()
    };
    let fitted = fit_forecast(frame, kind, &opts)?;
    let eur = eur_of_model(&fitted.outcome.model, t_max, econ_limit).unwrap_or(0.0);
    Ok(EurEstimate {
        eur,
        model: kind,
        phase,
        t_max,
        econ_limit,
        params: params_of(&fitted.outcome.model)
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    })
}

/// Segment window in day offsets from the frame origin.
#[derive(Clone, Copy, Debug)]
pub struct SegmentWindow {
    pub start_day: f64,
    pub end_day: f64,
    pub kind: ArpsKind,
}

/// Fit a segmented decline (Python `fit_segmented_forecast`): each window
/// fitted independently (>= 3 points), optional 1% continuity check at the
/// boundaries, forecast from the model over `horizon` periods.
pub fn fit_segmented_forecast(
    frame: &WellFrame,
    windows: &[SegmentWindow],
    opts: &FitForecastOptions,
    enforce_continuity: bool,
) -> Result<(Forecast, SegmentedDecline), FlowError> {
    if windows.is_empty() {
        return Err(FlowError::InvalidInput(
            "at least one segment window required".into(),
        ));
    }
    let rates = frame.rate(opts.phase)?;
    let t = &frame.grid.offsets_days;

    let mut segments: Vec<Segment> = Vec::with_capacity(windows.len());
    for window in windows {
        let mut t_local = Vec::new();
        let mut q_local = Vec::new();
        for (ti, qi) in t.iter().zip(rates) {
            if *ti >= window.start_day && *ti < window.end_day {
                t_local.push(ti - window.start_day);
                q_local.push(*qi);
            }
        }
        segments.push(fit_segment(
            &t_local,
            &q_local,
            window.kind,
            window.start_day,
            window.end_day,
            &opts.fit,
        )?);
    }

    let mut continuity_errors = Vec::new();
    if enforce_continuity {
        for pair in segments.windows(2) {
            if let Err(message) = check_continuity(&pair[0], &pair[1], pair[1].t_start, 0.01) {
                continuity_errors.push(message);
            }
        }
    }

    let segmented = SegmentedDecline {
        segments,
        continuity_errors,
    };
    let forecast_grid = frame.grid.forecast_grid(opts.horizon, opts.frequency)?;
    let rate = segmented.rate_at(&forecast_grid.offsets_days)?;
    Ok((
        Forecast {
            grid: forecast_grid,
            rate,
            // Segmented profiles have no single-model parameterization; the
            // segments travel in the SegmentedDecline return value.
            model: None,
            phase: opts.phase,
            intervals: None,
        },
        segmented,
    ))
}
