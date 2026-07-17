//! Walk-forward backtesting (Python `workflows/backtesting.py`).
//!
//! ## Documented divergence from Python
//!
//! The Python version scores `forecast.yhat[:len(test)]` — model values on
//! a grid indexed from the TRAIN ORIGIN — against held-out observations,
//! i.e. it compares the model's early in-sample curve to later data. Here
//! the model is evaluated at the held-out rows' actual day offsets, which
//! is the meaningful out-of-sample test. Same slicing (leak-free), correct
//! time basis.

use ressmith_core::diagnostics::compute_diagnostics;
use ressmith_core::fit::fit_decline;
use ressmith_core::{ModelKind, RateModel};
use serde::Serialize;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::workflow::FitForecastOptions;

#[derive(Clone, Debug, Serialize)]
pub struct BacktestRow {
    pub cut_idx: usize,
    pub horizon: usize,
    pub rmse: f64,
    pub mae: f64,
    pub mape: f64,
    pub r_squared: f64,
    pub error: Option<String>,
}

/// Walk-forward backtest: refit on `data[..cut_idx]` at each step, score
/// out-of-sample predictions at the held-out timestamps. Failed fits become
/// NaN rows (Python parity).
pub fn walk_forward_backtest(
    frame: &WellFrame,
    kind: ModelKind,
    forecast_horizons: &[usize],
    min_train_size: usize,
    step_size: usize,
    opts: &FitForecastOptions,
) -> Result<Vec<BacktestRow>, FlowError> {
    if forecast_horizons.is_empty() {
        return Err(FlowError::InvalidInput(
            "forecast_horizons must be non-empty".into(),
        ));
    }
    if forecast_horizons.contains(&0) {
        return Err(FlowError::InvalidInput(
            "forecast_horizons must be positive integers".into(),
        ));
    }
    if min_train_size == 0 || step_size == 0 {
        return Err(FlowError::InvalidInput(
            "min_train_size and step_size must be positive integers".into(),
        ));
    }

    let rates = frame.rate(opts.phase)?;
    let t = &frame.grid.offsets_days;
    let n = rates.len();
    let max_horizon = *forecast_horizons.iter().max().unwrap();
    let mut rows = Vec::new();

    let max_cut = n.saturating_sub(max_horizon + 1);
    let mut cut_idx = min_train_size;
    while cut_idx < max_cut {
        for &horizon in forecast_horizons {
            let test_end = (cut_idx + horizon).min(n);
            if test_end >= n {
                continue;
            }
            let row = match backtest_step(frame, kind, cut_idx, test_end, t, rates, opts) {
                Ok((rmse, mae, mape, r_squared)) => BacktestRow {
                    cut_idx,
                    horizon,
                    rmse,
                    mae,
                    mape,
                    r_squared,
                    error: None,
                },
                Err(e) => BacktestRow {
                    cut_idx,
                    horizon,
                    rmse: f64::NAN,
                    mae: f64::NAN,
                    mape: f64::NAN,
                    r_squared: f64::NAN,
                    error: Some(e.to_string()),
                },
            };
            rows.push(row);
        }
        cut_idx += step_size;
    }
    Ok(rows)
}

fn backtest_step(
    frame: &WellFrame,
    kind: ModelKind,
    cut_idx: usize,
    test_end: usize,
    t: &[f64],
    rates: &[f64],
    opts: &FitForecastOptions,
) -> Result<(f64, f64, f64, f64), FlowError> {
    let train = frame.head(cut_idx);
    let train_rates = train.rate(opts.phase)?;
    let outcome = fit_decline(kind, &train.grid.offsets_days, train_rates, &opts.fit)?;

    // Out-of-sample: model evaluated at the held-out rows' own offsets
    // (train and test share the frame origin, so offsets carry over).
    let test_t = &t[cut_idx..test_end];
    let predicted = outcome.model.rate_at(test_t)?;
    let observed = &rates[cut_idx..test_end];
    let diag = compute_diagnostics(observed, &predicted)?;
    Ok((
        diag.metrics.rmse,
        diag.metrics.mae,
        diag.metrics.mape,
        diag.metrics.r_squared,
    ))
}
