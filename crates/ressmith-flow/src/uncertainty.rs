//! Probabilistic forecasting workflow (Python `workflows/uncertainty.py`).

use std::collections::HashMap;

use ressmith_core::types::{Forecast, ForecastIntervals};
use ressmith_core::uncertainty::{monte_carlo_forecast, ParamUncertainty};
use ressmith_core::ModelKind;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::workflow::{fit_forecast, FitForecastOptions};

/// Fit, then Monte-Carlo the fitted parameters. The returned forecast rate
/// is the P50 path with P10/P90 intervals attached.
pub fn probabilistic_forecast(
    frame: &WellFrame,
    kind: ModelKind,
    opts: &FitForecastOptions,
    n_samples: usize,
    param_uncertainty: Option<&HashMap<String, ParamUncertainty>>,
    seed: u64,
) -> Result<Forecast, FlowError> {
    let fitted = fit_forecast(frame, kind, opts)?;
    let mc = monte_carlo_forecast(
        &fitted.outcome.model,
        &fitted.forecast.grid.offsets_days,
        n_samples,
        param_uncertainty,
        seed,
    )?;
    Ok(Forecast {
        grid: fitted.forecast.grid,
        rate: mc.p50.clone(),
        model: Some(fitted.outcome.model),
        phase: opts.phase,
        intervals: Some(ForecastIntervals {
            p10: mc.p10,
            p50: mc.p50,
            p90: mc.p90,
        }),
    })
}
