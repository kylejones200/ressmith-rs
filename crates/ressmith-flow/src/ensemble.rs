//! Ensemble forecasting workflow (Python `workflows/ensemble.py`).

use ressmith_core::ensemble::{confidence_weighted_ensemble, median_ensemble, weighted_ensemble};
use ressmith_core::types::Forecast;
use ressmith_core::ModelKind;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::workflow::{fit_forecast, FitForecastOptions};

#[derive(Clone, Debug, PartialEq)]
pub enum EnsembleMethod {
    /// Weighted average; None = equal weights.
    Weighted(Option<Vec<f64>>),
    /// Per-step median (robust to outlier models).
    Median,
    /// Weights from in-sample R² (max(0, r²), all-zero falls back to equal).
    Confidence,
}

/// Fit each model and combine the forecasts on one grid.
pub fn ensemble_forecast(
    frame: &WellFrame,
    kinds: &[ModelKind],
    method: EnsembleMethod,
    opts: &FitForecastOptions,
) -> Result<Forecast, FlowError> {
    if kinds.is_empty() {
        return Err(FlowError::InvalidInput(
            "at least one model required".into(),
        ));
    }
    let fitted: Vec<_> = kinds
        .iter()
        .map(|&kind| fit_forecast(frame, kind, opts))
        .collect::<Result<_, _>>()?;

    let rates: Vec<Vec<f64>> = fitted.iter().map(|f| f.forecast.rate.clone()).collect();
    let combined = match &method {
        EnsembleMethod::Weighted(weights) => weighted_ensemble(&rates, weights.as_deref())?,
        EnsembleMethod::Median => median_ensemble(&rates)?,
        EnsembleMethod::Confidence => {
            let r_squared: Vec<Option<f64>> = fitted
                .iter()
                .map(|f| Some(f.diagnostics.metrics.r_squared))
                .collect();
            confidence_weighted_ensemble(&rates, &r_squared)?
        }
    };

    Ok(Forecast {
        grid: fitted[0].forecast.grid.clone(),
        rate: combined,
        // An ensemble is not parameterized by any single decline model.
        model: None,
        phase: opts.phase,
        intervals: None,
    })
}
