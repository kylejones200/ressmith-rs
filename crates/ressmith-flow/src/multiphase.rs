//! Multiphase forecasting via yield models (Python `workflows/multiphase.py`):
//! fit the primary phase with a decline model, derive associated phases
//! from fitted yield relationships.

use ressmith_core::types::{Forecast, Phase, PhaseMap};
use ressmith_core::yields::{fit_constant_yield, fit_declining_yield, YieldModel};
use ressmith_core::ModelKind;
use serde::Serialize;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::workflow::{fit_forecast, FitForecastOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldKind {
    Constant,
    Declining,
}

#[derive(Clone, Debug, Serialize)]
pub struct MultiphaseForecast {
    pub primary: Forecast,
    pub by_phase: PhaseMap<Vec<f64>>,
    pub yield_models: PhaseMap<YieldModel>,
}

/// Forecast the primary phase, then each associated phase through a yield
/// model fitted on history (constant = median ratio, declining =
/// exponential-decline ratio).
pub fn forecast_with_yields(
    frame: &WellFrame,
    primary: Phase,
    associated: &[Phase],
    kind: ModelKind,
    yield_kind: YieldKind,
    opts: &FitForecastOptions,
) -> Result<MultiphaseForecast, FlowError> {
    let opts = FitForecastOptions {
        phase: primary,
        ..opts.clone()
    };
    let fitted = fit_forecast(frame, kind, &opts)?;

    let primary_history = frame.rate(primary)?;
    let t_history = &frame.grid.offsets_days;
    let t_forecast = &fitted.forecast.grid.offsets_days;

    let mut by_phase: PhaseMap<Vec<f64>> = PhaseMap::default();
    let mut yield_models: PhaseMap<YieldModel> = PhaseMap::default();
    by_phase.set(primary, fitted.forecast.rate.clone());

    for &phase in associated {
        if phase == primary {
            continue;
        }
        let secondary_history = frame.rate(phase)?;
        let model = match yield_kind {
            YieldKind::Constant => fit_constant_yield(primary_history, secondary_history),
            YieldKind::Declining => {
                fit_declining_yield(t_history, primary_history, secondary_history)
            }
        };
        let secondary_forecast = model.secondary_rate(t_forecast, &fitted.forecast.rate);
        by_phase.set(phase, secondary_forecast);
        yield_models.set(phase, model);
    }

    Ok(MultiphaseForecast {
        primary: fitted.forecast,
        by_phase,
        yield_models,
    })
}
