//! Field-scale batch runner (Python `workflows/runner.py` + `BatchTask`):
//! rayon-parallel per-well processing with retries, per-well error capture,
//! JSON-lines checkpoints, and byte-stable input-order results.

use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use rayon::prelude::*;
use ressmith_core::diagnostics::FitDiagnostics;
use ressmith_core::reserves::{eur_of_model, DEFAULT_ECON_LIMIT, DEFAULT_T_MAX};
use ressmith_core::uncertainty::params_of;
use ressmith_core::{ModelKind, RateModel};
use serde::Serialize;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::schema::{EventRow, ForecastRow, ParamsRow, RunOutput};
use crate::workflow::{fit_forecast, FitForecast, FitForecastOptions};

#[derive(Clone, Debug)]
pub struct RunnerConfig {
    pub chunk_size: usize,
    pub max_retries: u32,
    /// Directory for per-chunk JSON-lines checkpoints (None = no checkpoints).
    pub checkpoint_dir: Option<PathBuf>,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            chunk_size: 256,
            max_retries: 1,
            checkpoint_dir: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WellOutcome {
    pub well_id: String,
    pub attempts: u32,
    #[serde(skip)]
    pub result: Result<FitForecast, String>,
}

/// Run the fit→forecast pipeline over a set of wells in parallel. Results
/// return in INPUT ORDER regardless of completion order, so batch output is
/// deterministic. A well that fails after retries becomes an error outcome;
/// the batch never aborts.
pub fn run_field(
    wells: &[(String, WellFrame)],
    kind: ModelKind,
    opts: &FitForecastOptions,
    cfg: &RunnerConfig,
) -> Result<Vec<WellOutcome>, FlowError> {
    let mut outcomes: Vec<WellOutcome> = Vec::with_capacity(wells.len());
    for (chunk_no, chunk) in wells.chunks(cfg.chunk_size.max(1)).enumerate() {
        let chunk_outcomes: Vec<WellOutcome> = chunk
            .par_iter()
            .map(|(well_id, frame)| process_well(well_id, frame, kind, opts, cfg.max_retries))
            .collect();
        if let Some(dir) = &cfg.checkpoint_dir {
            write_checkpoint(dir, chunk_no, &chunk_outcomes)?;
        }
        outcomes.extend(chunk_outcomes);
    }
    Ok(outcomes)
}

fn process_well(
    well_id: &str,
    frame: &WellFrame,
    kind: ModelKind,
    opts: &FitForecastOptions,
    max_retries: u32,
) -> WellOutcome {
    let mut attempts = 0;
    let mut last_error = String::new();
    while attempts <= max_retries {
        attempts += 1;
        let attempt = catch_unwind(AssertUnwindSafe(|| fit_forecast(frame, kind, opts)));
        match attempt {
            Ok(Ok(fitted)) => {
                return WellOutcome {
                    well_id: well_id.to_string(),
                    attempts,
                    result: Ok(fitted),
                }
            }
            Ok(Err(e)) => last_error = e.to_string(),
            Err(panic) => {
                last_error = panic
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic in well processing".to_string());
            }
        }
    }
    WellOutcome {
        well_id: well_id.to_string(),
        attempts,
        result: Err(last_error),
    }
}

fn write_checkpoint(
    dir: &PathBuf,
    chunk_no: usize,
    outcomes: &[WellOutcome],
) -> Result<(), FlowError> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("chunk_{chunk_no:05}.jsonl"));
    let mut file = std::fs::File::create(path)?;
    for outcome in outcomes {
        let line = serde_json::json!({
            "well_id": outcome.well_id,
            "attempts": outcome.attempts,
            "success": outcome.result.is_ok(),
            "error": outcome.result.as_ref().err(),
        });
        writeln!(file, "{line}")?;
    }
    Ok(())
}

/// Fold runner outcomes into the standard 3-table output.
pub fn collect_run_output(outcomes: &[WellOutcome]) -> RunOutput {
    let mut output = RunOutput::default();
    for outcome in outcomes {
        match &outcome.result {
            Ok(fitted) => {
                let params: std::collections::HashMap<&str, f64> =
                    params_of(&fitted.outcome.model).into_iter().collect();
                let diag: &FitDiagnostics = &fitted.diagnostics;
                output.parameters.push(ParamsRow {
                    well_id: outcome.well_id.clone(),
                    model: fitted.outcome.model.kind().name().to_string(),
                    qi: params.get("qi").copied(),
                    di: params.get("di").copied(),
                    b: params.get("b").copied(),
                    rmse: Some(diag.metrics.rmse),
                    mae: Some(diag.metrics.mae),
                    mape: Some(diag.metrics.mape),
                    r_squared: Some(diag.metrics.r_squared),
                    eur: eur_of_model(&fitted.outcome.model, DEFAULT_T_MAX, DEFAULT_ECON_LIMIT),
                    fit_method: Some(fitted.outcome.method),
                    success: true,
                });
                let dates = fitted.forecast.grid.dates();
                for (date, rate) in dates.iter().zip(&fitted.forecast.rate) {
                    output.forecasts.push(ForecastRow {
                        well_id: outcome.well_id.clone(),
                        date: *date,
                        oil_forecast: (fitted.forecast.phase == ressmith_core::types::Phase::Oil)
                            .then_some(*rate),
                        gas_forecast: (fitted.forecast.phase == ressmith_core::types::Phase::Gas)
                            .then_some(*rate),
                        water_forecast: (fitted.forecast.phase
                            == ressmith_core::types::Phase::Water)
                            .then_some(*rate),
                    });
                }
                for warning in &fitted.outcome.warnings {
                    output.events.push(EventRow {
                        well_id: outcome.well_id.clone(),
                        event_type: "fit_warning".into(),
                        event_message: warning.clone(),
                    });
                }
                for warning in &diag.warnings {
                    output.events.push(EventRow {
                        well_id: outcome.well_id.clone(),
                        event_type: "quality_warning".into(),
                        event_message: warning.clone(),
                    });
                }
            }
            Err(message) => {
                output.parameters.push(ParamsRow {
                    well_id: outcome.well_id.clone(),
                    model: String::new(),
                    qi: None,
                    di: None,
                    b: None,
                    rmse: None,
                    mae: None,
                    mape: None,
                    r_squared: None,
                    eur: None,
                    fit_method: None,
                    success: false,
                });
                output.events.push(EventRow {
                    well_id: outcome.well_id.clone(),
                    event_type: "error".into(),
                    event_message: message.clone(),
                });
            }
        }
    }
    output
}
