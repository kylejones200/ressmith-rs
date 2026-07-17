//! Domain types: time grids, series, phases.
//!
//! Kernel math sees only `&[f64]` day offsets; dates live at the edges via
//! `TimeGrid`.

pub mod phase;
pub mod time;

pub use phase::{Phase, PhaseMap};
pub use time::{Frequency, TimeGrid};

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Multi-phase production history on one time grid.
/// Replaces the Python `ProductionSeries` frozen dataclass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProductionSeries {
    pub grid: TimeGrid,
    pub oil: Vec<f64>,
    pub gas: Vec<f64>,
    pub water: Vec<f64>,
    pub choke: Option<Vec<f64>>,
    pub pressure: Option<Vec<f64>>,
}

impl ProductionSeries {
    pub fn validate(&self) -> Result<(), CoreError> {
        let n = self.grid.len();
        for (name, len) in [
            ("oil", self.oil.len()),
            ("gas", self.gas.len()),
            ("water", self.water.len()),
        ] {
            if len != n {
                return Err(CoreError::InvalidInput(format!(
                    "{name} has {len} points but the time grid has {n}"
                )));
            }
        }
        for (name, series) in [("choke", &self.choke), ("pressure", &self.pressure)] {
            if let Some(values) = series {
                if values.len() != n {
                    return Err(CoreError::InvalidInput(format!(
                        "{name} has {} points but the time grid has {n}",
                        values.len()
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn phase(&self, phase: Phase) -> &[f64] {
        match phase {
            Phase::Oil => &self.oil,
            Phase::Gas => &self.gas,
            Phase::Water => &self.water,
        }
    }
}

/// Single-phase rate history. Replaces the Python `RateSeries`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RateSeries {
    pub grid: TimeGrid,
    pub rate: Vec<f64>,
}

impl RateSeries {
    pub fn new(grid: TimeGrid, rate: Vec<f64>) -> Result<Self, CoreError> {
        if rate.len() != grid.len() {
            return Err(CoreError::InvalidInput(format!(
                "rate has {} points but the time grid has {}",
                rate.len(),
                grid.len()
            )));
        }
        Ok(Self { grid, rate })
    }
}

/// A forecast on a time grid, tied to the fitted model that produced it.
/// Replaces the Python `ForecastResult` (pd.Series + metadata dict).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Forecast {
    pub grid: TimeGrid,
    pub rate: Vec<f64>,
    /// The fitted model that produced this forecast; None for profiles
    /// with no single-model parameterization (segmented, ensembles).
    pub model: Option<crate::models::DeclineModel>,
    pub phase: Phase,
    pub intervals: Option<ForecastIntervals>,
}

/// Probabilistic bands (per-step quantiles).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForecastIntervals {
    pub p10: Vec<f64>,
    pub p50: Vec<f64>,
    pub p90: Vec<f64>,
}
