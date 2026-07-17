//! Well production frame: the flow-level replacement for the pandas
//! DataFrame contract (datetime index + oil/gas/water columns).

use chrono::NaiveDate;
use ressmith_core::types::{Phase, TimeGrid};
use serde::{Deserialize, Serialize};

use crate::error::FlowError;

/// One well's production history. Dates strictly increasing; any subset of
/// phases may be present.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WellFrame {
    pub grid: TimeGrid,
    pub oil: Option<Vec<f64>>,
    pub gas: Option<Vec<f64>>,
    pub water: Option<Vec<f64>>,
}

impl WellFrame {
    pub fn new(
        dates: &[NaiveDate],
        oil: Option<Vec<f64>>,
        gas: Option<Vec<f64>>,
        water: Option<Vec<f64>>,
    ) -> Result<Self, FlowError> {
        let grid = TimeGrid::from_dates(dates)?;
        let frame = Self {
            grid,
            oil,
            gas,
            water,
        };
        frame.validate()?;
        Ok(frame)
    }

    pub fn validate(&self) -> Result<(), FlowError> {
        let n = self.grid.len();
        if n == 0 {
            return Err(FlowError::InvalidInput("data must be non-empty".into()));
        }
        for (name, series) in [
            ("oil", &self.oil),
            ("gas", &self.gas),
            ("water", &self.water),
        ] {
            if let Some(values) = series {
                if values.len() != n {
                    return Err(FlowError::InvalidInput(format!(
                        "{name} has {} rows but the date index has {n}",
                        values.len()
                    )));
                }
                if values.iter().any(|v| *v < 0.0) {
                    return Err(FlowError::InvalidInput(format!(
                        "{name} contains negative rates"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.grid.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grid.is_empty()
    }

    /// The rate series for a phase; errors when the phase column is absent
    /// (mirrors the Python "Phase column not found" ValueError).
    pub fn rate(&self, phase: Phase) -> Result<&[f64], FlowError> {
        let series = match phase {
            Phase::Oil => &self.oil,
            Phase::Gas => &self.gas,
            Phase::Water => &self.water,
        };
        series.as_deref().ok_or_else(|| {
            FlowError::InvalidInput(format!("Phase column '{}' not found", phase.name()))
        })
    }

    /// A copy truncated to the first `n` rows (walk-forward training slices).
    pub fn head(&self, n: usize) -> Self {
        let take = n.min(self.len());
        let truncate = |s: &Option<Vec<f64>>| s.as_ref().map(|v| v[..take].to_vec());
        Self {
            grid: TimeGrid {
                origin: self.grid.origin,
                offsets_days: self.grid.offsets_days[..take].to_vec(),
            },
            oil: truncate(&self.oil),
            gas: truncate(&self.gas),
            water: truncate(&self.water),
        }
    }
}
