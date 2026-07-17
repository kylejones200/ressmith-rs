//! Canonical column vocabulary and the 3-table output schema
//! (Python `workflows/schemas.py`).
//!
//! The Python codebase's `oil` vs `oil_bbl` inconsistency becomes one
//! declared alias table here.

use chrono::NaiveDate;
use ressmith_core::FitMethod;
use serde::{Deserialize, Serialize};

/// Column-name resolution for CSV input. Defaults are the canonical
/// contract (`well_id`, `date`, `oil`, `gas`, `water`); aliases cover
/// source-specific variants.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnAliases {
    pub well_id: Vec<String>,
    pub date: Vec<String>,
    pub oil: Vec<String>,
    pub gas: Vec<String>,
    pub water: Vec<String>,
}

impl Default for ColumnAliases {
    fn default() -> Self {
        Self {
            well_id: vec!["well_id".into(), "api".into(), "api_number".into()],
            date: vec!["date".into(), "prod_date".into(), "report_date".into()],
            oil: vec!["oil".into(), "oil_bbl".into(), "oil_rate".into()],
            gas: vec!["gas".into(), "gas_mcf".into(), "gas_rate".into()],
            water: vec!["water".into(), "water_bbl".into(), "water_rate".into()],
        }
    }
}

impl ColumnAliases {
    /// Index of the first matching header for a field, if any.
    pub fn resolve(&self, headers: &[String], field: &str) -> Option<usize> {
        let aliases = match field {
            "well_id" => &self.well_id,
            "date" => &self.date,
            "oil" => &self.oil,
            "gas" => &self.gas,
            "water" => &self.water,
            _ => return None,
        };
        for alias in aliases {
            if let Some(idx) = headers.iter().position(|h| h.eq_ignore_ascii_case(alias)) {
                return Some(idx);
            }
        }
        None
    }
}

/// `parameters` table row (Python `ProductionOutputSchema`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParamsRow {
    pub well_id: String,
    pub model: String,
    pub qi: Option<f64>,
    pub di: Option<f64>,
    pub b: Option<f64>,
    pub rmse: Option<f64>,
    pub mae: Option<f64>,
    pub mape: Option<f64>,
    pub r_squared: Option<f64>,
    pub eur: Option<f64>,
    pub fit_method: Option<FitMethod>,
    pub success: bool,
}

/// `forecasts` table row.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForecastRow {
    pub well_id: String,
    pub date: NaiveDate,
    pub oil_forecast: Option<f64>,
    pub gas_forecast: Option<f64>,
    pub water_forecast: Option<f64>,
}

/// `events` table row (per-well warnings/errors, never silently dropped).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventRow {
    pub well_id: String,
    pub event_type: String,
    pub event_message: String,
}

/// The standard 3-table batch output.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunOutput {
    pub parameters: Vec<ParamsRow>,
    pub forecasts: Vec<ForecastRow>,
    pub events: Vec<EventRow>,
}
