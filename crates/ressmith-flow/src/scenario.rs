//! Scenario economics (Python `workflows/scenarios.py`): apply overrides to
//! a base EconSpec and re-evaluate the same forecast.

use ressmith_core::econ::{evaluate_economics, EconOutcome, EconSpec};
use ressmith_core::types::{Phase, PhaseMap};
use serde::{Deserialize, Serialize};

use crate::error::FlowError;

/// Overrides for one scenario; unset fields keep the base value.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EconOverride {
    pub prices: Option<PhaseMap<f64>>,
    pub opex: Option<f64>,
    pub capex: Option<f64>,
    pub discount_rate: Option<f64>,
    pub tax_rate: Option<Option<f64>>,
}

impl EconOverride {
    pub fn apply(&self, base: &EconSpec) -> EconSpec {
        EconSpec {
            prices: merge_prices(&base.prices, self.prices.as_ref()),
            opex: self.opex.unwrap_or(base.opex),
            capex: self.capex.unwrap_or(base.capex),
            discount_rate: self.discount_rate.unwrap_or(base.discount_rate),
            tax_rate: self.tax_rate.unwrap_or(base.tax_rate),
        }
    }
}

fn merge_prices(base: &PhaseMap<f64>, overrides: Option<&PhaseMap<f64>>) -> PhaseMap<f64> {
    let Some(overrides) = overrides else {
        return base.clone();
    };
    PhaseMap {
        oil: overrides.oil.or(base.oil),
        gas: overrides.gas.or(base.gas),
        water: overrides.water.or(base.water),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ScenarioResult {
    pub name: String,
    pub outcome: EconOutcome,
}

/// Evaluate the base spec plus each named override against one forecast.
pub fn evaluate_scenarios(
    rates: &[f64],
    by_phase: Option<&PhaseMap<Vec<f64>>>,
    primary_phase: Phase,
    base: &EconSpec,
    scenarios: &[(String, EconOverride)],
) -> Result<Vec<ScenarioResult>, FlowError> {
    scenarios
        .iter()
        .map(|(name, overrides)| {
            let spec = overrides.apply(base);
            let outcome = evaluate_economics(rates, by_phase, primary_phase, &spec)?;
            Ok(ScenarioResult {
                name: name.clone(),
                outcome,
            })
        })
        .collect()
}

/// Flat summary rows (name, npv, irr, payout) for reporting.
#[derive(Clone, Debug, Serialize)]
pub struct ScenarioSummaryRow {
    pub name: String,
    pub npv: f64,
    pub irr: Option<f64>,
    pub payout_period: Option<usize>,
}

pub fn scenario_summary(results: &[ScenarioResult]) -> Vec<ScenarioSummaryRow> {
    results
        .iter()
        .map(|r| ScenarioSummaryRow {
            name: r.name.clone(),
            npv: r.outcome.npv,
            irr: r.outcome.irr,
            payout_period: r.outcome.payout_period,
        })
        .collect()
}
