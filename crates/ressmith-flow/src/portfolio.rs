//! Portfolio analysis (Python `workflows/portfolio.py`).

use ressmith_core::econ::{evaluate_economics, EconSpec};
use ressmith_core::reserves::{eur_of_model, DEFAULT_ECON_LIMIT, DEFAULT_T_MAX};
use ressmith_core::types::Forecast;
use ressmith_core::ModelKind;
use serde::Serialize;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::workflow::{fit_forecast, FitForecastOptions};

#[derive(Clone, Debug, Serialize)]
pub struct WellAnalysis {
    pub well_id: String,
    pub eur: Option<f64>,
    pub npv: Option<f64>,
    pub irr: Option<f64>,
    pub r_squared: Option<f64>,
    pub success: bool,
    pub error: Option<String>,
}

/// Per-well fit + EUR (+ economics when a spec is given). Failed wells
/// become error rows; the portfolio never aborts (Python parity).
pub fn analyze_portfolio(
    wells: &[(String, WellFrame)],
    kind: ModelKind,
    opts: &FitForecastOptions,
    econ_spec: Option<&EconSpec>,
) -> Vec<WellAnalysis> {
    wells
        .iter()
        .map(
            |(well_id, frame)| match analyze_well(frame, kind, opts, econ_spec) {
                Ok(figures) => WellAnalysis {
                    well_id: well_id.clone(),
                    eur: figures.eur,
                    npv: figures.npv,
                    irr: figures.irr,
                    r_squared: Some(figures.r_squared),
                    success: true,
                    error: None,
                },
                Err(e) => WellAnalysis {
                    well_id: well_id.clone(),
                    eur: None,
                    npv: None,
                    irr: None,
                    r_squared: None,
                    success: false,
                    error: Some(e.to_string()),
                },
            },
        )
        .collect()
}

struct WellFigures {
    eur: Option<f64>,
    npv: Option<f64>,
    irr: Option<f64>,
    r_squared: f64,
}

fn analyze_well(
    frame: &WellFrame,
    kind: ModelKind,
    opts: &FitForecastOptions,
    econ_spec: Option<&EconSpec>,
) -> Result<WellFigures, FlowError> {
    let fitted = fit_forecast(frame, kind, opts)?;
    let eur = eur_of_model(&fitted.outcome.model, DEFAULT_T_MAX, DEFAULT_ECON_LIMIT);
    let (npv, irr) = match econ_spec {
        Some(spec) => {
            let econ = evaluate_economics(&fitted.forecast.rate, None, opts.phase, spec)?;
            (Some(econ.npv), econ.irr)
        }
        None => (None, None),
    };
    Ok(WellFigures {
        eur,
        npv,
        irr,
        r_squared: fitted.diagnostics.metrics.r_squared,
    })
}

/// Aggregate portfolio forecast: each well forecast over the same horizon
/// and frequency, summed period-by-period. Wells are period-aligned (period
/// k of every well sums together), not calendar-aligned — the grid of the
/// earliest-origin well is reported.
pub fn aggregate_portfolio_forecast(
    wells: &[(String, WellFrame)],
    kind: ModelKind,
    opts: &FitForecastOptions,
) -> Result<Forecast, FlowError> {
    if wells.is_empty() {
        return Err(FlowError::InvalidInput("empty portfolio".into()));
    }
    let mut total = vec![0.0; opts.horizon];
    let mut reference_grid = None;
    for (_, frame) in wells {
        let fitted = fit_forecast(frame, kind, opts)?;
        for (t, r) in total.iter_mut().zip(&fitted.forecast.rate) {
            *t += r;
        }
        let earlier = reference_grid
            .as_ref()
            .map(|g: &ressmith_core::types::TimeGrid| frame.grid.origin < g.origin)
            .unwrap_or(true);
        if earlier {
            reference_grid = Some(fitted.forecast.grid.clone());
        }
    }
    Ok(Forecast {
        grid: reference_grid.unwrap(),
        rate: total,
        model: None,
        phase: opts.phase,
        intervals: None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMetric {
    Npv,
    Eur,
    Irr,
    RSquared,
}

/// Rank successful wells by a metric, best first; wells missing the metric
/// sort last.
pub fn rank_wells(mut rows: Vec<WellAnalysis>, metric: RankMetric) -> Vec<WellAnalysis> {
    let key = |row: &WellAnalysis| -> Option<f64> {
        match metric {
            RankMetric::Npv => row.npv,
            RankMetric::Eur => row.eur,
            RankMetric::Irr => row.irr,
            RankMetric::RSquared => row.r_squared,
        }
    };
    rows.sort_by(|a, b| match (key(a), key(b)) {
        (Some(x), Some(y)) => y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    });
    rows
}
