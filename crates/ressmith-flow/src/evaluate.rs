//! Forecast evaluation metrics (Python `workflows/evaluation.py`).

use serde::Serialize;

pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len() as f64;
    (y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p) * (t - p))
        .sum::<f64>()
        / n)
        .sqrt()
}

pub fn mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len() as f64;
    y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p).abs())
        .sum::<f64>()
        / n
}

/// Symmetric MAPE, in percent (Python convention: no zero-guard — a
/// zero/zero pair yields NaN, matching numpy).
pub fn smape(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len() as f64;
    y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (p - t).abs() / ((t.abs() + p.abs()) / 2.0))
        .sum::<f64>()
        / n
        * 100.0
}

/// MAPE in percent (Python convention: divides by y_true unguarded).
pub fn mape(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len() as f64;
    y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| ((t - p) / t).abs())
        .sum::<f64>()
        / n
        * 100.0
}

/// R² with the Python constant-series convention: ss_tot == 0 gives 1.0 on
/// a perfect match, else 0.0.
pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p) * (t - p))
        .sum();
    let ss_tot: f64 = y_true.iter().map(|t| (t - mean) * (t - mean)).sum();
    if ss_tot == 0.0 {
        return if ss_res == 0.0 { 1.0 } else { 0.0 };
    }
    1.0 - ss_res / ss_tot
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ForecastEvaluation {
    pub rmse: f64,
    pub mae: f64,
    pub smape: f64,
    pub mape: f64,
    pub r2: f64,
}

pub fn evaluate_forecast(y_true: &[f64], y_pred: &[f64]) -> ForecastEvaluation {
    ForecastEvaluation {
        rmse: rmse(y_true, y_pred),
        mae: mae(y_true, y_pred),
        smape: smape(y_true, y_pred),
        mape: mape(y_true, y_pred),
        r2: r2_score(y_true, y_pred),
    }
}
