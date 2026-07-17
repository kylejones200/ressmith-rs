//! Ensemble combiners for aligned forecast rate vectors, transliterated
//! from `ressmith/primitives/ensemble.py`. Rust forecasts share one grid by
//! construction, so the pandas reindex path has no equivalent here.

use crate::error::CoreError;

/// Weighted average of aligned forecasts. `weights` are normalized to sum
/// to 1; None means equal weights.
pub fn weighted_ensemble(
    forecasts: &[Vec<f64>],
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, CoreError> {
    if forecasts.is_empty() {
        return Err(CoreError::InvalidInput(
            "At least one forecast required".into(),
        ));
    }
    let n = forecasts[0].len();
    if forecasts.iter().any(|f| f.len() != n) {
        return Err(CoreError::InvalidInput(
            "forecasts must share one grid".into(),
        ));
    }
    if forecasts.len() == 1 {
        return Ok(forecasts[0].clone());
    }
    let weights: Vec<f64> = match weights {
        None => vec![1.0 / forecasts.len() as f64; forecasts.len()],
        Some(w) => {
            if w.len() != forecasts.len() {
                return Err(CoreError::InvalidInput(
                    "Number of weights must match number of forecasts".into(),
                ));
            }
            let total: f64 = w.iter().sum();
            w.iter().map(|v| v / total).collect()
        }
    };
    let mut combined = vec![0.0; n];
    for (forecast, weight) in forecasts.iter().zip(&weights) {
        for (c, v) in combined.iter_mut().zip(forecast) {
            *c += weight * v;
        }
    }
    Ok(combined)
}

/// Per-step median across forecasts (numpy median: mean of the two middle
/// values for even counts).
pub fn median_ensemble(forecasts: &[Vec<f64>]) -> Result<Vec<f64>, CoreError> {
    if forecasts.is_empty() {
        return Err(CoreError::InvalidInput(
            "At least one forecast required".into(),
        ));
    }
    let n = forecasts[0].len();
    if forecasts.iter().any(|f| f.len() != n) {
        return Err(CoreError::InvalidInput(
            "forecasts must share one grid".into(),
        ));
    }
    if forecasts.len() == 1 {
        return Ok(forecasts[0].clone());
    }
    let mut combined = Vec::with_capacity(n);
    let mut column = vec![0.0; forecasts.len()];
    for j in 0..n {
        for (i, forecast) in forecasts.iter().enumerate() {
            column[i] = forecast[j];
        }
        column.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = column.len();
        combined.push(if m % 2 == 1 {
            column[m / 2]
        } else {
            0.5 * (column[m / 2 - 1] + column[m / 2])
        });
    }
    Ok(combined)
}

/// Confidence-weighted average: weight_i = max(0, r_squared_i) (None means
/// weight 1.0, like a missing metadata key); all-zero weights fall back to
/// equal weighting.
pub fn confidence_weighted_ensemble(
    forecasts: &[Vec<f64>],
    r_squared: &[Option<f64>],
) -> Result<Vec<f64>, CoreError> {
    let mut weights: Vec<f64> = r_squared
        .iter()
        .map(|r| r.map(|v| v.max(0.0)).unwrap_or(1.0))
        .collect();
    if weights.iter().sum::<f64>() == 0.0 {
        weights = vec![1.0 / forecasts.len() as f64; forecasts.len()];
    }
    weighted_ensemble(forecasts, Some(&weights))
}
