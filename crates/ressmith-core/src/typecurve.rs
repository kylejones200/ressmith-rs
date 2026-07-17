//! Type-curve generation, normalization, and matching, following
//! `ressmith/primitives/type_curves.py`.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::fit::bounds::Bound;
use crate::fit::nelder_mead::minimize;
use crate::models::arps;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TypeCurveMatch {
    pub qi: f64,
    pub di: f64,
    pub b: f64,
    /// RMSE of the matched curve against the valid observations.
    pub match_error: f64,
    /// Pearson correlation between observed and matched rates.
    pub correlation: f64,
    pub matched_curve: Vec<f64>,
}

/// Normalized ARPS type curve on a log grid (t in 10^-2 .. 10^2, 100 pts
/// when `time_normalized` is None).
pub fn generate_arps_type_curve(
    qi_normalized: f64,
    di_normalized: f64,
    b: f64,
    time_normalized: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let time: Vec<f64> = match time_normalized {
        Some(t) => t.to_vec(),
        None => logspace(-2.0, 2.0, 100),
    };
    let rate = arps::hyperbolic_rate(&time, qi_normalized, di_normalized, b, 0.0)?;
    Ok((time, rate))
}

/// Normalize production data: t_norm = t * di_ref, q_norm = q / qi_ref,
/// with qi_ref defaulting to max rate and di_ref estimated from the first
/// three points' log-decline.
pub fn normalize_production_data(
    time: &[f64],
    rate: &[f64],
    qi_ref: Option<f64>,
    di_ref: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>, f64, f64), CoreError> {
    let (time_valid, rate_valid) = valid_points(time, rate)?;

    let qi_ref = qi_ref.unwrap_or_else(|| rate_valid.iter().cloned().fold(f64::MIN, f64::max));
    let di_ref = di_ref.unwrap_or_else(|| estimate_early_decline(&time_valid, &rate_valid));

    let t_norm = time_valid.iter().map(|t| t * di_ref).collect();
    let q_norm = rate_valid.iter().map(|q| q / qi_ref).collect();
    Ok((t_norm, q_norm, qi_ref, di_ref))
}

/// Match production data to ARPS type curves: sweep `b_values` (default
/// 0.1..=1.0 by 0.1), optimize (qi, di) per b, keep the lowest SSE.
pub fn match_type_curve(
    time: &[f64],
    rate: &[f64],
    b_values: Option<&[f64]>,
) -> Result<TypeCurveMatch, CoreError> {
    let (time_valid, rate_valid) = valid_points(time, rate)?;

    let default_b = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    let b_values = b_values.unwrap_or(&default_b);

    let qi_guess = rate_valid.iter().cloned().fold(f64::MIN, f64::max);
    let di_guess = estimate_early_decline(&time_valid, &rate_valid);

    let mut best: Option<TypeCurveMatch> = None;
    let mut best_error = f64::INFINITY;
    for &b in b_values {
        let objective = |x: &[f64]| match arps::hyperbolic_rate(&time_valid, x[0], x[1], b, 0.0) {
            Ok(pred) => rate_valid
                .iter()
                .zip(&pred)
                .map(|(o, p)| (o - p) * (o - p))
                .sum(),
            Err(_) => f64::INFINITY,
        };
        let bounds = [
            Bound::new(0.1 * qi_guess, 10.0 * qi_guess),
            Bound::new(1e-5, 1.0),
        ];
        let result = minimize(objective, &[qi_guess, di_guess], &bounds, 400)?;
        if result.fx.is_finite() && result.fx < best_error {
            best_error = result.fx;
            let matched_curve =
                arps::hyperbolic_rate(&time_valid, result.x[0], result.x[1], b, 0.0)?;
            best = Some(TypeCurveMatch {
                qi: result.x[0],
                di: result.x[1],
                b,
                match_error: (best_error / rate_valid.len() as f64).sqrt(),
                correlation: pearson(&rate_valid, &matched_curve),
                matched_curve,
            });
        }
    }
    best.ok_or_else(|| CoreError::FitFailed("Type curve matching failed for all b-values".into()))
}

fn valid_points(time: &[f64], rate: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let mut tv = Vec::new();
    let mut qv = Vec::new();
    for i in 0..rate.len().min(time.len()) {
        if rate[i] > 0.0 && time[i] > 0.0 {
            tv.push(time[i]);
            qv.push(rate[i]);
        }
    }
    if tv.len() < 3 {
        return Err(CoreError::InvalidInput(
            "at least 3 valid points required for type curve analysis".into(),
        ));
    }
    Ok((tv, qv))
}

/// Mean log-decline over the first three valid points (Python fallback
/// 0.001 with fewer than 3 points is unreachable after valid_points).
fn estimate_early_decline(time: &[f64], rate: &[f64]) -> f64 {
    let k = time.len().min(3);
    let mut sum = 0.0;
    for i in 1..k {
        sum += (rate[i].ln() - rate[i - 1].ln()) / (time[i] - time[i - 1]);
    }
    -(sum / (k - 1) as f64)
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..x.len() {
        cov += (x[i] - mx) * (y[i] - my);
        vx += (x[i] - mx) * (x[i] - mx);
        vy += (y[i] - my) * (y[i] - my);
    }
    if vx == 0.0 || vy == 0.0 {
        return f64::NAN;
    }
    cov / (vx.sqrt() * vy.sqrt())
}

fn logspace(start_exp: f64, stop_exp: f64, num: usize) -> Vec<f64> {
    crate::fit::linspace::linspace(start_exp, stop_exp, num)
        .into_iter()
        .map(|e| 10f64.powf(e))
        .collect()
}
