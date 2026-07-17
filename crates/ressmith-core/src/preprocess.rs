//! Preprocessing primitives, transliterated from
//! `ressmith/primitives/preprocessing.py`.
//!
//! Leakage rule kept from Python: smoothing defaults to a trailing window;
//! a centered window uses future data and must never feed a forecast.

use crate::error::CoreError;

/// Cumulative from rate by trapezoid: cum[i] = Σ 0.5·(q[j-1]+q[j])·Δt.
pub fn cum_from_rate(t_days: &[f64], rate: &[f64]) -> Result<Vec<f64>, CoreError> {
    if t_days.len() != rate.len() {
        return Err(CoreError::InvalidInput(
            "time and rate must have same length".into(),
        ));
    }
    let mut cum = vec![0.0; rate.len()];
    for i in 1..rate.len() {
        cum[i] = cum[i - 1] + 0.5 * (rate[i - 1] + rate[i]) * (t_days[i] - t_days[i - 1]);
    }
    Ok(cum)
}

/// Rate from cumulative by forward finite differences; rate[0] copies
/// rate[1] (Python convention).
pub fn rate_from_cum(t_days: &[f64], cumulative: &[f64]) -> Result<Vec<f64>, CoreError> {
    if t_days.len() != cumulative.len() {
        return Err(CoreError::InvalidInput(
            "time and cumulative must have same length".into(),
        ));
    }
    let n = cumulative.len();
    let mut rate = vec![0.0; n];
    for i in 1..n {
        rate[i] = (cumulative[i] - cumulative[i - 1]) / (t_days[i] - t_days[i - 1]);
    }
    if n > 1 {
        rate[0] = rate[1];
    }
    Ok(rate)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothMethod {
    Median,
    Mean,
}

/// Rolling smooth matching `pd.Series.rolling(window, center).median()/mean()`
/// with min_periods = window: positions without a full window are NaN.
///
/// `center = false` (the default everywhere in ressmith) is trailing-window
/// and leak-free; `center = true` uses future data — never use it upstream
/// of a fit or forecast.
pub fn smooth_rate(rate: &[f64], window: usize, method: SmoothMethod, center: bool) -> Vec<f64> {
    let n = rate.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || window > n {
        return out;
    }
    // pandas center=True shifts the trailing-window result left by
    // offset = (window - 1) / 2 (integer division): label i takes the
    // trailing window ending at i + offset.
    for (i, slot) in out.iter_mut().enumerate() {
        let (start, end) = if center {
            let offset = (window as i64 - 1) / 2;
            let end = i as i64 + offset + 1;
            (end - window as i64, end)
        } else {
            (i as i64 - window as i64 + 1, i as i64 + 1)
        };
        if start < 0 || end > n as i64 {
            continue;
        }
        let slice = &rate[start as usize..end as usize];
        *slot = match method {
            SmoothMethod::Mean => slice.iter().sum::<f64>() / window as f64,
            SmoothMethod::Median => median(slice),
        };
    }
    out
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}
