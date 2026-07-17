//! Practical decline variants: linear decline and fixed terminal decline.
//!
//! Transliterated from `ressmith/primitives/variants.py` and the
//! `LinearDeclineModel` in `ressmith/primitives/models.py`.

use crate::error::CoreError;
use crate::models::arps;

/// q(t) = max(q0 - m*t, 0)
pub fn linear_rate(t: &[f64], q0: f64, m: f64) -> Vec<f64> {
    t.iter().map(|&ti| (q0 - m * ti).max(0.0)).collect()
}

/// Hyperbolic (exponential when b == 0) until `t_switch`, then exponential
/// at `di_terminal` from the switch rate. Note the boundary differs from the
/// switch model: here t <= t_switch stays on the initial decline (Python
/// `variants.py` uses `<=`, `switch.py` uses `<`).
pub fn fixed_terminal_decline_rate(
    t: &[f64],
    qi: f64,
    di: f64,
    b: f64,
    t_switch: f64,
    di_terminal: f64,
) -> Result<Vec<f64>, CoreError> {
    let initial_rate = |ti: f64| -> Result<f64, CoreError> {
        if b > 0.0 {
            Ok(arps::hyperbolic_rate(&[ti], qi, di, b, 0.0)?[0])
        } else {
            Ok(arps::exponential_rate(&[ti], qi, di, 0.0)[0])
        }
    };

    let (q_switch, t_switch) = if t_switch > 0.0 {
        (initial_rate(t_switch)?, t_switch)
    } else {
        (qi, 0.0)
    };

    let mut rates = Vec::with_capacity(t.len());
    for &ti in t {
        if ti <= t_switch {
            rates.push(initial_rate(ti)?);
        } else {
            rates.push(q_switch * (-di_terminal * (ti - t_switch)).exp());
        }
    }
    Ok(rates)
}

/// Least-squares linear fit q = q0 - m*t with the Python floors
/// (q0 >= 0.1, m >= 0). Mirrors `np.polyfit(t, q, 1)` via the closed form.
pub fn fit_linear(t: &[f64], q: &[f64]) -> Result<(f64, f64), CoreError> {
    let n = t.len();
    if n < 2 || q.len() != n {
        return Err(CoreError::InvalidInput(
            "linear fit needs at least 2 aligned points".into(),
        ));
    }
    let t_mean = t.iter().sum::<f64>() / n as f64;
    let q_mean = q.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut var = 0.0;
    for i in 0..n {
        cov += (t[i] - t_mean) * (q[i] - q_mean);
        var += (t[i] - t_mean) * (t[i] - t_mean);
    }
    if var == 0.0 {
        return Err(CoreError::InvalidInput(
            "linear fit needs non-degenerate time axis".into(),
        ));
    }
    let slope = cov / var;
    let intercept = q_mean - slope * t_mean;
    let q0 = intercept.max(0.1);
    let m = (-slope).max(0.0);
    Ok((q0, m))
}
