//! Advanced (unconventional) decline closed forms: power-law, Duong,
//! stretched exponential.
//!
//! Transliterated from `ressmith/primitives/advanced_decline.py`. The
//! clamps (power-law n floor 1e-6, Duong dt floor 1e-6 and m clamp
//! [0.001, 0.999]) are part of the parity contract.

/// q(t) = qi * (1 + n*di*max(dt, 0))^(-1/n), n floored at 1e-6.
pub fn power_law_rate(t: &[f64], qi: f64, di: f64, n: f64, t0: f64) -> Vec<f64> {
    let n_safe = n.max(1e-6);
    t.iter()
        .map(|&ti| {
            let dt = (ti - t0).max(0.0);
            qi * (1.0 + n_safe * di * dt).powf(-1.0 / n_safe)
        })
        .collect()
}

/// q(t) = qi * dt^(-m) * exp(a * (dt^(1-m) - 1) / (1-m)), dt floored at
/// 1e-6, m clamped to [0.001, 0.999].
pub fn duong_rate(t: &[f64], qi: f64, a: f64, m: f64, t0: f64) -> Vec<f64> {
    // Not f64::clamp: min-then-max maps a NaN m to 0.999 exactly like the
    // Python `max(min(m, 0.999), 0.001)`; clamp would propagate NaN.
    #[allow(clippy::manual_clamp)]
    let m_safe = m.min(0.999).max(0.001);
    t.iter()
        .map(|&ti| {
            let dt = (ti - t0).max(1e-6);
            let t_power = dt.powf(1.0 - m_safe);
            let exp_term = (a * (t_power - 1.0) / (1.0 - m_safe)).exp();
            let power_term = dt.powf(-m_safe);
            qi * power_term * exp_term
        })
        .collect()
}

/// q(t) = qi * exp(-(max(dt, 0) / tau)^beta)
pub fn stretched_exponential_rate(t: &[f64], qi: f64, tau: f64, beta: f64, t0: f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| {
            let dt = (ti - t0).max(0.0);
            qi * (-(dt / tau).powf(beta)).exp()
        })
        .collect()
}
