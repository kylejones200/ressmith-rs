//! Arps decline closed forms.
//!
//! Transliterated from `ressmith/primitives/decline.py`. The b-routing
//! thresholds (1e-6 around 0 and 1) are part of the parity contract.

use crate::error::CoreError;

/// b values within this distance of 0 route to exponential; within it of 1, to harmonic.
pub const B_ROUTING_EPS: f64 = 1e-6;

/// q(t) = qi * exp(-di * (t - t0))
pub fn exponential_rate(t: &[f64], qi: f64, di: f64, t0: f64) -> Vec<f64> {
    t.iter().map(|&ti| qi * (-di * (ti - t0)).exp()).collect()
}

/// q(t) = qi / (1 + b*di*(t - t0))^(1/b), routing to exponential/harmonic near b=0/1.
pub fn hyperbolic_rate(
    t: &[f64],
    qi: f64,
    di: f64,
    b: f64,
    t0: f64,
) -> Result<Vec<f64>, CoreError> {
    if b <= 0.0 || b > 1.0 {
        return Err(CoreError::InvalidParameter(
            "b-factor must be between 0 and 1".into(),
        ));
    }
    if b.abs() < B_ROUTING_EPS {
        return Ok(exponential_rate(t, qi, di, t0));
    }
    if (b - 1.0).abs() < B_ROUTING_EPS {
        return Ok(harmonic_rate(t, qi, di, t0));
    }
    Ok(t.iter()
        .map(|&ti| qi / (1.0 + b * di * (ti - t0)).powf(1.0 / b))
        .collect())
}

/// q(t) = qi / (1 + di * (t - t0))
pub fn harmonic_rate(t: &[f64], qi: f64, di: f64, t0: f64) -> Vec<f64> {
    t.iter().map(|&ti| qi / (1.0 + di * (ti - t0))).collect()
}

/// Np(t) = (qi/di) * (1 - exp(-di * dt))
pub fn exponential_cum(t: &[f64], qi: f64, di: f64, t0: f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| (qi / di) * (1.0 - (-di * (ti - t0)).exp()))
        .collect()
}

/// General hyperbolic cumulative with the same b-routing as the rate form.
pub fn hyperbolic_cum(t: &[f64], qi: f64, di: f64, b: f64, t0: f64) -> Result<Vec<f64>, CoreError> {
    if b <= 0.0 || b > 1.0 {
        return Err(CoreError::InvalidParameter(
            "b-factor must be between 0 and 1".into(),
        ));
    }
    if b.abs() < B_ROUTING_EPS {
        return Ok(exponential_cum(t, qi, di, t0));
    }
    if (b - 1.0).abs() < B_ROUTING_EPS {
        return Ok(harmonic_cum(t, qi, di, t0));
    }
    Ok(t.iter()
        .map(|&ti| {
            let dt = ti - t0;
            (qi / (di * (1.0 - b))) * (1.0 - (1.0 + b * di * dt).powf((b - 1.0) / b))
        })
        .collect())
}

/// Np(t) = (qi/di) * ln(1 + di * dt)
pub fn harmonic_cum(t: &[f64], qi: f64, di: f64, t0: f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| (qi / di) * (1.0 + di * (ti - t0)).ln())
        .collect()
}
