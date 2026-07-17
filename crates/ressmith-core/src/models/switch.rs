//! Hyperbolic-to-exponential switch model.
//!
//! Transliterated from `ressmith/primitives/switch.py`: hyperbolic (or
//! exponential when b == 0) before `t_switch`, then exponential at
//! `di_exp` from the rate evaluated at the switch (continuity by
//! construction).

use crate::error::CoreError;
use crate::models::arps;

pub fn hyperbolic_to_exponential_rate(
    t: &[f64],
    qi: f64,
    di: f64,
    b: f64,
    t_switch: f64,
    di_exp: f64,
) -> Result<Vec<f64>, CoreError> {
    let rate_at = |ti: f64| -> Result<f64, CoreError> {
        if b == 0.0 {
            Ok(arps::exponential_rate(&[ti], qi, di, 0.0)[0])
        } else {
            Ok(arps::hyperbolic_rate(&[ti], qi, di, b, 0.0)?[0])
        }
    };

    let q_switch = rate_at(t_switch)?;
    let mut q = Vec::with_capacity(t.len());
    for &ti in t {
        if ti < t_switch {
            q.push(rate_at(ti)?);
        } else {
            q.push(arps::exponential_rate(&[ti - t_switch], q_switch, di_exp, 0.0)[0]);
        }
    }
    Ok(q)
}
