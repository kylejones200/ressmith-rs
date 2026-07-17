//! Ramp-aware initial guesses, transliterated from
//! `ressmith/primitives/fitting_utils.py`.

pub struct ArpsGuess {
    pub qi: f64,
    pub di: f64,
    pub b: f64,
}

fn valid_points(t: &[f64], q: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut tv = Vec::new();
    let mut qv = Vec::new();
    for i in 0..q.len() {
        if q[i] > 0.0 {
            tv.push(t[i]);
            qv.push(q[i]);
        }
    }
    (tv, qv)
}

/// Ramp-aware qi: max rate over the first max(3, 30% of points) valid samples.
fn ramp_aware_qi(qv: &[f64]) -> f64 {
    let first_period = qv.len().min(3.max((qv.len() as f64 * 0.3) as usize));
    qv[..first_period].iter().cloned().fold(f64::MIN, f64::max)
}

pub fn initial_guess_exponential(t: &[f64], q: &[f64]) -> ArpsGuess {
    let (tv, qv) = valid_points(t, q);
    if qv.is_empty() {
        return ArpsGuess {
            qi: 1.0,
            di: 0.01,
            b: 0.0,
        };
    }
    let qi = ramp_aware_qi(&qv);
    let di = if qv.len() >= 2 {
        let q0 = qv[0];
        let q_last = qv[qv.len() - 1];
        let t_span = tv[tv.len() - 1] - tv[0];
        if t_span > 0.0 && q_last > 0.0 && q0 > 0.0 {
            (-(q_last / q0).ln() / t_span).clamp(0.001, 10.0)
        } else {
            0.01
        }
    } else {
        0.01
    };
    ArpsGuess { qi, di, b: 0.0 }
}

pub fn initial_guess_hyperbolic(t: &[f64], q: &[f64]) -> ArpsGuess {
    let (tv, qv) = valid_points(t, q);
    if qv.is_empty() {
        return ArpsGuess {
            qi: 1.0,
            di: 0.01,
            b: 0.5,
        };
    }
    let qi = ramp_aware_qi(&qv);
    let di = if qv.len() >= 2 {
        let q0 = qv[0];
        let q_last = qv[qv.len() - 1];
        let t_span = tv[tv.len() - 1] - tv[0];
        if t_span > 0.0 && q_last > 0.0 && q0 > 0.0 {
            ((q0 / q_last - 1.0) / t_span).clamp(0.001, 1.0)
        } else {
            0.1
        }
    } else {
        0.1
    };
    ArpsGuess { qi, di, b: 0.5 }
}

pub fn initial_guess_harmonic(t: &[f64], q: &[f64]) -> ArpsGuess {
    let (tv, qv) = valid_points(t, q);
    if qv.is_empty() {
        return ArpsGuess {
            qi: 1.0,
            di: 0.01,
            b: 1.0,
        };
    }
    let qi = ramp_aware_qi(&qv);
    let di = if qv.len() >= 2 {
        let q0 = qv[0];
        let q_last = qv[qv.len() - 1];
        let t_span = tv[tv.len() - 1] - tv[0];
        if t_span > 0.0 && q_last > 0.0 && q0 > 0.0 {
            ((q0 / q_last - 1.0) / t_span).clamp(0.001, 10.0)
        } else {
            0.01
        }
    } else {
        0.01
    };
    ArpsGuess { qi, di, b: 1.0 }
}
