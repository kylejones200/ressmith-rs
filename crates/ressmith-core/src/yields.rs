//! Yield models for secondary-phase production (GOR, CGR, water cut),
//! transliterated from `ressmith/primitives/yields.py`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum YieldModel {
    Constant {
        yield_ratio: f64,
    },
    Declining {
        yield_initial: f64,
        decline_rate: f64,
    },
    Hyperbolic {
        yield_initial: f64,
        decline_rate: f64,
        b: f64,
    },
}

impl YieldModel {
    /// Secondary rates from primary rates on day offsets `t`.
    pub fn secondary_rate(&self, t: &[f64], primary_rate: &[f64]) -> Vec<f64> {
        match *self {
            YieldModel::Constant { yield_ratio } => {
                primary_rate.iter().map(|p| p * yield_ratio).collect()
            }
            YieldModel::Declining {
                yield_initial,
                decline_rate,
            } => t
                .iter()
                .zip(primary_rate)
                .map(|(ti, p)| p * yield_initial * (-decline_rate * ti).exp())
                .collect(),
            YieldModel::Hyperbolic {
                yield_initial,
                decline_rate,
                b,
            } => t
                .iter()
                .zip(primary_rate)
                .map(|(ti, p)| {
                    let ratio = if b.abs() < 1e-6 {
                        yield_initial * (-decline_rate * ti).exp()
                    } else {
                        yield_initial / (1.0 + b * decline_rate * ti).powf(1.0 / b)
                    };
                    p * ratio
                })
                .collect(),
        }
    }
}

/// Constant yield: median of secondary/primary over primary > 0, floored
/// at 0 (median is robust to outliers, per the Python original).
pub fn fit_constant_yield(primary_rate: &[f64], secondary_rate: &[f64]) -> YieldModel {
    let mut ratios: Vec<f64> = primary_rate
        .iter()
        .zip(secondary_rate)
        .filter(|(p, _)| **p > 0.0)
        .map(|(p, s)| s / p)
        .collect();
    if ratios.is_empty() {
        return YieldModel::Constant { yield_ratio: 0.0 };
    }
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = ratios.len();
    let median = if n % 2 == 1 {
        ratios[n / 2]
    } else {
        0.5 * (ratios[n / 2 - 1] + ratios[n / 2])
    };
    YieldModel::Constant {
        yield_ratio: median.max(0.0),
    }
}

/// Declining yield: least-squares on log ratios (floored at 1e-6),
/// yield_initial = exp(intercept), decline_rate = -slope, both floored at 0.
pub fn fit_declining_yield(t: &[f64], primary_rate: &[f64], secondary_rate: &[f64]) -> YieldModel {
    let mut t_valid = Vec::new();
    let mut log_ratios = Vec::new();
    let mut first_ratio = None;
    for i in 0..primary_rate.len() {
        if primary_rate[i] > 0.0 {
            let ratio = secondary_rate[i] / primary_rate[i];
            if first_ratio.is_none() {
                first_ratio = Some(ratio);
            }
            t_valid.push(t[i]);
            log_ratios.push(ratio.max(1e-6).ln());
        }
    }
    if t_valid.is_empty() {
        return YieldModel::Declining {
            yield_initial: 0.0,
            decline_rate: 0.0,
        };
    }
    if t_valid.len() < 2 {
        return YieldModel::Declining {
            yield_initial: first_ratio.unwrap_or(0.0),
            decline_rate: 0.0,
        };
    }
    let n = t_valid.len() as f64;
    let t_mean = t_valid.iter().sum::<f64>() / n;
    let y_mean = log_ratios.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut var = 0.0;
    for i in 0..t_valid.len() {
        cov += (t_valid[i] - t_mean) * (log_ratios[i] - y_mean);
        var += (t_valid[i] - t_mean) * (t_valid[i] - t_mean);
    }
    let slope = if var > 0.0 { cov / var } else { 0.0 };
    let intercept = y_mean - slope * t_mean;
    YieldModel::Declining {
        yield_initial: intercept.exp().max(0.0),
        decline_rate: (-slope).max(0.0),
    }
}
