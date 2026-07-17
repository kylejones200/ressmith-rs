//! Monte Carlo forecast uncertainty, following
//! `ressmith/primitives/uncertainty.py::monte_carlo_forecast`.
//!
//! RNG is ChaCha8 with an explicit seed — reproducible across platforms and
//! releases. Bit parity with NumPy's MT19937 is out of contract; parity is
//! statistical (P10/P50/P90 bands at large n).

use std::collections::HashMap;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::models::{DeclineModel, RateModel};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dist {
    Normal,
    LogNormal,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ParamUncertainty {
    pub std: f64,
    pub dist: Dist,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MonteCarloForecast {
    pub p10: Vec<f64>,
    pub p50: Vec<f64>,
    pub p90: Vec<f64>,
    pub n_samples: usize,
    pub seed: u64,
}

/// Parameter map of a fitted model, by canonical parameter names.
pub fn params_of(model: &DeclineModel) -> Vec<(&'static str, f64)> {
    match *model {
        DeclineModel::ArpsExponential(p) => vec![("qi", p.qi), ("di", p.di)],
        DeclineModel::ArpsHyperbolic(p) => vec![("qi", p.qi), ("di", p.di), ("b", p.b)],
        DeclineModel::ArpsHarmonic(p) => vec![("qi", p.qi), ("di", p.di)],
        DeclineModel::LinearDecline(p) => vec![("q0", p.q0), ("m", p.m)],
        DeclineModel::PowerLaw(p) => vec![("qi", p.qi), ("di", p.di), ("n", p.n)],
        DeclineModel::Duong(p) => vec![("qi", p.qi), ("a", p.a), ("m", p.m)],
        DeclineModel::StretchedExponential(p) => {
            vec![("qi", p.qi), ("tau", p.tau), ("beta", p.beta)]
        }
        DeclineModel::HyperbolicToExponential(p) => vec![
            ("qi", p.qi),
            ("di", p.di),
            ("b", p.b),
            ("t_switch", p.t_switch),
            ("di_exp", p.di_exp),
        ],
        DeclineModel::FixedTerminalDecline(p) => vec![
            ("qi", p.qi),
            ("di", p.di),
            ("b", p.b),
            ("t_switch", p.t_switch),
            ("di_terminal", p.di_terminal),
        ],
    }
}

/// Rebuild a model of the same kind from a parameter map (unchecked — the
/// Monte Carlo clamps below keep values physical, mirroring Python's direct
/// `_fitted_params` injection).
pub fn with_params(model: &DeclineModel, params: &HashMap<&str, f64>) -> DeclineModel {
    use crate::models::*;
    let get = |name: &str, fallback: f64| params.get(name).copied().unwrap_or(fallback);
    match *model {
        DeclineModel::ArpsExponential(p) => DeclineModel::ArpsExponential(ArpsExponential {
            qi: get("qi", p.qi),
            di: get("di", p.di),
        }),
        DeclineModel::ArpsHyperbolic(p) => DeclineModel::ArpsHyperbolic(ArpsHyperbolic {
            qi: get("qi", p.qi),
            di: get("di", p.di),
            b: get("b", p.b),
        }),
        DeclineModel::ArpsHarmonic(p) => DeclineModel::ArpsHarmonic(ArpsHarmonic {
            qi: get("qi", p.qi),
            di: get("di", p.di),
        }),
        DeclineModel::LinearDecline(p) => DeclineModel::LinearDecline(LinearDecline {
            q0: get("q0", p.q0),
            m: get("m", p.m),
        }),
        DeclineModel::PowerLaw(p) => DeclineModel::PowerLaw(PowerLaw {
            qi: get("qi", p.qi),
            di: get("di", p.di),
            n: get("n", p.n),
        }),
        DeclineModel::Duong(p) => DeclineModel::Duong(Duong {
            qi: get("qi", p.qi),
            a: get("a", p.a),
            m: get("m", p.m),
        }),
        DeclineModel::StretchedExponential(p) => {
            DeclineModel::StretchedExponential(StretchedExponential {
                qi: get("qi", p.qi),
                tau: get("tau", p.tau),
                beta: get("beta", p.beta),
            })
        }
        DeclineModel::HyperbolicToExponential(p) => {
            DeclineModel::HyperbolicToExponential(HyperbolicToExponential {
                qi: get("qi", p.qi),
                di: get("di", p.di),
                b: get("b", p.b),
                t_switch: get("t_switch", p.t_switch),
                di_exp: get("di_exp", p.di_exp),
            })
        }
        DeclineModel::FixedTerminalDecline(p) => {
            DeclineModel::FixedTerminalDecline(FixedTerminalDecline {
                qi: get("qi", p.qi),
                di: get("di", p.di),
                b: get("b", p.b),
                t_switch: get("t_switch", p.t_switch),
                di_terminal: get("di_terminal", p.di_terminal),
            })
        }
    }
}

fn clamp_param(name: &str, value: f64) -> f64 {
    match name {
        "qi" | "di" | "a" | "tau" => value.max(0.0),
        "b" | "beta" => value.clamp(0.0, 1.0),
        _ => value,
    }
}

/// Monte Carlo forecast: perturb fitted parameters, evaluate rates on the
/// forecast grid, report P10/P50/P90 (numpy-style linear-interp percentiles).
///
/// `uncertainty` maps parameter names to (std, dist); None applies the
/// Python default of Normal with std = 10% of |value| to every parameter.
/// Samples whose rate evaluation fails fall back to the base forecast
/// (mirroring the Python exception path).
pub fn monte_carlo_forecast(
    model: &DeclineModel,
    t_days: &[f64],
    n_samples: usize,
    uncertainty: Option<&HashMap<String, ParamUncertainty>>,
    seed: u64,
) -> Result<MonteCarloForecast, CoreError> {
    if n_samples == 0 {
        return Err(CoreError::InvalidInput(
            "monte_carlo_forecast requires n_samples >= 1".into(),
        ));
    }
    let base_params = params_of(model);
    let base_rates = model.rate_at(t_days)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let default_uncertainty: HashMap<String, ParamUncertainty> = base_params
        .iter()
        .map(|(name, value)| {
            (
                name.to_string(),
                ParamUncertainty {
                    std: value.abs() * 0.1,
                    dist: Dist::Normal,
                },
            )
        })
        .collect();
    let uncertainty = uncertainty.unwrap_or(&default_uncertainty);

    let n_points = t_days.len();
    let mut samples: Vec<Vec<f64>> = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        let mut sampled: HashMap<&str, f64> = base_params.iter().copied().collect();
        for &(name, base_value) in &base_params {
            let Some(pu) = uncertainty.get(name) else {
                continue;
            };
            let drawn = match pu.dist {
                Dist::Normal => match Normal::new(base_value, pu.std) {
                    Ok(dist) => dist.sample(&mut rng),
                    Err(_) => base_value,
                },
                Dist::LogNormal => {
                    let log_mean = base_value.max(1e-6).ln();
                    let log_std = if base_value > 0.0 {
                        pu.std / base_value
                    } else {
                        0.1
                    };
                    match Normal::new(log_mean, log_std) {
                        Ok(dist) => dist.sample(&mut rng).exp(),
                        Err(_) => base_value,
                    }
                }
            };
            sampled.insert(name, clamp_param(name, drawn));
        }
        let sample_model = with_params(model, &sampled);
        let rates = sample_model
            .rate_at(t_days)
            .unwrap_or_else(|_| base_rates.clone());
        samples.push(rates);
    }

    let mut p10 = Vec::with_capacity(n_points);
    let mut p50 = Vec::with_capacity(n_points);
    let mut p90 = Vec::with_capacity(n_points);
    let mut column = vec![0.0; n_samples];
    for j in 0..n_points {
        for (i, sample) in samples.iter().enumerate() {
            column[i] = sample[j];
        }
        column.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        p10.push(percentile_sorted(&column, 10.0));
        p50.push(percentile_sorted(&column, 50.0));
        p90.push(percentile_sorted(&column, 90.0));
    }

    Ok(MonteCarloForecast {
        p10,
        p50,
        p90,
        n_samples,
        seed,
    })
}

/// numpy `percentile` with the default linear interpolation, on a sorted
/// slice.
pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let idx = (n as f64 - 1.0) * q / 100.0;
    let lower = idx.floor() as usize;
    let frac = idx - lower as f64;
    if lower + 1 >= n {
        return sorted[n - 1];
    }
    sorted[lower] * (1.0 - frac) + sorted[lower + 1] * frac
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ArpsExponential, DeclineModel};

    #[test]
    fn rejects_zero_samples() {
        let model = DeclineModel::ArpsExponential(ArpsExponential {
            qi: 100.0,
            di: 0.01,
        });
        let err = monte_carlo_forecast(&model, &[0.0, 30.0], 0, None, 1).unwrap_err();
        assert!(err.to_string().contains("n_samples"));
    }
}
