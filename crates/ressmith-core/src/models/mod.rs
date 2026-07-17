//! Decline model types: one typed param struct per model, a closed
//! `DeclineModel` enum (the registry), and the `RateModel` trait.

pub mod advanced;
pub mod arps;
pub mod switch;
pub mod variants;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Closed set of decline model kinds. Replaces Python's string-keyed
/// `MODEL_REGISTRY`; names serialize to the same snake_case strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    ArpsExponential,
    ArpsHyperbolic,
    ArpsHarmonic,
    LinearDecline,
    PowerLaw,
    Duong,
    StretchedExponential,
    HyperbolicToExponential,
    FixedTerminalDecline,
}

impl ModelKind {
    pub const ALL: [ModelKind; 9] = [
        ModelKind::ArpsExponential,
        ModelKind::ArpsHyperbolic,
        ModelKind::ArpsHarmonic,
        ModelKind::LinearDecline,
        ModelKind::PowerLaw,
        ModelKind::Duong,
        ModelKind::StretchedExponential,
        ModelKind::HyperbolicToExponential,
        ModelKind::FixedTerminalDecline,
    ];

    /// The snake_case name used in registries, serde, and the Python shim.
    pub fn name(&self) -> &'static str {
        match self {
            ModelKind::ArpsExponential => "arps_exponential",
            ModelKind::ArpsHyperbolic => "arps_hyperbolic",
            ModelKind::ArpsHarmonic => "arps_harmonic",
            ModelKind::LinearDecline => "linear_decline",
            ModelKind::PowerLaw => "power_law",
            ModelKind::Duong => "duong",
            ModelKind::StretchedExponential => "stretched_exponential",
            ModelKind::HyperbolicToExponential => "hyperbolic_to_exponential",
            ModelKind::FixedTerminalDecline => "fixed_terminal_decline",
        }
    }

    pub fn parse(name: &str) -> Result<Self, CoreError> {
        Self::ALL
            .iter()
            .copied()
            .find(|k| k.name() == name)
            .ok_or_else(|| CoreError::InvalidInput(format!("unknown model: {name}")))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArpsExponential {
    pub qi: f64,
    pub di: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArpsHyperbolic {
    pub qi: f64,
    pub di: f64,
    pub b: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArpsHarmonic {
    pub qi: f64,
    pub di: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearDecline {
    pub q0: f64,
    pub m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerLaw {
    pub qi: f64,
    pub di: f64,
    pub n: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Duong {
    pub qi: f64,
    pub a: f64,
    pub m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StretchedExponential {
    pub qi: f64,
    pub tau: f64,
    pub beta: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperbolicToExponential {
    pub qi: f64,
    pub di: f64,
    pub b: f64,
    pub t_switch: f64,
    pub di_exp: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixedTerminalDecline {
    pub qi: f64,
    pub di: f64,
    pub b: f64,
    pub t_switch: f64,
    pub di_terminal: f64,
}

impl ArpsExponential {
    pub fn new(qi: f64, di: f64) -> Result<Self, CoreError> {
        require_positive("qi", qi)?;
        require_positive("di", di)?;
        Ok(Self { qi, di })
    }
}

impl ArpsHyperbolic {
    pub fn new(qi: f64, di: f64, b: f64) -> Result<Self, CoreError> {
        require_positive("qi", qi)?;
        require_positive("di", di)?;
        if b <= 0.0 || b > 1.0 {
            return Err(CoreError::InvalidParameter(
                "b-factor must be between 0 and 1".into(),
            ));
        }
        Ok(Self { qi, di, b })
    }
}

impl ArpsHarmonic {
    pub fn new(qi: f64, di: f64) -> Result<Self, CoreError> {
        require_positive("qi", qi)?;
        require_positive("di", di)?;
        Ok(Self { qi, di })
    }
}

fn require_positive(name: &str, value: f64) -> Result<(), CoreError> {
    if value <= 0.0 || value.is_nan() {
        return Err(CoreError::InvalidParameter(format!(
            "{name} must be positive, got {value}"
        )));
    }
    Ok(())
}

/// A fitted decline model: parameters always present and validated.
/// An *unfitted* model is just a `ModelKind`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum DeclineModel {
    ArpsExponential(ArpsExponential),
    ArpsHyperbolic(ArpsHyperbolic),
    ArpsHarmonic(ArpsHarmonic),
    LinearDecline(LinearDecline),
    PowerLaw(PowerLaw),
    Duong(Duong),
    StretchedExponential(StretchedExponential),
    HyperbolicToExponential(HyperbolicToExponential),
    FixedTerminalDecline(FixedTerminalDecline),
}

/// Shared forecasting surface for fitted models (and `SegmentedDecline`).
pub trait RateModel {
    /// Rates at day offsets `t_days` (0-based from the fit origin).
    fn rate_at(&self, t_days: &[f64]) -> Result<Vec<f64>, CoreError>;

    /// Cumulative production at `t_days`: analytic where a closed form
    /// exists (Arps trio), trapezoidal integration of `rate_at` otherwise.
    fn cum_at(&self, t_days: &[f64]) -> Result<Vec<f64>, CoreError> {
        let rates = self.rate_at(t_days)?;
        Ok(trapezoid_cum(t_days, &rates))
    }

    fn kind(&self) -> ModelKind;
}

/// Cumulative trapezoid: cum[i] = sum of 0.5*(q[j-1]+q[j])*(t[j]-t[j-1]).
pub(crate) fn trapezoid_cum(t: &[f64], q: &[f64]) -> Vec<f64> {
    let mut cum = vec![0.0; t.len()];
    for i in 1..t.len() {
        cum[i] = cum[i - 1] + 0.5 * (q[i - 1] + q[i]) * (t[i] - t[i - 1]);
    }
    cum
}

impl RateModel for DeclineModel {
    fn rate_at(&self, t_days: &[f64]) -> Result<Vec<f64>, CoreError> {
        match *self {
            DeclineModel::ArpsExponential(p) => Ok(arps::exponential_rate(t_days, p.qi, p.di, 0.0)),
            DeclineModel::ArpsHyperbolic(p) => arps::hyperbolic_rate(t_days, p.qi, p.di, p.b, 0.0),
            DeclineModel::ArpsHarmonic(p) => Ok(arps::harmonic_rate(t_days, p.qi, p.di, 0.0)),
            DeclineModel::LinearDecline(p) => Ok(variants::linear_rate(t_days, p.q0, p.m)),
            DeclineModel::PowerLaw(p) => Ok(advanced::power_law_rate(t_days, p.qi, p.di, p.n, 0.0)),
            DeclineModel::Duong(p) => Ok(advanced::duong_rate(t_days, p.qi, p.a, p.m, 0.0)),
            DeclineModel::StretchedExponential(p) => Ok(advanced::stretched_exponential_rate(
                t_days, p.qi, p.tau, p.beta, 0.0,
            )),
            DeclineModel::HyperbolicToExponential(p) => switch::hyperbolic_to_exponential_rate(
                t_days, p.qi, p.di, p.b, p.t_switch, p.di_exp,
            ),
            DeclineModel::FixedTerminalDecline(p) => variants::fixed_terminal_decline_rate(
                t_days,
                p.qi,
                p.di,
                p.b,
                p.t_switch,
                p.di_terminal,
            ),
        }
    }

    fn cum_at(&self, t_days: &[f64]) -> Result<Vec<f64>, CoreError> {
        match *self {
            DeclineModel::ArpsExponential(p) => Ok(arps::exponential_cum(t_days, p.qi, p.di, 0.0)),
            DeclineModel::ArpsHyperbolic(p) => arps::hyperbolic_cum(t_days, p.qi, p.di, p.b, 0.0),
            DeclineModel::ArpsHarmonic(p) => Ok(arps::harmonic_cum(t_days, p.qi, p.di, 0.0)),
            _ => {
                let rates = self.rate_at(t_days)?;
                Ok(trapezoid_cum(t_days, &rates))
            }
        }
    }

    fn kind(&self) -> ModelKind {
        match self {
            DeclineModel::ArpsExponential(_) => ModelKind::ArpsExponential,
            DeclineModel::ArpsHyperbolic(_) => ModelKind::ArpsHyperbolic,
            DeclineModel::ArpsHarmonic(_) => ModelKind::ArpsHarmonic,
            DeclineModel::LinearDecline(_) => ModelKind::LinearDecline,
            DeclineModel::PowerLaw(_) => ModelKind::PowerLaw,
            DeclineModel::Duong(_) => ModelKind::Duong,
            DeclineModel::StretchedExponential(_) => ModelKind::StretchedExponential,
            DeclineModel::HyperbolicToExponential(_) => ModelKind::HyperbolicToExponential,
            DeclineModel::FixedTerminalDecline(_) => ModelKind::FixedTerminalDecline,
        }
    }
}
